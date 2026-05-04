# STGT 算法与设计说明（与 `src/` 实现对齐）

**文档版本：** v.1 · **适用范围：** Human3.6M ST-GNN–Transformer–分解动作模型 (`STGT`)

本文档面向「读代码与设计」的一致性说明，与张量维度、方程与实现路径一一对应。实现主文件：`src/model/stgt.py`。

---

## 1. 问题设定与记号

### 1.1 输入与输出

- **输入序列姿态：** \mathbf{X} \in \mathbb{R}^{B \times T \times J \times C}  
  - B：batch；T：帧数（训练时 `seq_len`）；J：关节数（H36M 常见为 17）；C：通道（默认 3，可为关节坐标或等价表示）。
- **动作标签：** y \in 0,\ldots,G-1（`num_classes`，由数据集中类别数推导）。
- **模型输出：** 分类 logits \boldsymbol{\ell} \in \mathbb{R}^{B \times G}；可选重建 \hat{\mathbf{X}} 与调试字典。

### 1.2 数据预处理（训练/验证）

数据集类 `MotionSplitDataset`（`src/data_utils.py`）对每个样本序列：

1. **时间重采样**：线性插值到固定长度 `seq_len`（`_resample_to_length`）。
2. **每序列规范化**：对该序列在时间 T 与关节 J 上求 **均值/标准差**，做逐元素 \hat{x}=(x-\mu)/\sigma。
  - **注意**：均值/方差是 **每条序列自带** 的，不是全局数据集统计。

分类器与监督损失（若使用）始终在 **规范化空间**或与其一致的派生坐标上运算；可视化脚本需用同一均值方差还原或走角度→XYZ 链路。

---

## 2. 总体结构鸟瞰

下图概括数据流：**编码器帧 token** \rightarrow **关键点定位与槽参数** \rightarrow **coverage softmax \rightarrow** **posture latent 路与 kinematic 积分路** \rightarrow \hat{X} **与分类 fuse**。

```mermaid
flowchart LR
  subgraph enc["编码前端"]
    X["X,v,a"]
    SG["Skeleton GNN mixing"]
    FT["Temporal conv + Transformer → frame_tokens [B,T,D]"]
  end
  subgraph keys["关键点 K = min(K_max, T)"]
    INF["InflectionNet → scores + NMS"]
    TOK["gather key_tokens, duration/confidence heads"]
  end
  subgraph cov["Coverage"]
    PI["ρ_logit + Gaussian kernels"]
    SM["softmax → ρ , u[K]"]
  end
  subgraph dec["双流重建"]
    P["Posture: b_lat, decode → post_joint"]
    KIN["Kin: ψ·u cumsum → kin_joint"]
  end
  X --> SG --> FT
  FT --> INF
  INF --> TOK
  FT --> PI
  TOK --> PI
  PI --> SM
  SM --> P
  SM --> KIN
  FT --> P
  P --> SUM["post_joint + kin_joint = x_hat"]
  KIN --> SUM
  SUM --> CLS["fuse frame_tokens ⊕ posture_token(x_hat) → logits"]
```



**关键语义（与实现对齐）：**

- **ρ（背景 / posture gate）与各 key 槽的 u_{\cdot,m}** 在同一帧内构成 **单次 softmax**：每帧把时间步上的「解释质量」分配给 **1+K 个条目**。
- **Posture**：通过 \rho 门控的在 latent 域的 **累积**；首帧骨架由 **观测 \mathbf{X}_0 写入 posture 分支**（见 §5）。
- **Kinematic**：各槽高斯脉冲 \psi 与 u 混合后沿时间 **cumsum**，在 **t{=}0** **无 latent 增量、关节 kinematic 为 0**（见 §6）。

---

## 3. 运动学三路编码与骨架图混合

给定 \mathbf{X}，定义与时间长度一致的差分序列（首尾重复首帧以保持长度）：  

\mathbf{V} = \mathrm{TemporalDiff}(\mathbf{X}),\quad
\mathbf{A} = \mathrm{TemporalDiff}(\mathbf{V}) .

- **通道投影：**  
\mathbf{X}^{tok}=\mathrm{Lin}_x(\mathbf{X}),\quad \mathbf{V}^{tok}=\mathrm{Lin}_v(\mathbf{V}),\quad \mathbf{A}^{tok}=\mathrm{Lin}*a(\mathbf{A})，*  
*再拼为每关节 \mathbf{Z}*{t,j} \in \mathbb{R}^{D}，使 D = \mathrm{hiddendim}。
- **可学习位置：** `joint_pos` [1,1,J,D]，`time_pos` [1,T_{max},1,D]。
- **_spatial_mix（骨架 GNN 风格）：**  
用 **可训练邻接 \mathbf{A}_{adj}**（由 H36M 边初始化 + mask）对每个时间步 t：

\tilde{\mathbf{Z}}*{t,:} = \mathbf{Z}*{t,:} + \mathrm{MLP}*{sp}\big(\mathrm{norm}(\mathbf{A}*{adj})\mathbf{Z}_{t,:}\big).

在时间维对 \frac{1}{J}\sum_j \tilde{\mathbf{Z}}_{t,j} 做 **Conv1d(3)** 残差，再 **TransformerEncoder**（多层自注意力，`batch_first`），输出 `**frame_tokens` [B,T,D]**。

---

## 4. InflectionNet 与离散关键点索引

仅用 **速度与加速度流**（在关节维度取均值后 \mathbb{R}^{T \times \frac{2D}{3}}），经 **多层膨胀 Conv1d** 得标量 logits，再过 **Sigmoid**：`inflection_score` [B,T]。

选择 **K = \min(\texttt{numkeyframes},T)** 个时间点（**离散帧索引**）：

1. **第一槽固定在帧 0**（实现对齐剪辑起点）。
2. 对其余 K{-}1 个：在 \texttt{scorerow}=[ -\infty, s_1,\ldots,s_{T-1}]（禁止再选 \texttt{repeat} frame0 作为主峰值）上做 **NMS（max_pool1d）**，按分数 greedily 取值；不足则用剩余帧最高分补齐；按时间排序后与帧 0 拼接。

*gather* 得到 `**key_tokens` [B,K,D]** 及对应 `**key_indices` / key_centers**（浮点帧索引）。

**说明：** `num_keyframes` 是可配置 **容量上界**，张量构图固定 K 维；可变事件数需在实现层做 pad/mask，当前代码未单独支持。

---

## 5. 关键点上的时长与置信（仅 gather token）

对每个 key slot m：

- **duration：** \texttt{dur}_m = \texttt{minkeyframeduration} + \mathrm{softplus}(\mathrm{Lin}(\texttt{keytoken}_m)) + \varepsilon（实现中首槽额外加上 `first_frame_dur_prior`）。
- **confidence：** \sigma(\mathrm{Lin}(\texttt{keytoken}_m))，首槽与 `**first_frame_conf_prior` 逐元素 max**。

这些量 **不**直接使用 Inflection 分数幅度，而是用 **gather 位置的帧语义 token**。

---

## 6. Coverage：\boldsymbol{\rho} 与各槽 \mathbf{u}

对每帧 t、槽 m，滞后 \tau=t-c_m，**前向 \tau_{\mathrm{fwd}}=\max(\tau,0)**；**\tau < -\varepsilon**（实现中与 -10^{-6} 比较）时该槽 **kernel inactive**，保证 **不向「过去」分配解释质量（因果 onset）**。

Gaussian 型核（与实现 log 形式一致前有乘性门）：

\text{kernel}_{t,m} \propto
\mathbb{I}[\text{forwardactive}(\tau)] \cdot 
\textsf{conf}*m\cdot
\exp\Big(-\tfrac{\tau*{\mathrm{fwd}}^2}{2(\mathrm{dur}_m+\varepsilon)^2}\Big).

令 \boldsymbol{\rho}^{log}_t 为 `rho_logit_head(frame_tokens_t)`。

**对每个 t 在 \rho^{log} \cup \log(\mathrm{kernel}*{t,:}+\varepsilon) 上做 softmax \rightarrow \rho_t 与前 K 维 \mathbf{u}*{t\cdot}**

- \rho_t \in [0,1]：归为「背景/posture gate」 softmax 质量；
- \sum_{m=1}^{K} u_{t,m}=1-\rho_t。

*relational bands*：**Fourier features** \phi(\tau_{\mathrm{fwd}}/\mathrm{dur}) \rightarrow `ψ` MLP \psi_{t,m}。

### 6.1 Kinematic latent 积分与 \mathbf{X}^{kin}

Mixture step：

\mathbf{s}^{kin}*t = \sum*{m=1}^K u_{t,m} \psi_{t,m}(\texttt{keytoken}*m,\phi*{t,m}) \quad\in \mathbb{R}^{D_{kinLat}} .

**因果起点：** 实现上将 **t{=}0** 的 \mathbf{s}^{kin}_0 **置零**（与时间掩码等价），再走时间 **cumsum** 得 \mathbf{K}^{\mathrm{cum}}，再由 `**kinematic_lat_to_joint`** \rightarrow \mathbf{X}^{kin}。

随后 **丢弃 t{=}0** 的关节 kinematic：`**zeros ∥ remainder`**（沿时间拼接），抵消 Linear **bias**，保证 **\mathbf{X}^{kin}_{0}=\mathbf{0}**。

### 6.2 Posture latent 与 \mathbf{X}^{post}

- \texttt{seed} = \mathrm{MLP}([\mathrm{flatten}(\mathbf{X}_0),\ \texttt{frametokens}*0]) \rightarrow \mathbf{s}^{post}*{init}。
- \Delta^{post}_t = \mathrm{MLP}(\texttt{frametokens}_t)（LayerNorm→Linear）。
- **Latent（与代码一致）：**  
\mathbf{b}=\texttt{postureseed}(:,1,:) 广播后 +\texttt{cumsum}(\rho\odot \Delta^{post},\ \text{dim=}1)，再经 `posture_lat_to_joint` 映射为 \mathbf{X}^{post}。

为与 **\mathbf{X}^{kin}_{0}=\mathbf{0}** 相容且满足 **锚定**：实现将 \mathbf{X}^{post}*{0} **重写为 \mathbf{X}_0**，t\ge1 **保持 MLP decode**。因此 \hat{\mathbf{X}}{0}=\mathbf{X}_0*。

**总重建：**

\boxed{\hat{\mathbf{X}}=\mathbf{X}^{post}+\mathbf{X}^{kin}},\quad \hat{\mathbf{X}}*{0}=\mathbf{X}*{0}.

---

## 7. 分类头（与训练现状）

定义：

```text
posture_emb_t = Linear_inC_to_D( x_hat[t] ) · mean over joints → [B,T,D]
fusion_t      = LayerNorm(frame_tokens_t + posture_emb_t)
logits        = classifier( LayerNorm( mean_t( fusion_t ) ) )
```

仓库内提供 `**MotionCrossEntropyLoss**`（`src/model/cross_entropy.py`），但 **当前 `src/train.py` 中的优化目标不包含 CrossEntropy**：训练循环只对 §8 所列 **加权辅助损失 `aux`** 反向传播。  
因此 **若没有额外脚本把 CE 并入 loss，分类 logits 的监督梯度为零**（与「当前脚本仅重构/正则训练」等价）。若希望 **动作识别** 与重构联合训练，需要在训练脚本中为 \mathcal{L}=\mathcal{L}*{task}+\mathcal{L}*{aux} 显式加 CE 项。

---

## 8. 辅助损失 `_compute_aux_losses`

记 \widetilde{\mathbf{X}},\widetilde{\hat{\mathbf{X}}}：当 `**root_canonical_supervision=true`（构造参数默认）**，对 \mathbf{X},\hat{\mathbf{X}} **逐帧减关节 0（骨盆）** 的根相对坐标；速度与加速度在 \widetilde{\mathbf{X}}、\widetilde{\hat{\mathbf{X}}} 上重做 `TemporalDiff`。**编码器仍消费未经根减的**\mathbf{X}。


| 记号名（代码 dict key）                           | 含义                                                                |
| ------------------------------------------ | ----------------------------------------------------------------- |
| `rec_loss`                                 | \mathrm{MSE}(\widetilde{\hat{\mathbf{X}}},\widetilde{\mathbf{X}}) |
| `mpjpe`                                    | 关节维 L2 再对批次/时间/J 平均（与 rec 同源几何）                                   |
| `smooth_loss`                              | 相邻帧差分 MSE 对齐                                                      |
| `scale_loss`                               | 相邻帧位移范数                                                           |
| `dyn_loss`                                 |                                                                   |
| `cov_loss`                                 | 各槽时间平均赋值 \bar u_{m}< \texttt{minassignmentmass} ReLU penalty      |
| `div_loss`                                 | key token 余弦相似（非对角）                                               |
| `ent_loss`                                 | \pi 序列熵（鼓励锐化 softmax）                                             |
| `coverage_static_loss`                     | 高 \rho 时压低                                                        |
| `col_loss`                                 | 太近 key centers +置信惩罚                                              |
| `temporal_coverage_loss` / `endpoint_loss` | 排序后与均匀铺开的 target centers 对齐及端点对齐                                  |


 `**src/train.py` 加权组合（节选）：**

\sum w_{\cdot}(\texttt{aux}[\cdots])
\quad(\texttt{wrec},\texttt{wsmooth},\ldots \text{CLI}).

**评估标准：** `evaluate` **同样使用该加权和**，不单独报告 CE 准确率 unless 扩展脚本。

构造参数：`root_canonical_supervision=false` **可回退绝对坐标**，便于对齐旧实验口径。

---

## 9. 主要超参数与代码入口


| 名称                                                             | 角色                          | 典型来源              |
| -------------------------------------------------------------- | --------------------------- | ----------------- |
| `hidden_dim`                                                   | Transformer & 融合维 D；须被 3 整除 | `train.py` / ckpt |
| `num_transformer_layers`, `num_heads`, `dropout`               | Encoder                     | ↑                 |
| `num_keyframes`                                                | 最大槽数 K                      | ↑                 |
| `min_center_distance`, `min_assignment_mass`, `dyn_acc_weight` | 正则与设计                       | ↑                 |
| `root_canonical_supervision`                                   | 监督几何是否在根坐标                  | `STGT.__init`__   |


**脚本：**  

- `src/train.py`，`src/test.py`，`src/infer.py`，`src/export_onnx.py`  
- 可视化与时间诊断：`src/visualization_v2.py`  
- Skeleton 拓扑与绘图：`src/dataview/human36m_view.py`

Checkpoint：通常含 `model` / `optimizer` / `config` (`vars(args)` 或等价)。

---

## 10. 与论文叙述的建议对应关系（写作提示）

可用以下一句话概括 **信息流分解**：

> 每帧在 softmax（\rho,\mathbf u）上决定「瞬时残差更接近 posture 累积还是 kinematic Gaussian 混合物」； kinematic **沿时间 cumsum**，posture **由 \rho 门控 latent 累积**；首帧 kinematic **恒为 0**，首帧 posture **对齐观测**。分类器在阅读 **骨架编码 + \hat{X}** 融合的序列汇总 logit。

若需 **「仅解释型」图示**，可把 §2 mermaid 与 §6 softmax 并排；若对比 **baseline**，标明 **K 固定容量**与 **K<T时实际 K**。

---

## 11. 版本记录


| 版本  | 日期   | 摘要                                                             |
| --- | ---- | -------------------------------------------------------------- |
| v.1 | 2026 | 首版：`STGT` 与 `train.py`/`data_utils.py` / 首帧与 kin₀ 语义 / 根相对监督叙述 |


