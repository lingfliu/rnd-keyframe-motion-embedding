# STGT4 算法设计说明（草案）

**文档版本：** 0.1（for review） · **状态：** 仅算法定义，暂不落代码  
**目标：** 在 STGT3 基础上引入显式 keyframe 判决分支与 kinematic keyframe 检测模块，保持单支路重构与首帧锚定策略。

---

## 1. 设计目标与输入输出

- **输入：** 姿态序列 $\mathbf{X}\in\mathbb{R}^{B\times T\times J\times C}$（默认 $C=3$）。
- **输出：**
  - 分类 logits $\boldsymbol{\ell}\in\mathbb{R}^{B\times G}$（可选）；
  - 重构序列 $\hat{\mathbf{X}}\in\mathbb{R}^{B\times T\times J\times C}$；
  - 中间量：`inflection_score`、`key_prob`、`key_decision`、`joint_duration`、`joint_confidence`。

---

## 2. 前端输入：运动学三路 + 位置编码（保留）

对输入做时间差分（首帧复制以保长）：

$$
\mathbf{V}=\mathrm{TemporalDiff}(\mathbf{X}),\quad
\mathbf{A}=\mathrm{TemporalDiff}(\mathbf{V}).
$$

三路投影并拼接：

$$
\mathbf{F}^{(0)}_{t,j}=
\mathrm{concat}\big(
\mathrm{Lin}_x(\mathbf{X}_{t,j}),
\mathrm{Lin}_v(\mathbf{V}_{t,j}),
\mathrm{Lin}_a(\mathbf{A}_{t,j})
\big)
+\mathbf{p}^{\mathrm{joint}}_j+\mathbf{p}^{\mathrm{time}}_t.
$$

> 注：本草案沿用三路结构；`hidden_dim` 是否必须整除 3 在实现时可放宽（例如分配为 $(d_x,d_v,d_a)$ 且 $d_x+d_v+d_a=H$）。

---

## 3. Kinematic Feature Encoding：Spatial-Temporal Transformer GNN

编码器采用“关节图结构 + 时序 Transformer”的混合：

1. **Spatial（关节维）**：每个时间步上对关节 token 做图消息传递（可为骨架邻接引导的 GNN 残差）后，再经 joint-axis Transformer。
2. **Temporal（时间维）**：对每帧池化得到 frame token，再经 temporal Conv + temporal Transformer。

记编码输出为：

$$
\mathbf{H}_{t,j}\in\mathbb{R}^{H},\quad
\mathbf{z}_t=\mathrm{Pool}_j(\mathbf{H}_{t,j})\in\mathbb{R}^{H}.
$$

其中 $\mathbf{z}_t$ 是整姿态 frame token（全局时刻语义），$\mathbf{H}_{t,j}$ 保留 per-joint 运动语义。

---

## 4. InflectionNet：逐帧 keyframe score

基于编码特征（推荐输入 $\mathbf{z}_{1:T}$ 或速度/加速度子流）得到逐帧分数：

$$
s_t=\mathrm{InflectionNet}(\cdot)_t,\quad
\kappa_t=\sigma(s_t)\in(0,1).
$$

记 `inflection_score = κ`，形状 `[B,T]`。

---

## 5. Keyframe 判决激活层（第 4 点核查）

### 5.1 判决定义

从 $\kappa_t$ 产生“当前位置是否 keyframe”的判决：

- **软判决（默认推荐）**：$q_t=\kappa_t\in(0,1)$；
- **硬判决（可选）**：$m_t=\mathbb{I}[\kappa_t>\tau]$（可配阈值 $\tau$）。

可统一写为：

$$
\tilde{k}_t=\alpha q_t + (1-\alpha)m_t,\quad \alpha\in\{0,1\}\ \text{or}\ [0,1].
$$

### 5.2 与 STGT2 / STGT3 一致性核查

- **与 STGT2 不一致点：**
  - STGT2 是 `inflection_score -> NMS -> 离散 key_idx`（top-K 风格，索引式关键帧）。
  - 本 STGT4 第 5 步定义的是逐帧“是否 keyframe”判决，不强制 top-K/NMS。
- **与 STGT3 一致点：**
  - STGT3 使用逐帧 soft key 门控（无离散 key_idx）；STGT4 的软判决分支与其一致。
- **结论：**
  - 若采用软判决，风格更接近 STGT3；
  - 若采用硬阈值判决，也仍不同于 STGT2 的 NMS+离散索引机制。

---

## 6. Kinematic Keyframe 检测模块（duration/confidence）

模块输入：编码特征 + keyframe 判决信号：

$$
\mathbf{r}_{t,j}=\mathrm{concat}\big(\mathbf{H}_{t,j},\mathbf{z}_t,\tilde{k}_t,\mathbf{e}_j\big).
$$

输出每个 $(t,j)$ 的：

$$
d_{t,j}=d_{\min}+\mathrm{softplus}(W_d\mathbf{r}_{t,j}),\quad
c_{t,j}=\sigma(W_c\mathbf{r}_{t,j}).
$$

其中 $d_{t,j}$ 为 duration，$c_{t,j}$ 为 confidence。

---

## 7. Posture Transition 与单支路重构

预测局部关节过渡：

$$
\boldsymbol{\delta}_{t,j}=W_\delta\mathbf{r}_{t,j}\in\mathbb{R}^{C}.
$$

定义每步增量（key 判决 + confidence + duration 缩放）：

$$
\mathrm{inc}_{t,j}
=\tilde{k}_t\cdot c_{t,j}\cdot \frac{d_{t,j}}{d_{t,j}+1}\cdot \boldsymbol{\delta}_{t,j}.
$$

### 首帧策略（保持不变）

$$
\mathrm{inc}_{0,j}=\mathbf{0},\quad
\hat{\mathbf{X}}_{0,j}=\mathbf{X}_{0,j},\quad
\hat{\mathbf{X}}_{t,j}=\mathbf{X}_{0,j}+\sum_{\tau=0}^{t}\mathrm{inc}_{\tau,j}.
$$

即沿时间维做单支路 cumsum 重构。

---

## 8. Loss（按需求）

设重构项采用 cosine 距离，key 正则为 key 数量约束：

$$
\mathcal{L}_{\mathrm{rec}}
=1-\mathrm{cos}\big(
\mathrm{vec}(\hat{\mathbf{X}}),\mathrm{vec}(\mathbf{X})
\big),
$$

$$
\mathcal{L}_{\mathrm{kcount}}
=\frac{1}{B}\sum_{b=1}^B\sum_{t=1}^{T}\bar{k}_{b,t},
\quad
\bar{k}_{b,t}=
\begin{cases}
q_{b,t},&\text{软判决}\\
m_{b,t},&\text{硬判决}
\end{cases}
$$

总损失：

$$
\mathcal{L}=\lambda_{\mathrm{rec}}\mathcal{L}_{\mathrm{rec}}
+\lambda_{\mathrm{kcount}}\mathcal{L}_{\mathrm{kcount}}.
$$

> 若后续需要与现有训练口径兼容，可附加 `root-relative` 版本 cosine 或替换为 per-frame/per-joint cosine 平均。

---

## 9. 与现有版本关系（简述）

- **STGT2 → STGT4：** 去掉“必须经 NMS 选离散索引”的约束，改为逐帧判决信号直达 kinematic 检测模块。
- **STGT3 → STGT4：** 保留逐帧 soft key 思路，同时新增显式“判决层”概念（可软/硬）并在文档层明确其语义。
- **重构路径：** 保持单支路 transition-cumsum，不回到多分支 coverage 方案。

---

## 10. 待你确认的两项实现开关（写代码前）

1. **判决类型：** `soft`（推荐默认）还是 `hard-threshold`（或 ST 近似）？  
2. **cosine 粒度：** `global sequence cosine` 还是 `frame-wise mean cosine`？

确认后可据此生成 `src/model/stgt4.py` 与 `train.py` 对应参数/损失分支。

