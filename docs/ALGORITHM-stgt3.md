# STGT3 算法与技术说明

**文档版本：** 1.0 · **实现：** `src/model/stgt3.py` · **训练入口：** `src/train.py --arch stgt3`

STGT3 与 STGT / STGT2 的共同点：**保留 InflectionNet 风格的逐帧关键性判别**（`inflection_score`）；与 STGT2 的区别：不做离散 `key_idx` 与 NMS，也不做多 key 槽 coverage softmax。流程是：**InflectionNet（$T$ 维）→ 整姿 frame token $\mathbf{z}_t$ → 按关节 kinematic decoder（以关键性标量为条件）预测 $d,c,\boldsymbol{\delta}$ → 单支路 `key_disc · c · σ(d) · δ` 沿时间 cumsum 重建**。

记号与 `docs/ALGORITHM-v.1.md` 一致：行内 `$...$`，独立式 `$$...$$`。

---

## 1. 输入输出与张量形状

| 符号 | 含义 | 形状 |
|------|------|------|
| $\mathbf{X}$ | 输入姿态序列 | $\mathbb{R}^{B \times T \times J \times C}$，默认 $C=3$ |
| $\hat{\mathbf{X}}$ | 重建序列 | 与 $\mathbf{X}$ 相同 |
| $\boldsymbol{\ell}$ | 动作分类 logits | $\mathbb{R}^{B \times G}$ |

实现中 `num_frames` 为构造时上限；若 $T$ 超长则截断到 `num_frames`。

---

## 2. 编码器：从姿态到 frame token（整姿 latent）

### 2.1 运动学三路与位置编码

对 $\mathbf{X}$ 做与 STGT 相同定义的时间差分（首帧复制以保长）：

$$
\mathbf{V} = \mathrm{TemporalDiff}(\mathbf{X}),\quad
\mathbf{A} = \mathrm{TemporalDiff}(\mathbf{V}).
$$

三路分别线性投射到维度 $\frac{H}{3}$（要求 `hidden_dim` 可被 3 整除），在关节维拼接为 $\mathbf{Z}_{t,j} \in \mathbb{R}^H$，并加上可学习的 `joint_pos`、`time_pos`：

$$
\mathbf{F}_{t,j} = \mathrm{concat}\big(\mathrm{Lin}_x(\mathbf{X}_{t,j}),\mathrm{Lin}_v(\mathbf{V}_{t,j}),\mathrm{Lin}_a(\mathbf{A}_{t,j})\big) + \text{pos}.
$$

### 2.2 InflectionNet：逐帧关键帧判别

与 STGT / STGT2 相同构造：在关节维上对 **速度/加速度 token** 取平均，得到 $\mathbf{U}_t \in \mathbb{R}^{2H/3}$，再经扩张卷积栈 **Conv1d** + $\sigma$，得到 **逐帧标量**：

$$
\kappa_t = \text{InflectionNet}(\mathbf{U}_{1:T})_t \in (0,1),\quad t=1,\ldots,T.
$$

实现中记 `inflection_score[b,t] = κ_t`，并取 **`key_disc = κ`**（每帧一个判别强度，对所有关节共享）。

### 2.3 关节轴 Transformer

对每个时间步 $t$，将 $\{\mathbf{F}_{t,j}\}_{j=1}^J$ 视作长度为 $J$ 的序列，过 `spatial_transformer_layers` 层 **TransformerEncoder**（自注意力在 **关节维**），得到 $\mathbf{H}_{t,j} \in \mathbb{R}^H$。

### 2.4 整姿 pooling 与时间上下文

**整姿 frame token**（每一帧一个向量，概括 **该帧全体关节**）：

$$
\mathbf{z}_t^{(0)} = \frac{1}{J}\sum_{j=1}^{J} \mathbf{H}_{t,j} \in \mathbb{R}^H.
$$

再沿时间做 **Conv1d(kernel=3)** 残差，然后 **TransformerEncoder**（自注意力在 **时间维**），最后 **LayerNorm**，记输出为：

$$
\mathbf{z}_t \in \mathbb{R}^H,\quad t=1,\ldots,T.
$$

**语义：** $\mathbf{z}_t$ 是 **整段 clip 在时间 $t$ 的全局 posture latent**，不包含「逐个关节单独一条 spatial token 再送入 decoder」的路径。

---

## 3. Kinematic decoder（按关节，以关键性为条件）

Decoder 接收：

- **frame token** $\mathbf{z}_t$（广播到所有关节）；
- 关节身份嵌入 $\mathbf{e}_j \in \mathbb{R}^H$；
- **逐帧关键性** $\kappa_t$（标量，与 InflectionNet 输出一致）。

$$
\mathbf{g}_{t,j} = \mathrm{MLP}_{\mathrm{kf}}\big(\mathrm{concat}(\mathbf{z}_t,\mathbf{e}_j,\kappa_t)\big) \in \mathbb{R}^H.
$$

| 输出 | 约束 | 张量形状 $[B,T,J,\cdot]$ |
|------|------|---------------------------|
| duration | $d_{t,j} = d_{\min} + \mathrm{softplus}(\cdot) > 0$ | 标量 |
| confidence | $c_{t,j} = \sigma(\cdot) \in (0,1)$ | 标量 |
| Δpose | $\boldsymbol{\delta}_{t,j} \in \mathbb{R}^C$ | 与坐标维 $C$ 一致 |

$d_{\min}$ 对应实现中的 `min_joint_duration`（默认 1.0）。

**语义：** $d_{t,j},c_{t,j}$ 在 **已知该帧关键强度 $\kappa_t$** 的条件下由整姿 latent 与关节身份共同决定；**非关键帧**上 $\kappa_t$ 小，会通过下一节的门控压低对轨迹的贡献。

---

## 4. 按关节重构：时间 cumsum

定义 **duration 对幅度的有界缩放**（长 duration 时单步增量相对温和）：

$$
\sigma_d(d) = \frac{d}{d+1} \in (0,1).
$$

**单步关节空间增量**（**InflectionNet 关键性门控** $\kappa_t$；实现中对 $t=0$ 强制为 $\mathbf{0}$）：

$$
\mathbf{s}_{t,j} = \kappa_t\,c_{t,j}\,\sigma_d(d_{t,j})\,\boldsymbol{\delta}_{t,j} \in \mathbb{R}^C.
$$

**因果累加**（首帧锚定观测）：

$$
\hat{\mathbf{X}}_{0,j} = \mathbf{X}_{0,j},\quad
\hat{\mathbf{X}}_{t,j} = \mathbf{X}_{0,j} + \sum_{\tau=0}^{t} \mathbf{s}_{\tau,j},\quad t \ge 0,
$$

其中 $\mathbf{s}_{0,j}=\mathbf{0}$，故 $\hat{\mathbf{X}}_{0,j}$ 与观测一致。

等价实现：`inc[:,0,...] = 0`，`x_hat = x[:,0] + cumsum(inc, dim=time)`。

---

## 5. 分类头

将重建 $\hat{\mathbf{X}}$ 经 `Linear(C → H)` 映射到与 $\mathbf{z}_t$ 同维，在关节上 **mean pool** 得 $\tilde{\mathbf{z}}_t$，与 $\mathbf{z}_t$ 相加后 **LayerNorm**，再对时间 **mean pool**，线性分类：

$$
\boldsymbol{\ell} = \mathrm{Lin}_{\mathrm{cls}}\Big(\frac{1}{T}\sum_t \mathrm{LN}(\mathbf{z}_t + \mathrm{mean}_j\,\mathrm{Lin}_{\mathrm{pose}}(\hat{\mathbf{X}}_{t,j}))\Big).
$$

（标签在当前训练脚本中 **不进入** 分类损失，仅用于确定 $G$；若扩展多任务需另加 CE。）

---

## 6. 辅助损失与日志（与 `train.py` 对齐）

在 **root-relative** 空间计算 `rec_loss`（MSE）与 `mpjpe`（若 `root_canonical_supervision=True`）。

| 键 | 含义 |
|----|------|
| `keyframe_count_loss` | $(c_{t,j}\,\kappa_t)$ 在 $(T,J)$ 上求和再 batch 平均（门控后的软关键质量；调 `w_kcount`） |
| `motion_kinematic_loss` | $\rho_t = 1 - \frac{1}{J}\sum_j c_{t,j}\kappa_t$，与高运动量帧加权相乘 |
| `inflection_score` | InflectionNet 的 $\kappa_{1:T}$（`key_disc`），供可选 `w_inflect_salience` 对齐 |

STGT3 **有** InflectionNet（逐帧 $\kappa_t$），**无**离散 NMS `key_idx`、无 STGT2 风格 coverage $\rho$/$u$ 多槽 softmax。

---

## 7. 与 STGT / STGT2 的对比（选型参考）

| 项目 | STGT / STGT2 | STGT3 |
|------|----------------|-------|
| 关键帧 | 离散索引 + gather / kin-only softmax(STGT2) | **逐帧** InflectionNet $\kappa_t$；无 NMS 索引 |
| 解码输入 | frame / key token、几何关系等 | $\mathbf{z}_t$ + $\mathbf{e}_j$ + $\kappa_t$ |
| 重建 | posture + kin 多支路或 kin-only 积分 | **单支路** cumsum $\kappa\,(c,\sigma_d(d),\delta)$ |
| 可解释性 | key 时间位置、envelope | $\kappa_t$ 曲线 + $(t,j)$ 上 $c,d$ |

---

## 8. 训练超参（摘录）

- `hidden_dim`：需被 3 整除；`spatial_transformer_layers`、`num_transformer_layers`、`num_heads` 与 STGT2 类似用法。
- `max_keyframes`, `dt`, `min_center_distance` 等：构造函数为与 `train.py` 统一接口而保留，**当前 forward 未使用**。
- 数据：**MotionWindowDataset** 下每窗口 per-window 归一化（见 `data_utils.normalize_window`），与 v.1 文档中「旧 MotionSplitDataset 插值」路径不同。

---

## 9. 实现索引

| 模块 | 代码位置 |
|------|-----------|
| `STGT3` | `src/model/stgt3.py` |
| 导出 | `src/model/__init__.py` |
| 训练 | `src/train.py`：`--arch stgt3` |
