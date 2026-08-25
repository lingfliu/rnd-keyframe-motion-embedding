# KFNetV7：事件峰候选 + 残差熵选择

**无学习权重。** 事件图只提供**候选时刻**，不训练去拟合它。在这些峰上按 v7 的残差熵贪心选择，并用同一套 \(\Delta H\) 停条件；不必收完所有峰。

**实现：** `src/kf_v7/` · 默认：`--pool events --joint-weight hop_inv --interp gp`  
线性 / 全时刻候选仍可用，旧结果在 `runs/kf_v7`、`runs/kf_v7_gp`。本设定写到 `runs/kf_v7_event`。

```mermaid
flowchart TB
  X["运动窗口 X"] --> EV["事件图 → 峰集合 P"]
  X --> GP["端点线性均值 + RBF GP"]
  GP --> R["残差 R = X - Xhat"]
  R --> H["序列熵 H  +  逐帧 h_t"]
  EV --> PICK["t* = argmax_{t in P} h_t"]
  H --> PICK
  PICK --> ADD["S ← S ∪ t*  P ← P \\ t*"]
  ADD --> GP
  H --> STOP["ΔH 足够小则停"]
```

1. 先算冻结的运动学事件峰 \(P\)（末端加速度 + 脚速局部最小，边框无效，NMS）。  
2. 插值仍只用 \(S\cup\{0,T-1\}\)；\(S=\varnothing\) 时 \(\hat X\) 是端点 lerp。  
3. 每步只在剩余峰里取 \(t^\star=\arg\max h_t\)，试探 \(\Delta H\)，不够则停。  
4. 关节能量 \(e_t=\sum_j w_j\|R_{t,j}\|_2^2\)。`hop_inv`：\(d_j\) 为关节 0 沿骨架走到 \(j\) 的骨段数，\(w_j\propto 1/(d_j+1)\)（根 \(d_0=0\)）。笛卡尔误差沿链放大，远端权更小；若要强调手脚用 `--joint-weight legacy`。

序列熵与停条件与原先 v7 相同：

\[
H = \tfrac12\log\bar e + \bigl(-\sum_t p_t\log p_t\bigr),\qquad p_t\propto e_t.
\]

停：\(\Delta H < \tau_{\mathrm{rel}}|H_0|\)，或没有剩余峰，或 `max_keys`。

```bash
PYTHONPATH=src python -m kf_v7.run \
  --data-root runs/human36m_xyz --split val --run-dir runs/kf_v7_event \
  --pool events --joint-weight hop_inv --interp gp
```

全量 train / val / test（entropy 收敛曲线叠在 `runs/kf_v7_event/full/plots/entropy_vs_iter.png`）：

```bash
PYTHONPATH=src python -m kf_v7.full --data-root runs/human36m_xyz
```
