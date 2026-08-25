# KFNetV6：关键帧时刻 ↔ 事件峰匹配

**实现：** `src/kf_v6/` · **训练：** `python -m kf_v6.train` · **验证：** `python -m kf_v6.eval`

笛卡尔训练写入 `runs/kf_v6_xyz_v11`。每窗从清洗后的事件图取出离散高峰 \(\{p_j\}\)。模型最多 \(K_{\max}\) 个名额，每个有时刻 \(t_k\) 和使用门 \(u_k\)。闲置名额不占峰、不算多报。`best.pt` 按验证 **event F1** 保存。

事件图：末端加速度 + 触地极小；窗边 4 帧置零（差分无效）；局部极大后再 NMS。全身 acc 权重 0.1。

主损失（Sinkhorn 软分配 \(P\)）：

\[
\mathcal{L}
= \underbrace{\sum_{k,j} P_{kj}\,|t_k-p_j|/T}_{\mathrm{hit}}
+ \lambda_{\mathrm{fp}}\underbrace{\sum_k u_k P_{k,\emptyset}}_{\mathrm{FP}}
+ \lambda_{\mathrm{fn}}\underbrace{\sum_j \tilde w_j P_{\emptyset,j}}_{\mathrm{FN}}
+ 0.25\,\mathcal{L}_{\mathrm{use}}
+ 0.1\,\mathcal{L}_{\mathrm{gap}}
+ 0.05\|b\|_2^2.
\]

重构权重为 0；插值器对注意 stop-grad。

```bash
bash src/kf_v6/run_xyz.sh
```
