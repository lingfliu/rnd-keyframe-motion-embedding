# rnd-keyframe-motion-embedding

Keyframe-conditioned human motion modeling on **Human3.6M**-style NPZ splits. The trainable backbone is `**STGT`** (**S**patial-**T**emporal **G**raph + **T**ransformer): inflection-based keyframe **placement**, independent **duration / confidence**, a **coverage** softmax over background ρ vs kinematic slots, and **causal** kinematic accumulation plus a posture path.

---

## Model overview (`STGT`)

Given a clip X \in \mathbb{R}^{B\times T\times J\times C} (batch, time, joints, channels):


| Path                        | Role                                                                                                                                                                                                                                    |
| --------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Encoder**                 | Per-frame pose / velocity / acceleration streams concatenated → skeleton-aware spatial mixing → frame tokens \mathbf{z}_t → 1× temporal conv → Transformer encoder → \mathbf{z}_t \in \mathbb{R}^H.                                     |
| **InflectionNet**           | Dilated temporal Conv1d on \mathbf{v},\mathbf{a} (joint-mean); scores → NMS (+ forced first-frame key) picks **M key indices** \rightarrow key tokens \mathbf{e}_m.                                                                     |
| **Detector (on keys only)** | `duration_head` / `conf_head` on \mathbf{e}_m \rightarrow d_m, s_m (learnable biases on key 0).                                                                                                                                         |
| **Coverage**                | logits `ρ_head(z_t)` plus **forward-only** Gaussians: mass only if t \ge c_m; \mathrm{softmax} \rightarrow \rho_t (background) and u_{t,m} (kinematic).                                                                                 |
| **Posture branch**          | seed from (x_0, \mathbf{z}_0); \mathbf{b}_t = \mathrm{seed} + \mathrm{cumsum}_t(\rho_t \cdot \mathrm{step}(\mathbf{z}_t)); linear to joints \rightarrow \hat{X}^{(\mathrm{post})}_t.                                                    |
| **Kinematic branch**        | causal lag \tau^+*{t,m}=\max(0,t{-}c_m); Fourier features of \tau^+/d_m +\mathbf{e}m \rightarrow \boldsymbol{\psi}{t,m}; \mathrm{cumsum}t\sum_m u{t,m}\boldsymbol{\psi}*{t,m}; linear to joints \rightarrow \hat{X}^{(\mathrm{kin})}_t. |
| **Reconstruction**          | \hat{X}_t = \hat{X}^{(\mathrm{post})}_t + \hat{X}^{(\mathrm{kin})}_t.                                                                                                                                                                   |
| **Classifier**              | `LayerNorm`( \mathbf{z} + pooled `posture_to_token`(\hat{X}) ) \rightarrow mean over t \rightarrow action logits.                                                                                                                       |


Training combines reconstruction / smoothness / dynamics / diversity / temporal center spread / **coverage static** when \rho is high, etc.; see `src/train.py`.

---

## Network structure (Mermaid)

Rendered on GitHub (and most Markdown viewers that support **Mermaid**).

```mermaid
flowchart TB
  subgraph IN["Input"]
    X["Pose sequence X<br/>[B,T,J,C]"]
  end

  subgraph KIN_FEAT["Kinematic streams"]
    VVA["Concat pos / Δx / Δv tokens<br/>per joint"]
    ENC["Skeleton adjacency mixing<br/>+ joint & time embeddings"]
    Z["Frame tokens z_t<br/>mean over joints"]
    TCONV["Temporal Conv1d"]
    TR["Transformer Encoder"]
    ZOUT["z_t normalized"]
    VVA --> ENC --> Z --> TCONV --> TR --> ZOUT
  end

  subgraph INF["Inflection locator"]
    INFNET["Conv1d InflectionNet<br/>on pooled v,a"]
    NMS["NMS + first-frame key<br/>gather z at key indices"]
    E["Key tokens e_m"]
    INFNET --> NMS --> E
  end

  subgraph DET["Key-only heads"]
    DHD["duration_head(e_m)"]
    CHD["conf_head(e_m)<br/>→ d_m, s_m"]
    E --> DHD
    E --> CHD
  end

  subgraph COV["Coverage (causal)"]
    RH["rho_logit_head(z_t)"]
    KER["Forward-only kernels<br/>1[t≥c_m] · s_m · exp(-½(τ⁺/d_m)²)"]
    SM["Softmax → ρ_t , u_{t,m}"]
    ZOUT --> RH
    ZOUT --> KER
    DHD --> KER
    CHD --> KER
    RH --> SM
    KER --> SM
  end

  subgraph PST["Posture path"]
    SEED["posture_seed<br/>(x_0 ‖ z_0)"]
    STEP["cumsum_t ρ · posture_step(z_t)"]
    Pdec["posture_lat_to_joint<br/>→ X̂ᵖᵒˢᵗ"]
    ZOUT --> SEED
    ZOUT --> STEP
    SEED --> STEP --> Pdec
    SM -.->|"ρ"| STEP
  end

  subgraph KNM["Kinematic path (integral)"]
    REL["τ⁺ = ReLU(t - c_m)"]
    PSI["ψ_{t,m} = kinematic_pulse_mlp<br/>(e_m ‖ Fourier(τ⁺/d_m)) × 1[t≥c_m]"]
    CUM["cumsum_t Σ_m u ψ"]
    Kdec["kinematic_lat_to_joint<br/>→ X̂ᵏⁱⁿ"]
    E --> PSI
    DHD --> REL
    CHD --> REL
    REL --> PSI
    SM -.->|"u"| PSI
    PSI --> CUM --> Kdec
  end

  subgraph OUT["Outputs"]
    XHAT["X̂ = X̂ᵖᵒˢᵗ + X̂ᵏⁱⁿ"]
    CLS["Classifier on pooled<br/>LN(z + tok(X̂))"]
    LOG["Action logits"]
    Pdec --> XHAT
    Kdec --> XHAT
    ZOUT --> CLS
    XHAT --> CLS --> LOG
  end

  X --> VVA
  X --> INFNET
```



```mermaid
flowchart LR
  subgraph causal["Causal kernel (concept)"]
    tline["Discrete time t"]
    c["Center c"]
    ON["mass only if t ≥ c"]
    FALL["Gaussian decay<br/>along τ⁺ = t − c"]
    tline --> ON
    c --> ON
    ON --> FALL
  end
```



---

## Repository layout


| Path                      | Purpose                                                                                         |
| ------------------------- | ----------------------------------------------------------------------------------------------- |
| `src/model/stgt.py`       | **STGT** module (encoder, inflection, coverage, causal kinematics, reconstruction, classifier). |
| `src/train.py`            | Training loop, checkpoints `best.pt` / `last.pt`, `metrics.jsonl`.                              |
| `src/test.py`             | Evaluation & optional viz export.                                                               |
| `src/visualization_v2.py` | Per-frame GT vs reconstruction PNGs + temporal diagnostics.                                     |
| `src/dataloader/`         | Human3.6M NPZ loading helpers.                                                                  |
| `src/dataview/`           | Skeleton drawing + representation-aware viz.                                                    |


Run Python with `**PYTHONPATH=src`** so imports (`model`, `dataloader`, …) resolve:

```bash
export PYTHONPATH=src
python src/train.py --help
```

---

## Training (minimal)

Assume split NPZs under `$DATA_ROOT`: `train.npz`, `val.npz`, `test.npz` (poses + labels).

```bash
PYTHONPATH=src python src/train.py \
  --data-root "$DATA_ROOT" \
  --run-dir runs/my_run \
  --epochs 800 \
  --batch-size 32 \
  --lr 1e-3 \
  --seq-len 96 \
  --hidden-dim 576 \
  --layers 2 \
  --num-heads 4 \
  --num-keyframes 8 \
  --device auto
```

Artifacts: `runs/my_run/checkpoints/{best,last}.pt`, `runs/my_run/metrics.jsonl`.

---

## Visualization

```bash
PYTHONPATH=src python src/visualization_v2.py \
  --checkpoint runs/my_run/checkpoints/best.pt \
  --data-root "$DATA_ROOT" \
  --split val \
  --index 0 \
  --seq-len 96 \
  --output-dir runs/viz/sample0 \
  --device auto
```

---

## Methodology drafts

Extended write-ups live under `**docs/methodology-v1/**` (LaTeX sources).