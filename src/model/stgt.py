import math

import torch
import torch.nn as nn
import torch.nn.functional as F


H36M_SKELETON_CONNECTIONS = [
    # Spine: 0-7-8-9-10
    (0, 7),
    (7, 8),
    (8, 9),
    (9, 10),
    # Left arm: 8-11-12-13
    (8, 11),
    (11, 12),
    (12, 13),
    # Right arm: 8-14-15-16
    (8, 14),
    (14, 15),
    (15, 16),
    # Left leg: 0-4-5-6
    (0, 4),
    (4, 5),
    (5, 6),
    # Right leg: 0-1-2-3
    (0, 1),
    (1, 2),
    (2, 3),
]


class STGT(nn.Module):
    """
    ST-GNN + Transformer + semantic kinematic decomposition.

    1) Latent ``frame_tokens``: temporal Transformer over pose-derived tokens — used **only**
       to pool joint features for InflectionNet context (scores still from v/a) and for
       classifier fusion. Keyframe **indices** come from NMS on ``inflection_score``.
    2) **Reconstruction is entirely in pose space** ``ℝ^{B×T×J×3}``: background = causal sum
       of ρ-gated **observed** frame differences ``x_t−x_{t−1}``; kinematic = causal sum of
       coverage-weighted pulses ψ(t,m) where ψ is an MLP on **(x_t − x_{key_m})** and
       causal bandwidth features (no latent integral + linear decode to joints).
    3) Duration / confidence heads read **flattened key poses** ``x[key_m]``, not latent tokens.
    """

    def __init__(
        self,
        num_joints: int,
        num_frames: int,
        num_classes: int,
        in_channels: int = 3,
        hidden_dim: int = 192,
        num_transformer_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
        num_keyframes: int = 8,
        dt: float = 1.0,
        min_center_distance: float = 4.0,
        min_assignment_mass: float = 0.02,
        dyn_acc_weight: float = 0.5,
        eps: float = 1e-6,
        skeleton_connections: list[tuple[int, int]] | None = None,
        root_canonical_supervision: bool = True,
    ):
        super().__init__()
        self.num_joints = num_joints
        self.num_frames = num_frames
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.num_keyframes = num_keyframes
        self.dt = dt
        self.min_center_distance = min_center_distance
        self.min_assignment_mass = min_assignment_mass
        self.dyn_acc_weight = dyn_acc_weight
        self.eps = eps
        self.root_canonical_supervision = root_canonical_supervision
        self.skeleton_connections = (
            skeleton_connections
            if skeleton_connections is not None
            else H36M_SKELETON_CONNECTIONS
        )

        if hidden_dim % 3 != 0:
            raise ValueError("hidden_dim must be divisible by 3 for x/v/a streams.")
        stream_dim = hidden_dim // 3
        self.hidden_dim = hidden_dim

        self.pos_proj = nn.Linear(in_channels, stream_dim)
        self.vel_proj = nn.Linear(in_channels, stream_dim)
        self.acc_proj = nn.Linear(in_channels, stream_dim)

        inflection_in_dim = stream_dim * 2
        self.inflection_net = nn.Sequential(
            nn.Conv1d(inflection_in_dim, inflection_in_dim, kernel_size=5, padding=2, dilation=1),
            nn.GELU(),
            nn.Conv1d(inflection_in_dim, inflection_in_dim, kernel_size=5, padding=4, dilation=2),
            nn.GELU(),
            nn.Conv1d(inflection_in_dim, inflection_in_dim, kernel_size=5, padding=8, dilation=4),
            nn.GELU(),
            nn.Conv1d(inflection_in_dim, 1, kernel_size=1),
        )

        self.joint_pos = nn.Parameter(torch.randn(1, 1, num_joints, hidden_dim) * 0.02)
        self.time_pos = nn.Parameter(torch.randn(1, num_frames, 1, hidden_dim) * 0.02)

        # Skeleton-informed adjacency:
        # initialize from corrected skeleton connections and allow fine-tuning.
        base_adj = torch.eye(num_joints, dtype=torch.float32)
        for i, j in self.skeleton_connections:
            if i < num_joints and j < num_joints:
                base_adj[i, j] = 1.0
                base_adj[j, i] = 1.0
        self.adjacency = nn.Parameter(base_adj)
        self.register_buffer("adjacency_mask", (base_adj > 0).float())
        self.spatial_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.temporal_conv = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=True
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_transformer_layers
        )
        self.token_norm = nn.LayerNorm(hidden_dim)

        self.min_keyframe_duration = 2.0
        self.inflection_nms_kernel = 5
        self.num_rel_bands = 16

        pose_feat_dim = num_joints * in_channels

        self.duration_head = nn.Linear(pose_feat_dim, 1)
        self.conf_head = nn.Linear(pose_feat_dim, 1)
        self.first_frame_conf_bias = nn.Parameter(torch.tensor(1.0))
        self.first_frame_dur_bias = nn.Parameter(torch.tensor(0.5))

        # ρ logits: per-frame from observed pose flattening only.
        self.rho_logit_head = nn.Linear(pose_feat_dim, 1)

        # Pulse ψ in pose space: (x_t − x_key_m) + Fourier(τ) → Δ pose [J*C].
        kin_pose_in = pose_feat_dim + self.num_rel_bands
        self.kinematic_pulse_mlp = nn.Sequential(
            nn.Linear(kin_pose_in, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, pose_feat_dim),
        )

        self.posture_to_token = nn.Linear(in_channels, hidden_dim)

        self.classifier_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    @staticmethod
    def _causal_kinematic_lag(
        time_grid_1t1: torch.Tensor,
        key_centers_bk: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return raw lag τ=t−c and forward-only lag max(0, τ), shape [B, T, K]."""
        tau = time_grid_1t1 - key_centers_bk.unsqueeze(1)
        tau_fwd = F.relu(tau)
        return tau, tau_fwd

    @staticmethod
    def _forward_active_mask(tau_bt_k: torch.Tensor) -> torch.Tensor:
        """
        Hard onset at τ≥0. Key centers are discrete frame indices (no grad in τ w.r.t. c),
        avoiding backward-in-time kinematic mass.
        """
        return (tau_bt_k >= -1e-6).to(dtype=tau_bt_k.dtype)

    @staticmethod
    def _temporal_diff(x: torch.Tensor) -> torch.Tensor:
        # Preserve length by prepending first frame.
        return x - torch.cat([x[:, :1], x[:, :-1]], dim=1)

    @staticmethod
    def _root_relative(x: torch.Tensor) -> torch.Tensor:
        """Per-frame subtraction of joint-0 translation. x: [B, T, J, C]."""
        return x - x[:, :, 0:1, :]

    def _spatial_mix(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, J, D]
        # Keep non-edge entries exactly zero; normalize only over skeleton neighbors.
        adjacency = torch.relu(self.adjacency) * self.adjacency_mask
        adjacency = adjacency / (adjacency.sum(dim=-1, keepdim=True) + self.eps)
        spatial = torch.einsum("ij,btjd->btid", adjacency, x)
        return x + self.spatial_mlp(spatial)

    def _select_keyframes(
        self, tokens: torch.Tensor, scores: torch.Tensor, num_select: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # tokens: [B, T, D], scores: [B, T]
        b, t, d = tokens.shape
        k = min(self.num_keyframes if num_select is None else num_select, t)
        top_scores, top_idx = torch.topk(scores, k=k, dim=1)
        order = torch.argsort(top_idx, dim=1)
        top_idx = torch.gather(top_idx, 1, order)
        top_scores = torch.gather(top_scores, 1, order)
        gather_idx = top_idx.unsqueeze(-1).expand(b, k, d)
        key_tokens = torch.gather(tokens, 1, gather_idx)
        return key_tokens, top_scores

    def _relational_bands(self, rel: torch.Tensor) -> torch.Tensor:
        """
        rel: [B, T, K] normalized relative frame index to key center.
        Returns [B, T, K, num_rel_bands] Fourier features.
        """
        scales = (2.0 ** torch.linspace(
            0,
            7,
            int(self.num_rel_bands // 2),
            device=rel.device,
            dtype=rel.dtype,
        )).view(1, 1, 1, -1)
        ang = math.pi * rel.unsqueeze(-1) * scales
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    def _center_spacing_stats(
        self, centers: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if centers.size(1) <= 1:
            z = centers.new_zeros(())
            return z, z
        c1 = centers.unsqueeze(2)
        c2 = centers.unsqueeze(1)
        pair_dist = torch.abs(c1 - c2)
        eye_k = torch.eye(centers.size(1), device=centers.device, dtype=centers.dtype).unsqueeze(0)
        valid_pair = 1.0 - eye_k
        center_pair_dist = (pair_dist * valid_pair).sum(dim=(1, 2)) / (
            valid_pair.sum(dim=(1, 2)) + self.eps
        )
        avg_center_distance = center_pair_dist.mean()
        min_center_distance = (pair_dist + eye_k * 1e6).amin(dim=(1, 2)).mean()
        return avg_center_distance, min_center_distance

    def _motion_kinematic_loss(self, xt: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
        """Penalize posture mass rho on frames with large observed displacement (boosts kinematic softmax mass)."""
        if xt.size(1) < 2:
            return xt.new_zeros(())
        disp = torch.norm((xt[:, 1:] - xt[:, :-1]).flatten(start_dim=2), dim=-1)
        rho_m = rho[:, 1:]
        w = disp / (disp.mean(dim=1, keepdim=True) + self.eps)
        return (w * rho_m).mean()

    def _compute_aux_losses(
        self,
        x_target: torch.Tensor,
        x_hat: torch.Tensor,
        confidence: torch.Tensor,
        rho: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # Root-relative geometry: avoid penalizing global trajectory / pelvis drift the
        # model is not obligated to reconstruct (classification still uses absolute x).
        if self.root_canonical_supervision:
            xt = self._root_relative(x_target)
            xh = self._root_relative(x_hat)
        else:
            xt = x_target
            xh = x_hat

        rec_loss = F.mse_loss(xh, xt)
        mpjpe = torch.norm(xh - xt, dim=-1).mean()
        # V1 has no key_gate: sum of slot confidences as the soft keyframe count to push down.
        keyframe_count_loss = confidence.sum(dim=1).mean()
        motion_kinematic_loss = self._motion_kinematic_loss(xt, rho)

        return {
            "rec_loss": rec_loss,
            "mpjpe": mpjpe,
            "keyframe_count_loss": keyframe_count_loss,
            "motion_kinematic_loss": motion_kinematic_loss,
        }

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
        return_reconstruction: bool = False,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, dict[str, torch.Tensor]]
        | tuple[torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]
        | tuple[torch.Tensor, dict[str, torch.Tensor]]
    ):
        # x: [B, T, J, C]
        if x.ndim != 4:
            raise ValueError(f"Expected [B, T, J, C], got {x.shape}")
        if x.size(2) != self.num_joints:
            raise ValueError(
                f"Expected {self.num_joints} joints, got {x.size(2)} joints."
            )
        if x.size(3) != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} channels, got {x.size(3)} channels."
            )

        t = x.size(1)
        if t > self.num_frames:
            x = x[:, : self.num_frames]
            t = self.num_frames

        v = self._temporal_diff(x)
        a = self._temporal_diff(v)

        x_tok = self.pos_proj(x)
        v_tok = self.vel_proj(v)
        a_tok = self.acc_proj(a)
        feat = torch.cat([x_tok, v_tok, a_tok], dim=-1)  # [B, T, J, D]
        feat = feat + self.joint_pos + self.time_pos[:, :t]

        inflection_in = torch.cat([v_tok, a_tok], dim=-1).mean(dim=2)  # [B, T, D*2/3]
        inflection_out = self.inflection_net(inflection_in.transpose(1, 2)).squeeze(1)
        inflection_score = torch.sigmoid(inflection_out)  # [B, T]

        feat = self._spatial_mix(feat)

        # Frame tokens + local temporal conv + Transformer.
        frame_tokens = feat.mean(dim=2)  # [B, T, D]
        conv_tokens = self.temporal_conv(frame_tokens.transpose(1, 2)).transpose(1, 2)
        frame_tokens = frame_tokens + conv_tokens
        frame_tokens = self.temporal_encoder(frame_tokens)
        frame_tokens = self.token_norm(frame_tokens)

        # --- Key indices from InflectionNet (locator stays kinematic-space only). ---
        b = frame_tokens.size(0)
        k = min(self.num_keyframes, t)
        first_idx = torch.zeros(b, 1, dtype=torch.long, device=x.device)

        if k > 1:
            nms_kernel = min(self.inflection_nms_kernel, t)
            if nms_kernel % 2 == 0:
                nms_kernel = max(1, nms_kernel - 1)

            selected_idx = []
            for batch_idx in range(b):
                sr = inflection_score[batch_idx]
                score_row = torch.cat(
                    [sr.new_full((1,), -1.0), sr[1:]], dim=0
                )
                pooled_row = F.max_pool1d(
                    score_row.view(1, 1, t),
                    kernel_size=nms_kernel,
                    stride=1,
                    padding=nms_kernel // 2,
                ).view(t)
                nms_mask = (score_row >= (pooled_row - self.eps)) & (score_row > 0.0)
                nms_idx = torch.nonzero(nms_mask, as_tuple=False).flatten()

                if nms_idx.numel() > 0:
                    nms_scores = score_row[nms_idx]
                    nms_order = torch.argsort(nms_scores, descending=True)
                    picked = nms_idx[nms_order][: k - 1]
                else:
                    picked = score_row.new_empty((0,), dtype=torch.long)

                if picked.numel() < (k - 1):
                    remaining_mask = torch.ones(t, dtype=torch.bool, device=x.device)
                    remaining_mask[0] = False
                    if picked.numel() > 0:
                        remaining_mask[picked] = False
                    remaining_idx = torch.nonzero(remaining_mask, as_tuple=False).flatten()
                    remaining_scores = score_row[remaining_idx]
                    remaining_order = torch.argsort(remaining_scores, descending=True)
                    supplement = remaining_idx[remaining_order][: (k - 1 - picked.numel())]
                    picked = torch.cat([picked, supplement], dim=0)

                picked, _ = torch.sort(picked)
                selected_idx.append(torch.cat([first_idx[batch_idx], picked], dim=0))

            key_idx = torch.stack(selected_idx, dim=0)
        else:
            key_idx = first_idx

        key_centers = key_idx.float()
        batch_ar = torch.arange(b, device=x.device).unsqueeze(1)
        key_x = x[batch_ar, key_idx]

        key_feat = key_x.reshape(b, k, -1)
        raw_dur_k = self.duration_head(key_feat).squeeze(-1)
        raw_conf_k = self.conf_head(key_feat).squeeze(-1)
        key_duration = self.min_keyframe_duration + F.softplus(raw_dur_k) + self.eps
        key_confidence = torch.sigmoid(raw_conf_k)
        first_frame_conf_prior = torch.sigmoid(self.first_frame_conf_bias)
        first_frame_dur_prior = F.softplus(self.first_frame_dur_bias)
        # Avoid in-place writes on differentiable tensors — MPS autograd rejects them here.
        key_conf_first = torch.maximum(
            key_confidence[:, :1],
            first_frame_conf_prior.view(1, 1).expand(b, 1),
        )
        key_confidence = torch.cat([key_conf_first, key_confidence[:, 1:]], dim=1)
        dur_first = key_duration[:, :1] + first_frame_dur_prior.view(1, 1).expand(b, 1)
        key_duration = torch.cat([dur_first, key_duration[:, 1:]], dim=1)

        key_scores = torch.gather(inflection_score, 1, key_idx)

        # --- Coverage π_t = softmax(ρ_logit, log kernel masses): background + kinematic slots. ---
        time_grid = torch.arange(t, device=x.device, dtype=key_centers.dtype).view(1, t, 1)
        # --- Causal coverage / kinematics: only frames t >= center get key mass. ---
        tau, tau_fwd = self._causal_kinematic_lag(time_grid, key_centers)
        forward_active = self._forward_active_mask(tau)
        pose_flat = x.reshape(b, t, -1)
        rho_logit = self.rho_logit_head(pose_flat).squeeze(-1)  # [B, T]
        kernel = (
            forward_active
            * key_confidence.unsqueeze(1)
            * torch.exp(
                -0.5
                * (
                    tau_fwd
                    / (key_duration.unsqueeze(1) + self.eps)
                )
                ** 2
            )
        )
        logit_kin = torch.log(kernel + self.eps)
        cov_logits = torch.cat([rho_logit.unsqueeze(-1), logit_kin], dim=-1)
        coverage_probs = F.softmax(cov_logits, dim=-1)
        rho = coverage_probs[..., 0]
        u = coverage_probs[..., 1:]

        # --- Kinematic integral in pose space: cumsum of Σ_m u ψ_m (ψ is Δ-pose from x). ---
        rel = tau_fwd / (key_duration.unsqueeze(1) + self.eps)
        bands = self._relational_bands(rel)
        delta_pose = x.unsqueeze(2) - key_x.unsqueeze(1)
        pulse_in = torch.cat([delta_pose.reshape(b, t, k, -1), bands], dim=-1)
        psi_flat = self.kinematic_pulse_mlp(pulse_in)
        psi = psi_flat.view(b, t, k, self.num_joints, self.in_channels)
        kin_step = (
            u.unsqueeze(-1).unsqueeze(-1)
            * psi
            * forward_active.unsqueeze(-1).unsqueeze(-1)
        ).sum(dim=2)
        t0_mask = kin_step.new_ones((b, t, 1, 1))
        t0_mask[:, 0, :, :] = 0.0
        kin_step = kin_step * t0_mask
        kin_joint = torch.cumsum(kin_step, dim=1)

        # --- Background / posture path: ρ-gated cumulative **observed** frame differences. ---
        dx = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], dim=1)
        post_joint = x[:, :1] + torch.cumsum(rho.unsqueeze(-1).unsqueeze(-1) * dx, dim=1)

        x_hat = post_joint + kin_joint

        posture_tokens = self.posture_to_token(x_hat).mean(dim=2)
        fused_tokens = self.token_norm(frame_tokens + posture_tokens)
        logits = self.classifier(self.classifier_norm(fused_tokens.mean(dim=1)))

        recon = {
            "x_input": x,
            "x_recon": x_hat,
            "rho": rho,
            "u": u,
            "coverage_probs": coverage_probs,
            "beta": u,
            "inflection_score": inflection_score,
            "key_indices": key_idx,
            "key_centers": key_centers,
            "key_durations": key_duration,
            "key_confidence": key_confidence,
        }

        if not return_aux and not return_reconstruction:
            return logits

        aux = self._compute_aux_losses(
            x_target=x,
            x_hat=x_hat,
            confidence=key_confidence,
            rho=rho,
        )
        acd, mcd = self._center_spacing_stats(key_centers)
        aux["avg_center_distance"] = acd
        aux["min_center_distance"] = mcd
        aux["avg_key_score"] = key_scores.mean()
        aux["avg_gate"] = rho.mean()
        aux["avg_rho"] = rho.mean()
        aux["avg_kin_mass"] = (1.0 - rho).mean()
        aux["avg_inflection_score"] = inflection_score.mean()
        aux["inflection_sparsity"] = (inflection_score > 0.5).float().mean()
        aux["first_key_confidence"] = key_confidence[:, 0].mean()
        aux["first_key_duration"] = key_duration[:, 0].mean()
        aux["inflection_score"] = inflection_score
        if return_aux and return_reconstruction:
            return logits, aux, recon
        if return_aux:
            return logits, aux
        return logits, recon
