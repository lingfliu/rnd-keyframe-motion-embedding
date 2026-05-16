"""
STGT5 — residual-driven InflectionNet + per-joint keyframe duration/confidence.

Key design (based on STGT2 causal propagation backbone):
  1) **Residual-driven InflectionNet**: coarse constant-velocity extrapolation from frame 0
     produces ``x_coarse``; frame-wise residual norm ``||x - x_coarse||`` feeds InflectionNet.
     Keyframes are selected where the simple extrapolation model breaks down.
  2) **Per-joint duration / confidence**: each keyframe outputs ``duration[m,j]`` and
     ``confidence[m,j]``, allowing different joints to have different propagation radii
     and response strengths to the same keyframe.
  3) **Unnormalized per-joint assignment**: no softmax across keyframes — a joint at frame t
     may receive near-zero total influence if all keyframes are far / low confidence.
     ``coverage[t,j] = Σ_m kernel[t,m,j]`` gates the kinematic increment.
  4) **Causal exponential decay**: ``exp(-τ_fwd / (d[m,j] · τ₀))``, forward-only.
  5) **First-frame anchor**: frame 0 always selected as keyframe with learnable per-joint
     confidence floor / duration bias.
  6) **Pure kinematic reconstruction**: ``x̂ = x₀ + cumsum(kin_step)``, no observation leakage.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from kinematics.h36m_fk import angles_sequence_to_xyz_torch


H36M_SKELETON_CONNECTIONS = [
    (0, 7),
    (7, 8),
    (8, 9),
    (9, 10),
    (8, 11),
    (11, 12),
    (12, 13),
    (8, 14),
    (14, 15),
    (15, 16),
    (0, 4),
    (4, 5),
    (5, 6),
    (0, 1),
    (1, 2),
    (2, 3),
]


class STGT5(nn.Module):
    def __init__(
        self,
        num_joints: int,
        num_frames: int,
        num_classes: int,
        in_channels: int = 3,
        hidden_dim: int = 192,
        num_transformer_layers: int = 2,
        num_heads: int = 4,
        spatial_transformer_layers: int = 2,
        dropout: float = 0.1,
        max_keyframes: int = 8,
        dt: float = 1.0,
        min_center_distance: float = 4.0,
        min_assignment_mass: float = 0.02,
        dyn_acc_weight: float = 0.5,
        eps: float = 1e-6,
        skeleton_connections: list[tuple[int, int]] | None = None,
        root_canonical_supervision: bool = True,
        kernel_temp_init: float = 1.0,
        min_joint_duration: float = 2.0,
    ):
        super().__init__()
        self.num_joints = num_joints
        self.num_frames = num_frames
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.max_keyframes = max_keyframes
        self.dt = dt
        self.min_center_distance = min_center_distance
        self.min_assignment_mass = min_assignment_mass
        self.dyn_acc_weight = dyn_acc_weight
        self.eps = eps
        self.root_canonical_supervision = root_canonical_supervision
        self.min_joint_duration = min_joint_duration
        self._skeleton_connections = (
            skeleton_connections if skeleton_connections is not None else H36M_SKELETON_CONNECTIONS
        )

        if hidden_dim % 3 != 0:
            raise ValueError("hidden_dim must be divisible by 3 for x/v/a streams.")
        stream_dim = hidden_dim // 3
        self.hidden_dim = hidden_dim

        self.pos_proj = nn.Linear(in_channels, stream_dim)
        self.vel_proj = nn.Linear(in_channels, stream_dim)
        self.acc_proj = nn.Linear(in_channels, stream_dim)

        inflection_in_dim = stream_dim * 2
        self.residual_proj = nn.Linear(1, inflection_in_dim)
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

        sp_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.spatial_encoder = nn.TransformerEncoder(
            sp_layer, num_layers=int(spatial_transformer_layers)
        )

        self.temporal_conv = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size=3, padding=1, bias=True
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            enc_layer, num_layers=num_transformer_layers
        )
        self.token_norm = nn.LayerNorm(hidden_dim)

        self.inflection_nms_kernel = 5
        self.num_rel_bands = 16

        pose_feat_dim = num_joints * in_channels

        self.duration_head = nn.Linear(pose_feat_dim, num_joints)
        self.conf_head = nn.Linear(pose_feat_dim, num_joints)
        self.first_frame_conf_bias = nn.Parameter(torch.ones(1, num_joints))
        self.first_frame_dur_bias = nn.Parameter(torch.full((1, num_joints), 0.5))

        self.kernel_temp = nn.Parameter(torch.tensor(float(kernel_temp_init)))

        kin_pose_in = pose_feat_dim + self.num_rel_bands
        self.force_pulse_mlp = nn.Sequential(
            nn.Linear(kin_pose_in, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, pose_feat_dim),
        )

        self.key_gate_head = nn.Linear(pose_feat_dim, 1)

        self.posture_to_token = nn.Linear(in_channels, hidden_dim)

        self.classifier_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    @staticmethod
    def _causal_kinematic_lag(
        time_grid_1t1: torch.Tensor,
        key_centers_bk: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tau = time_grid_1t1 - key_centers_bk.unsqueeze(1)
        tau_fwd = F.relu(tau)
        return tau, tau_fwd

    @staticmethod
    def _forward_active_mask(tau_bt_k: torch.Tensor) -> torch.Tensor:
        return (tau_bt_k >= -1e-6).to(dtype=tau_bt_k.dtype)

    @staticmethod
    def _temporal_diff(x: torch.Tensor) -> torch.Tensor:
        return x - torch.cat([x[:, :1], x[:, :-1]], dim=1)

    @staticmethod
    def _root_relative(x: torch.Tensor) -> torch.Tensor:
        return x - x[:, :, 0:1, :]

    def _joint_transformer(self, feat: torch.Tensor) -> torch.Tensor:
        b, t, j, d = feat.shape
        h = feat.reshape(b * t, j, d)
        h = self.spatial_encoder(h)
        return h.reshape(b, t, j, d)

    def _relational_bands(self, rel: torch.Tensor) -> torch.Tensor:
        scales = (
            2.0 ** torch.linspace(
                0,
                7,
                int(self.num_rel_bands // 2),
                device=rel.device,
                dtype=rel.dtype,
            )
        ).view(1, 1, 1, -1)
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

    def _compute_aux_losses(
        self,
        x_target: torch.Tensor,
        x_hat: torch.Tensor,
        coverage: torch.Tensor,
        key_gate: torch.Tensor,
        key_confidence: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if self.root_canonical_supervision:
            xt = self._root_relative(x_target)
            xh = self._root_relative(x_hat)
        else:
            xt = x_target
            xh = x_hat

        rec_loss = F.mse_loss(xh, xt)
        mpjpe = torch.norm(xh - xt, dim=-1).mean()

        target_disp = torch.norm(
            (xt[:, 1:] - xt[:, :-1]).flatten(start_dim=2), dim=-1
        )
        recon_disp = torch.norm(
            (xh[:, 1:] - xh[:, :-1]).flatten(start_dim=2), dim=-1
        )
        smooth_loss = F.mse_loss(recon_disp, target_disp)

        v_target = self._temporal_diff(xt)
        v_hat = self._temporal_diff(xh)
        a_target = self._temporal_diff(v_target)
        a_hat = self._temporal_diff(v_hat)
        dyn_loss = F.mse_loss(v_hat, v_target) + self.dyn_acc_weight * F.mse_loss(a_hat, a_target)

        soft_key_count = (key_confidence * key_gate.unsqueeze(-1)).mean(dim=(1, 2)).mean()
        keyframe_count_loss = soft_key_count

        if coverage.size(1) > 1:
            disp_w = target_disp / (target_disp.mean(dim=1, keepdim=True) + self.eps)
            rho = 1.0 - coverage[:, 1:].clamp(0.0, 1.0)
            motion_kinematic_loss = (disp_w * rho.mean(dim=-1)).mean()
        else:
            motion_kinematic_loss = coverage.new_zeros(())

        xt_xyz = angles_sequence_to_xyz_torch(x_target)
        xh_xyz = angles_sequence_to_xyz_torch(x_hat)
        if self.root_canonical_supervision:
            xt_xyz = self._root_relative(xt_xyz)
            xh_xyz = self._root_relative(xh_xyz)
        fk_spatial_mse = F.mse_loss(xh_xyz, xt_xyz)
        fk_mpjpe = torch.norm(xh_xyz - xt_xyz, dim=-1).mean()

        return {
            "rec_loss": rec_loss,
            "mpjpe": mpjpe,
            "smooth_loss": smooth_loss,
            "dyn_loss": dyn_loss,
            "keyframe_count_loss": keyframe_count_loss,
            "motion_kinematic_loss": motion_kinematic_loss,
            "fk_spatial_mse": fk_spatial_mse,
            "fk_mpjpe": fk_mpjpe,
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
        if x.ndim != 4:
            raise ValueError(f"Expected [B, T, J, C], got {x.shape}")
        if x.size(2) != self.num_joints:
            raise ValueError(f"Expected {self.num_joints} joints, got {x.size(2)} joints.")
        if x.size(3) != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {x.size(3)} channels.")

        t = x.size(1)
        if t > self.num_frames:
            x = x[:, : self.num_frames]
            t = self.num_frames

        b = x.size(0)

        v = self._temporal_diff(x)
        a = self._temporal_diff(v)

        x_tok = self.pos_proj(x)
        v_tok = self.vel_proj(v)
        a_tok = self.acc_proj(a)
        feat = torch.cat([x_tok, v_tok, a_tok], dim=-1)
        feat = feat + self.joint_pos + self.time_pos[:, :t]

        v0_delta = x[:, 1:2] - x[:, :1]
        t_grid = torch.arange(t, device=x.device, dtype=x.dtype).view(1, t, 1, 1)
        x_coarse = x[:, :1] + t_grid * v0_delta
        residual = x - x_coarse
        residual_norm = torch.norm(residual.flatten(start_dim=2), dim=-1)
        residual_norm = residual_norm / (residual_norm.max(dim=1, keepdim=True)[0] + self.eps)

        inflection_feat = self.residual_proj(residual_norm.unsqueeze(-1))
        inflection_out = self.inflection_net(inflection_feat.transpose(1, 2)).squeeze(1)
        inflection_score = torch.sigmoid(inflection_out)

        feat = self._joint_transformer(feat)

        frame_tokens = feat.mean(dim=2)
        conv_tokens = self.temporal_conv(frame_tokens.transpose(1, 2)).transpose(1, 2)
        frame_tokens = frame_tokens + conv_tokens
        frame_tokens = self.temporal_encoder(frame_tokens)
        frame_tokens = self.token_norm(frame_tokens)

        k = min(self.max_keyframes, t)
        first_idx = torch.zeros(b, 1, dtype=torch.long, device=x.device)

        if k > 1:
            nms_kernel = min(self.inflection_nms_kernel, t)
            if nms_kernel % 2 == 0:
                nms_kernel = max(1, nms_kernel - 1)

            selected_idx = []
            for batch_idx in range(b):
                sr = inflection_score[batch_idx]
                score_row = torch.cat([sr.new_full((1,), -1.0), sr[1:]], dim=0)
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
        raw_dur_k = self.duration_head(key_feat)
        raw_conf_k = self.conf_head(key_feat)
        key_duration = self.min_joint_duration + F.softplus(raw_dur_k) + self.eps
        key_confidence = torch.sigmoid(raw_conf_k)

        first_frame_conf_prior = torch.sigmoid(self.first_frame_conf_bias).view(1, 1, self.num_joints)
        first_frame_dur_prior = F.softplus(self.first_frame_dur_bias).view(1, 1, self.num_joints)
        key_conf_first = torch.maximum(key_confidence[:, :1], first_frame_conf_prior)
        key_confidence = torch.cat([key_conf_first, key_confidence[:, 1:]], dim=1)
        dur_first = key_duration[:, :1] + first_frame_dur_prior
        key_duration = torch.cat([dur_first, key_duration[:, 1:]], dim=1)

        key_gate = torch.sigmoid(self.key_gate_head(key_feat).squeeze(-1))

        key_scores = torch.gather(inflection_score, 1, key_idx)

        time_grid = torch.arange(t, device=x.device, dtype=key_centers.dtype).view(1, t, 1)
        tau, tau_fwd = self._causal_kinematic_lag(time_grid, key_centers)
        forward_active = self._forward_active_mask(tau)
        forward_active_j = forward_active.unsqueeze(-1)

        lam = key_duration.unsqueeze(1).clamp_min(self.eps)
        decay_scale = F.softplus(self.kernel_temp) + self.eps
        envelope = torch.exp(-tau_fwd.unsqueeze(-1) / (lam * decay_scale))

        kernel = (
            forward_active_j
            * key_confidence.unsqueeze(1)
            * key_gate.unsqueeze(1).unsqueeze(-1)
            * envelope
        )

        coverage = kernel.sum(dim=2)

        key_dur_for_bands = key_duration.mean(dim=-1)
        rel = tau_fwd / (key_dur_for_bands.unsqueeze(1) + self.eps)
        bands = self._relational_bands(rel)
        anchor_pose = x[:, 0]
        key_rel = (key_x - anchor_pose.unsqueeze(1)).reshape(b, k, -1)
        key_rel_bt = key_rel.view(b, 1, k, -1).expand(b, t, k, -1)
        pulse_in = torch.cat([key_rel_bt, bands], dim=-1)
        psi_flat = self.force_pulse_mlp(pulse_in)
        psi = psi_flat.view(b, t, k, self.num_joints, self.in_channels)

        kin_step = (
            kernel.unsqueeze(-1)
            * psi
            * forward_active_j.unsqueeze(-1)
        ).sum(dim=2)
        t0_mask = torch.ones(b, t, 1, 1, device=x.device)
        t0_mask[:, 0, :, :] = 0.0
        kin_step = kin_step * t0_mask
        kin_joint = torch.cumsum(kin_step, dim=1)

        anchor = x[:, :1]
        x_hat = anchor + kin_joint
        x_bg = anchor.expand(b, t, self.num_joints, self.in_channels)
        x_kin = x_hat - x_bg

        posture_tokens = self.posture_to_token(x_hat).mean(dim=2)
        fused_tokens = self.token_norm(frame_tokens + posture_tokens)
        logits = self.classifier(self.classifier_norm(fused_tokens.mean(dim=1)))

        coverage_probs = torch.cat(
            [coverage.new_zeros(b, t, 1), coverage],
            dim=-1,
        )

        recon = {
            "x_input": x,
            "x_recon": x_hat,
            "x_bg": x_bg,
            "x_kin": x_kin,
            "x_coarse": x_coarse,
            "residual_norm": residual_norm,
            "coverage": coverage,
            "beta": kernel,
            "inflection_score": inflection_score,
            "key_indices": key_idx,
            "key_centers": key_centers,
            "key_durations": key_duration,
            "key_confidence": key_confidence,
            "key_gate": key_gate,
        }

        if not return_aux and not return_reconstruction:
            return logits

        aux = self._compute_aux_losses(
            x_target=x,
            x_hat=x_hat,
            coverage=coverage,
            key_gate=key_gate,
            key_confidence=key_confidence,
        )
        acd, mcd = self._center_spacing_stats(key_centers)
        aux["avg_center_distance"] = acd
        aux["min_center_distance"] = mcd
        aux["avg_key_score"] = key_scores.mean()
        aux["avg_gate"] = coverage.mean()
        aux["avg_rho"] = 1.0 - coverage.clamp(0.0, 1.0).mean()
        aux["avg_kin_mass"] = coverage.amax(dim=2).mean()
        aux["avg_inflection_score"] = inflection_score.mean()
        aux["inflection_sparsity"] = (inflection_score > 0.5).float().mean()
        aux["first_key_confidence"] = key_confidence[:, 0].mean()
        aux["first_key_duration"] = key_duration[:, 0].mean()
        aux["avg_key_gate"] = key_gate.mean()
        aux["soft_key_count"] = key_gate.sum(dim=1).mean()
        aux["inflection_score"] = inflection_score
        aux["avg_coverage"] = coverage.mean()
        if return_aux and return_reconstruction:
            return logits, aux, recon
        if return_aux:
            return logits, aux
        return logits, recon
