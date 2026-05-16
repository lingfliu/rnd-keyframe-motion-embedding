"""
STGT3 — InflectionNet per-frame key discrimination + whole-posture frame tokens.

**InflectionNet** (v/a streams, joint-mean) produces ``inflection_score ∈ (0,1)^{B×T}`` — a
**per-frame keyframe likelihood** (same family as STGT/STGT2).

**Encoder** pools joint features to **frame_token** ``z_t`` (whole posture latent per time).

**Kinematic decoder** (per ``t,j``): ``MLP(concat(z_t, e_j, key_disc_t))`` → **duration**,
**confidence**, **Δpose**. **Single reconstruction branch:**
``inc_t = key_disc_t · c_{t,j} · σ(d_{t,j}) · δ_{t,j}`` (zero at ``t=0``), then cumsum from ``x_0``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class STGT3(nn.Module):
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
        root_canonical_supervision: bool = True,
        min_joint_duration: float = 1.0,
    ):
        super().__init__()
        _ = (max_keyframes, dt, min_center_distance, min_assignment_mass, dyn_acc_weight)
        self.num_joints = num_joints
        self.num_frames = num_frames
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.eps = eps
        self.root_canonical_supervision = root_canonical_supervision
        self.min_joint_duration = min_joint_duration

        if hidden_dim % 3 != 0:
            raise ValueError("hidden_dim must be divisible by 3 for x/v/a streams.")
        stream_dim = hidden_dim // 3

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

        # Identity which joint is decoded; frame_token alone is whole-posture, not per joint.
        self.joint_embed = nn.Embedding(num_joints, hidden_dim)

        fused_in = 2 * hidden_dim + 1
        self.kf_dec = nn.Sequential(
            nn.Linear(fused_in, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.dur_raw = nn.Linear(hidden_dim, 1)
        self.conf_raw = nn.Linear(hidden_dim, 1)
        self.delta_raw = nn.Linear(hidden_dim, in_channels)

        self.posture_to_token = nn.Linear(in_channels, hidden_dim)
        self.classifier_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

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

    def _motion_kinematic_loss(self, xt: torch.Tensor, rho_proxy: torch.Tensor) -> torch.Tensor:
        if xt.size(1) < 2:
            return xt.new_zeros(())
        disp = torch.norm((xt[:, 1:] - xt[:, :-1]).flatten(start_dim=2), dim=-1)
        rho_m = rho_proxy[:, 1:]
        w = disp / (disp.mean(dim=1, keepdim=True) + self.eps)
        return (w * rho_m).mean()

    def _compute_aux_losses(
        self,
        x_target: torch.Tensor,
        x_hat: torch.Tensor,
        joint_conf: torch.Tensor,
        rho_proxy: torch.Tensor,
        key_disc: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if self.root_canonical_supervision:
            xt = self._root_relative(x_target)
            xh = self._root_relative(x_hat)
        else:
            xt = x_target
            xh = x_hat

        rec_loss = F.mse_loss(xh, xt)
        mpjpe = torch.norm(xh - xt, dim=-1).mean()
        keyframe_count_loss = (joint_conf * key_disc.unsqueeze(-1)).sum(dim=(1, 2)).mean()
        motion_kinematic_loss = self._motion_kinematic_loss(xt, rho_proxy)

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

        inflection_in = torch.cat([v_tok, a_tok], dim=-1).mean(dim=2)
        inflection_out = self.inflection_net(inflection_in.transpose(1, 2)).squeeze(1)
        inflection_score = torch.sigmoid(inflection_out)
        key_disc = inflection_score

        h = self._joint_transformer(feat)

        frame_tokens = h.mean(dim=2)
        conv_tokens = self.temporal_conv(frame_tokens.transpose(1, 2)).transpose(1, 2)
        frame_tokens = frame_tokens + conv_tokens
        frame_tokens = self.temporal_encoder(frame_tokens)
        frame_tokens = self.token_norm(frame_tokens)

        ft_j = frame_tokens.unsqueeze(2).expand(b, t, self.num_joints, self.hidden_dim)
        j_idx = torch.arange(self.num_joints, device=x.device)
        je = self.joint_embed(j_idx).view(1, 1, self.num_joints, self.hidden_dim).expand(
            b, t, -1, -1
        )
        kd = key_disc.unsqueeze(-1).unsqueeze(-1).expand(b, t, self.num_joints, 1)
        dec_in = torch.cat([ft_j, je, kd], dim=-1)
        dec_h = self.kf_dec(dec_in)

        joint_duration = self.min_joint_duration + F.softplus(self.dur_raw(dec_h).squeeze(-1))
        joint_confidence = torch.sigmoid(self.conf_raw(dec_h).squeeze(-1))
        delta_pose = self.delta_raw(dec_h)

        # Bounded positive scale from duration; key_disc gates contribution (InflectionNet).
        dur_scale = joint_duration / (joint_duration + 1.0)
        inc = (
            key_disc[:, :, None, None]
            * joint_confidence.unsqueeze(-1)
            * dur_scale.unsqueeze(-1)
            * delta_pose
        )
        inc[:, 0, :, :] = 0.0

        x_hat = x[:, :1] + torch.cumsum(inc, dim=1)

        posture_tokens = self.posture_to_token(x_hat).mean(dim=2)
        fused_tokens = self.classifier_norm(frame_tokens + posture_tokens)
        logits = self.classifier(fused_tokens.mean(dim=1))

        eff_conf = joint_confidence * key_disc.unsqueeze(-1)
        rho_proxy = 1.0 - eff_conf.mean(dim=2).clamp(0.0, 1.0)

        recon = {
            "x_input": x,
            "x_recon": x_hat,
            "joint_duration": joint_duration,
            "joint_confidence": joint_confidence,
            "joint_increment": inc,
            "frame_tokens": frame_tokens,
            "inflection_score": inflection_score,
            "key_disc": key_disc,
        }

        if not return_aux and not return_reconstruction:
            return logits

        aux = self._compute_aux_losses(x, x_hat, joint_confidence, rho_proxy, key_disc)
        z = frame_tokens.new_zeros(())
        aux["avg_center_distance"] = z
        aux["min_center_distance"] = z
        aux["avg_key_score"] = key_disc.mean()
        aux["avg_gate"] = key_disc.mean()
        aux["avg_rho"] = rho_proxy.mean()
        aux["avg_kin_mass"] = (joint_confidence * key_disc.unsqueeze(-1)).mean()
        aux["avg_inflection_score"] = inflection_score.mean()
        aux["inflection_sparsity"] = (inflection_score > 0.5).float().mean()
        aux["first_key_confidence"] = joint_confidence[:, 0, 0].mean()
        aux["first_key_duration"] = joint_duration[:, 0, 0].mean()
        aux["avg_key_gate"] = key_disc.mean()
        aux["soft_key_count"] = (joint_confidence * key_disc.unsqueeze(-1)).sum(dim=(1, 2)).mean()
        aux["inflection_score"] = inflection_score
        if return_aux and return_reconstruction:
            return logits, aux, recon
        if return_aux:
            return logits, aux
        return logits, recon
