"""
STGT4 — soft keyframe decision + kinematic per-joint transition decoder.

Design choices aligned with docs/ALGORITHM-stgt4.md:
  * 3-stream kinematic input (x/v/a) + learnable joint/time positional embeddings.
  * Spatial-temporal encoder: adjacency-guided spatial message passing (GNN-style)
    + joint-axis Transformer + temporal Conv/Transformer.
  * InflectionNet consumes encoder frame tokens and outputs per-frame key scores.
  * Soft decision mode is used (key_decision = sigmoid(score)).
  * Detection module predicts per-(t,j) duration/confidence/delta from encoded features
    and key decision.
  * Single-branch reconstruction via cumulative transition increments, anchored at frame 0.
  * Reconstruction loss uses frame-wise mean cosine distance.
"""

from __future__ import annotations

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


class STGT4(nn.Module):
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
        # Blend local and global cosine reconstruction for better scale/stability.
        self.rec_cosine_alpha = 0.8
        # Total rec_loss = angle-space cosine + spatial-space MSE (after FK).
        self.rec_spatial_mse_weight = 1.0
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
            )

        # Relaxed split: hidden_dim does not need to be divisible by 3.
        base = hidden_dim // 3
        stream_dims = [base, base, hidden_dim - 2 * base]
        self.stream_dims = tuple(stream_dims)
        x_dim, v_dim, a_dim = self.stream_dims

        self.pos_proj = nn.Linear(in_channels, x_dim)
        self.vel_proj = nn.Linear(in_channels, v_dim)
        self.acc_proj = nn.Linear(in_channels, a_dim)

        self.joint_pos = nn.Parameter(torch.randn(1, 1, num_joints, hidden_dim) * 0.02)
        self.time_pos = nn.Parameter(torch.randn(1, num_frames, 1, hidden_dim) * 0.02)

        adj = self._build_adjacency(num_joints, H36M_SKELETON_CONNECTIONS)
        self.register_buffer("adj_norm", adj, persistent=False)
        self.spatial_gnn = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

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

        self.inflection_net = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2, dilation=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=4, dilation=2),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=8, dilation=4),
            nn.GELU(),
            nn.Conv1d(hidden_dim, 1, kernel_size=1),
        )

        self.joint_embed = nn.Embedding(num_joints, hidden_dim)
        det_in = 3 * hidden_dim + 1
        self.detect_mlp = nn.Sequential(
            nn.Linear(det_in, hidden_dim),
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
    def _build_adjacency(num_joints: int, edges: list[tuple[int, int]]) -> torch.Tensor:
        a = torch.eye(num_joints, dtype=torch.float32)
        for i, j in edges:
            if 0 <= i < num_joints and 0 <= j < num_joints:
                a[i, j] = 1.0
                a[j, i] = 1.0
        deg = a.sum(dim=1, keepdim=True).clamp_min(1.0)
        return a / deg

    @staticmethod
    def _temporal_diff(x: torch.Tensor) -> torch.Tensor:
        return x - torch.cat([x[:, :1], x[:, :-1]], dim=1)

    @staticmethod
    def _root_relative(x: torch.Tensor) -> torch.Tensor:
        return x - x[:, :, 0:1, :]

    def _spatial_encode(self, feat: torch.Tensor) -> torch.Tensor:
        # GNN-style neighborhood mixing guided by normalized skeleton adjacency.
        neigh = torch.einsum("ij,btjd->btid", self.adj_norm, feat)
        feat = feat + self.spatial_gnn(neigh)
        b, t, j, d = feat.shape
        h = feat.reshape(b * t, j, d)
        h = self.spatial_encoder(h)
        return h.reshape(b, t, j, d)

    def _reconstruction_cosine_loss(
        self, x_target: torch.Tensor, x_hat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.root_canonical_supervision:
            xt = self._root_relative(x_target)
            xh = self._root_relative(x_hat)
        else:
            xt = x_target
            xh = x_hat
        xtf = xt.flatten(start_dim=2)  # [B, T, J*C]
        xhf = xh.flatten(start_dim=2)
        cos = F.cosine_similarity(xhf, xtf, dim=-1, eps=self.eps)  # [B, T]
        rec_frame = (1.0 - cos).mean()

        xtg = xt.flatten(start_dim=1)  # [B, T*J*C]
        xhg = xh.flatten(start_dim=1)
        cos_g = F.cosine_similarity(xhg, xtg, dim=-1, eps=self.eps)  # [B]
        rec_global = (1.0 - cos_g).mean()

        rec = self.rec_cosine_alpha * rec_frame + (1.0 - self.rec_cosine_alpha) * rec_global
        return rec, rec_frame, rec_global

    def _fk_to_xyz(self, angles: torch.Tensor) -> torch.Tensor:
        """Convert raw-angle representation [B,T,J,3] to XYZ with H36M FK."""
        if angles.size(2) != 17:
            return angles
        return angles_sequence_to_xyz_torch(angles)

    def _motion_kinematic_loss(self, x_target: torch.Tensor, key_decision: torch.Tensor) -> torch.Tensor:
        # Kept for train.py compatibility; not part of STGT4 core objective.
        if x_target.size(1) < 2:
            return x_target.new_zeros(())
        if self.root_canonical_supervision:
            xt = self._root_relative(x_target)
        else:
            xt = x_target
        disp = torch.norm((xt[:, 1:] - xt[:, :-1]).flatten(start_dim=2), dim=-1)
        rho = (1.0 - key_decision).clamp(0.0, 1.0)
        w = disp / (disp.mean(dim=1, keepdim=True) + self.eps)
        return (w * rho[:, 1:]).mean()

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

        h = self._spatial_encode(feat)  # [B, T, J, H]
        frame_tokens = h.mean(dim=2)
        conv_tokens = self.temporal_conv(frame_tokens.transpose(1, 2)).transpose(1, 2)
        frame_tokens = self.token_norm(self.temporal_encoder(frame_tokens + conv_tokens))

        inflection_logits = self.inflection_net(frame_tokens.transpose(1, 2)).squeeze(1)
        inflection_score = torch.sigmoid(inflection_logits)
        key_prob = inflection_score
        key_decision = key_prob  # soft decision per user choice

        ft_j = frame_tokens.unsqueeze(2).expand(b, t, self.num_joints, self.hidden_dim)
        j_idx = torch.arange(self.num_joints, device=x.device)
        je = self.joint_embed(j_idx).view(1, 1, self.num_joints, self.hidden_dim).expand(
            b, t, -1, -1
        )
        kd = key_decision.unsqueeze(-1).unsqueeze(-1).expand(b, t, self.num_joints, 1)
        det_in = torch.cat([h, ft_j, je, kd], dim=-1)
        det_h = self.detect_mlp(det_in)

        joint_duration = self.min_joint_duration + F.softplus(self.dur_raw(det_h).squeeze(-1))
        joint_confidence = torch.sigmoid(self.conf_raw(det_h).squeeze(-1))
        delta_pose = self.delta_raw(det_h)

        dur_scale = joint_duration / (joint_duration + 1.0)
        inc = (
            key_decision[:, :, None, None]
            * joint_confidence.unsqueeze(-1)
            * dur_scale.unsqueeze(-1)
            * delta_pose
        )
        # Keep first-frame strategy unchanged: anchor to observation at t=0.
        inc[:, 0] = 0.0
        x_hat = x[:, :1] + torch.cumsum(inc, dim=1)

        posture_tokens = self.posture_to_token(x_hat).mean(dim=2)
        fused_tokens = self.classifier_norm(frame_tokens + posture_tokens)
        logits = self.classifier(fused_tokens.mean(dim=1))

        recon = {
            "x_input": x,
            "x_recon": x_hat,
            "joint_duration": joint_duration,
            "joint_confidence": joint_confidence,
            "joint_increment": inc,
            "frame_tokens": frame_tokens,
            "spatial_tokens": h,
            "inflection_score": inflection_score,
            "key_prob": key_prob,
            "key_decision": key_decision,
        }
        if not return_aux and not return_reconstruction:
            return logits

        rec_angle, rec_frame_loss, rec_global_loss = self._reconstruction_cosine_loss(x, x_hat)
        x_xyz = self._fk_to_xyz(x)
        xh_xyz = self._fk_to_xyz(x_hat)
        if self.root_canonical_supervision:
            x_xyz = self._root_relative(x_xyz)
            xh_xyz = self._root_relative(xh_xyz)
        rec_spatial_mse = F.mse_loss(xh_xyz, x_xyz)
        rec_loss = rec_angle + self.rec_spatial_mse_weight * rec_spatial_mse
        mpjpe = torch.norm(xh_xyz - x_xyz, dim=-1).mean()
        keyframe_count_loss = key_decision.sum(dim=1).mean()
        motion_kinematic_loss = self._motion_kinematic_loss(x, key_decision)

        aux = {
            "rec_loss": rec_loss,
            "rec_loss_angle": rec_angle,
            "rec_loss_spatial_mse": rec_spatial_mse,
            "rec_loss_frame": rec_frame_loss,
            "rec_loss_global": rec_global_loss,
            "mpjpe": mpjpe,
            "keyframe_count_loss": keyframe_count_loss,
            "motion_kinematic_loss": motion_kinematic_loss,
            "avg_center_distance": frame_tokens.new_zeros(()),
            "min_center_distance": frame_tokens.new_zeros(()),
            "avg_key_score": key_prob.mean(),
            "avg_gate": key_decision.mean(),
            "avg_rho": (1.0 - key_decision).mean(),
            "avg_kin_mass": (joint_confidence * key_decision.unsqueeze(-1)).mean(),
            "avg_inflection_score": inflection_score.mean(),
            "inflection_sparsity": (key_decision > 0.5).float().mean(),
            "first_key_confidence": joint_confidence[:, 0, 0].mean(),
            "first_key_duration": joint_duration[:, 0, 0].mean(),
            "avg_key_gate": key_decision.mean(),
            "soft_key_count": key_decision.sum(dim=1).mean(),
            "inflection_score": inflection_score,
        }

        if return_aux and return_reconstruction:
            return logits, aux, recon
        if return_aux:
            return logits, aux
        return logits, recon
