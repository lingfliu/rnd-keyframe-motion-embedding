"""KFNetV6 — semantic keyframe detector.

Cartesian path: bone-direction encoder, K time slots, linear interpolation of
unit bone directions plus root (FK to xyz). No endpoint ground truth, no
per-frame copy. Sparsity is the hard budget K; placement is motion energy.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from kf_v6.geometry import (
    H36M17_BONES,
    H36M17_CHAINS,
    H36M_SKELETON_CONNECTIONS,
    bone_vectors,
    canonicalize_root_translation,
    default_angle_joint_mask,
    default_joint_weights,
    temporal_diff,
)
from kf_v6.interp import interpolate_from_gates, interpolate_from_slots
from kf_v6.losses import compute_losses
from kf_v6.priors import extract_event_peaks, motion_density_prior, semantic_event_salience


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return self.scale * (x / rms)


class TimeSlotPool(nn.Module):
    """K queries over time. Weak learnable even-grid bias, not a fixed prior."""

    def __init__(self, dim: int, num_slots: int, num_frames: int, init_spread: float = 0.2):
        super().__init__()
        self.num_slots = int(num_slots)
        self.query = nn.Parameter(torch.randn(self.num_slots, dim) * 0.02)
        self.scale = dim ** -0.5
        k = self.num_slots
        t = int(num_frames)
        centers = torch.linspace(0.0, float(max(t - 1, 0)), k + 2)[1:-1]
        grid = torch.arange(t, dtype=torch.float32)
        width = max(float(t) / max(2 * k, 1), 1.0)
        dist = (grid.unsqueeze(0) - centers.unsqueeze(1)) / width
        self.logit_bias = nn.Parameter(float(init_spread) * (-0.5 * dist.pow(2)))

    def forward(self, z: torch.Tensor, *, tau: float) -> tuple[torch.Tensor, torch.Tensor]:
        logits = torch.einsum("kd,btd->bkt", self.query, z) * self.scale
        bias = self.logit_bias
        if z.size(1) != bias.size(1):
            bias = F.interpolate(
                bias.unsqueeze(0), size=z.size(1), mode="linear", align_corners=True
            ).squeeze(0)
        logits = logits + bias.unsqueeze(0)
        attn = F.softmax(logits / max(float(tau), 1.0e-3), dim=-1)
        t_idx = torch.arange(z.size(1), device=z.device, dtype=z.dtype)
        times = torch.einsum("bkt,t->bk", attn, t_idx)
        return attn, times


class KFNetV6(nn.Module):
    def __init__(
        self,
        num_joints: int,
        num_frames: int,
        in_channels: int = 3,
        hidden_dim: int = 128,
        num_transformer_layers: int = 1,
        num_heads: int = 4,
        spatial_transformer_layers: int = 1,
        dropout: float = 0.1,
        dt: float = 1.0,
        dyn_acc_weight: float = 0.25,
        min_duration: float = 2.0,
        seed_duration: float = 2.0,
        seed_weight: float = 1.0,
        kernel_temp_init: float = 1.0,
        rate_min: float = 0.03,
        rate_max: float = 0.22,
        intensity_ref: float = 8.0,
        acc_prior_weight: float = 0.5,
        translation_scale: float = 100.0,
        rec_ref: float = 50.0,
        endpoint_floor: float = 0.05,
        interp_min_gap: int = 12,
        copy_tau: float = 0.08,
        slot_tau: float = 0.55,
        slot_min_gap: float = 12.0,
        slot_edge_margin: float = 12.0,
        nearest_tau: float = 1.0,
        num_slots: int = 4,
        detach_slot_recon: bool = True,
        match_delta: float = 8.0,
        lambda_fp: float = 1.0,
        lambda_fn: float = 1.0,
        max_event_peaks: int = 12,
        event_edge: int = 4,
        event_peak_gap: int = 8,
        sinkhorn_iters: int = 12,
        match_temp: float = 0.25,
        use_thresh: float = 0.5,
        root_is_translation: bool = True,
        circular_angles: bool = True,
        eps: float = 1e-6,
        skeleton_connections: list[tuple[int, int]] | None = None,
        bones: tuple[tuple[int, int], ...] | None = None,
        chains: tuple[tuple[int, ...], ...] | None = None,
    ):
        super().__init__()
        del seed_duration, seed_weight, kernel_temp_init, min_duration
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.num_joints = int(num_joints)
        self.num_frames = int(num_frames)
        self.in_channels = int(in_channels)
        self.hidden_dim = int(hidden_dim)
        self.dt = float(dt)
        self.dyn_acc_weight = float(dyn_acc_weight)
        self.rate_min = float(rate_min)
        self.rate_max = float(rate_max)
        self.intensity_ref = float(intensity_ref)
        self.acc_prior_weight = float(acc_prior_weight)
        self.translation_scale = float(translation_scale)
        self.rec_ref = float(rec_ref)
        self.endpoint_floor = float(endpoint_floor)
        self.interp_min_gap = int(interp_min_gap)
        self.copy_tau = float(copy_tau)
        self.slot_tau = float(slot_tau)
        self.slot_min_gap = float(slot_min_gap)
        self.slot_edge_margin = float(slot_edge_margin)
        self.nearest_tau = float(nearest_tau)
        self.num_slots = int(num_slots)
        self.detach_slot_recon = bool(detach_slot_recon)
        self.match_delta = float(match_delta)
        self.lambda_fp = float(lambda_fp)
        self.lambda_fn = float(lambda_fn)
        self.max_event_peaks = int(max_event_peaks)
        self.event_edge = int(event_edge)
        self.event_peak_gap = int(event_peak_gap)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.match_temp = float(match_temp)
        self.use_thresh = float(use_thresh)
        self.root_is_translation = bool(root_is_translation)
        self.circular_angles = bool(circular_angles)
        self.cartesian = not bool(circular_angles)
        self.eps = float(eps)

        bone_list = bones if bones is not None else H36M17_BONES
        chain_list = chains if chains is not None else H36M17_CHAINS
        self.num_bones = len(bone_list)
        self.num_chains = len(chain_list)
        self.register_buffer(
            "bone_parents",
            torch.tensor([p for p, _ in bone_list], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "bone_children",
            torch.tensor([c for _, c in bone_list], dtype=torch.long),
            persistent=False,
        )
        chain_mask = torch.zeros(self.num_chains, num_joints, dtype=torch.bool)
        for i, joints in enumerate(chain_list):
            for j in joints:
                if 0 <= int(j) < num_joints:
                    chain_mask[i, int(j)] = True
        self.register_buffer("chain_mask", chain_mask, persistent=False)

        self.rms_u = RMSNorm(in_channels)
        self.rms_du = RMSNorm(in_channels)
        self.rms_ddu = RMSNorm(in_channels)
        self.rms_len = RMSNorm(1)
        self.rms_root_v = RMSNorm(in_channels)
        self.rms_root_a = RMSNorm(in_channels)
        self.bone_proj = nn.Linear(in_channels * 3 + 1, hidden_dim)
        self.root_proj = nn.Linear(in_channels * 2, hidden_dim)

        stream = hidden_dim // 3
        x_dim, v_dim, a_dim = stream, stream, hidden_dim - 2 * stream
        self.rms_x = RMSNorm(in_channels)
        self.rms_v = RMSNorm(in_channels)
        self.rms_a = RMSNorm(in_channels)
        self.pos_proj = nn.Linear(in_channels, x_dim)
        self.vel_proj = nn.Linear(in_channels, v_dim)
        self.acc_proj = nn.Linear(in_channels, a_dim)

        self.joint_pos = nn.Parameter(torch.randn(1, 1, num_joints, hidden_dim) * 0.02)
        self.time_pos = nn.Parameter(torch.randn(1, num_frames, 1, hidden_dim) * 0.02)

        edges = (
            skeleton_connections
            if skeleton_connections is not None
            else H36M_SKELETON_CONNECTIONS
        )
        self.register_buffer("adj_norm", self._build_adjacency(num_joints, edges), persistent=False)
        self.register_buffer(
            "joint_weights",
            default_joint_weights(num_joints, dtype=torch.float32),
            persistent=False,
        )
        angle_mask = default_angle_joint_mask(
            num_joints, root_is_translation=root_is_translation
        )
        if not circular_angles:
            angle_mask = torch.zeros_like(angle_mask)
        self.register_buffer("angle_mask", angle_mask, persistent=False)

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
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.spatial_encoder = nn.TransformerEncoder(
            sp_layer, num_layers=max(1, int(spatial_transformer_layers))
        )
        self.temporal_conv = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size=5, padding=2, bias=True
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.temporal_encoder = nn.TransformerEncoder(
            enc_layer, num_layers=max(1, int(num_transformer_layers))
        )
        self.token_norm = nn.LayerNorm(hidden_dim)

        self.chain_head = nn.Linear(hidden_dim, 1)
        detect_in = hidden_dim + self.num_chains + 3
        self.detect_in = nn.Conv1d(detect_in, hidden_dim, kernel_size=1)
        self.detect_tcn = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2, dilation=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=4, dilation=2),
            nn.GELU(),
        )
        self.detect_out = nn.Conv1d(hidden_dim, 1, kernel_size=1)
        nn.init.zeros_(self.detect_out.weight)
        nn.init.constant_(self.detect_out.bias, -3.5)

        self.slots = (
            TimeSlotPool(hidden_dim, self.num_slots, self.num_frames)
            if self.num_slots > 0
            else None
        )
        self.use_head = nn.Linear(hidden_dim, 1) if self.slots is not None else None
        if self.use_head is not None:
            nn.init.zeros_(self.use_head.weight)
            nn.init.constant_(self.use_head.bias, -1.2)

    @staticmethod
    def _build_adjacency(num_joints: int, edges: list[tuple[int, int]]) -> torch.Tensor:
        a = torch.eye(num_joints, dtype=torch.float32)
        for i, j in edges:
            if 0 <= i < num_joints and 0 <= j < num_joints:
                a[i, j] = 1.0
                a[j, i] = 1.0
        deg = a.sum(dim=1, keepdim=True).clamp_min(1.0)
        return a / deg

    def _spatial_encode(self, feat: torch.Tensor) -> torch.Tensor:
        neigh = torch.einsum("ij,btjd->btid", self.adj_norm, feat)
        feat = feat + self.spatial_gnn(neigh)
        b, t, j, d = feat.shape
        h = feat.reshape(b * t, j, d)
        h = self.spatial_encoder(h)
        return h.reshape(b, t, j, d)

    def _prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        x = canonicalize_root_translation(
            x,
            root_is_translation=self.root_is_translation,
            cartesian=self.cartesian,
        )
        t = x.size(1)
        if t > self.num_frames:
            x = x[:, : self.num_frames]
        return x

    def _encode_bones(self, x: torch.Tensor, v: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        _, direction, length = bone_vectors(
            x, self.bone_parents, self.bone_children, eps=self.eps
        )
        du = temporal_diff(direction, None)
        ddu = temporal_diff(du, None)
        log_len = torch.log(length.clamp_min(self.eps))
        bone_h = self.bone_proj(
            torch.cat(
                [
                    self.rms_u(direction),
                    self.rms_du(du),
                    self.rms_ddu(ddu),
                    self.rms_len(log_len),
                ],
                dim=-1,
            )
        )
        b, t, _, d = bone_h.shape
        h = bone_h.new_zeros(b, t, self.num_joints, d)
        h[:, :, self.bone_children, :] = bone_h
        root = torch.cat([self.rms_root_v(v[:, :, 0]), self.rms_root_a(a[:, :, 0])], dim=-1)
        h[:, :, 0, :] = self.root_proj(root)
        return h

    def _encode_angles(self, x: torch.Tensor, v: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        x_tok = self.pos_proj(self.rms_x(x))
        v_tok = self.vel_proj(self.rms_v(v))
        a_tok = self.acc_proj(self.rms_a(a))
        return torch.cat([x_tok, v_tok, a_tok], dim=-1)

    def _chain_logits(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B, T, J, D] → [B, T, n_chains]
        mask = self.chain_mask.to(dtype=h.dtype)
        denom = mask.sum(dim=-1).clamp_min(1.0)
        pooled = torch.einsum("btjd,cj->btcd", h, mask) / denom.view(1, 1, -1, 1)
        return self.chain_head(pooled).squeeze(-1)

    def _endpoint_residual(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        if t <= 1:
            return x.new_zeros(x.size(0), t)
        alpha = torch.linspace(0.0, 1.0, t, device=x.device, dtype=x.dtype).view(1, t, 1, 1)
        lerp = (1.0 - alpha) * x[:, :1] + alpha * x[:, -1:]
        res = (x - lerp).pow(2).sum(dim=-1).mean(dim=-1)
        return res / res.amax(dim=1, keepdim=True).clamp_min(self.eps)

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
        return_reconstruction: bool = False,
    ):
        if x.ndim != 4:
            raise ValueError(f"Expected [B, T, J, C], got {x.shape}")
        if x.size(2) != self.num_joints:
            raise ValueError(f"Expected {self.num_joints} joints, got {x.size(2)} joints.")
        if x.size(3) != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {x.size(3)} channels.")

        x = self._prepare_input(x)
        b, t, j, _ = x.shape
        angle_mask = self.angle_mask if self.circular_angles else None

        v = temporal_diff(x, angle_mask)
        a = temporal_diff(v, angle_mask)
        prior = motion_density_prior(
            v.detach(),
            a.detach(),
            self.joint_weights,
            acc_weight=self.acc_prior_weight,
            rate_min=self.rate_min,
            rate_max=self.rate_max,
            intensity_ref=self.intensity_ref,
            eps=self.eps,
        )
        if self.cartesian:
            prior.update(semantic_event_salience(v.detach(), a.detach(), eps=self.eps))
            ev = extract_event_peaks(
                prior["event_salience"],
                max_peaks=self.max_event_peaks,
                edge_invalid=self.event_edge,
                min_gap=self.event_peak_gap,
                eps=self.eps,
            )
            prior["event_salience"] = ev["event_salience"]
            prior["peak_times"] = ev["peak_times"]
            prior["peak_valid"] = ev["peak_valid"]
            prior["n_event_peaks"] = ev["n_event_peaks"]

        bones_ok = (
            self.cartesian
            and int(self.bone_children.numel()) > 0
            and int(self.bone_children.max()) < j
        )
        if bones_ok:
            feat = self._encode_bones(x, v, a)
        else:
            feat = self._encode_angles(x, v, a)
        feat = feat + self.joint_pos[:, :, :j] + self.time_pos[:, :t]

        h = self._spatial_encode(feat)
        frame_tokens = h.mean(dim=2)
        conv_tokens = self.temporal_conv(frame_tokens.transpose(1, 2)).transpose(1, 2)
        frame_tokens = self.token_norm(self.temporal_encoder(frame_tokens + conv_tokens))

        chain_logits = self._chain_logits(h)
        local_e = a.pow(2).sum(dim=-1).mean(dim=-1)
        local_e = local_e / local_e.amax(dim=1, keepdim=True).clamp_min(self.eps)
        endpoint_e = self._endpoint_residual(x)
        detect_cat = torch.cat(
            [
                frame_tokens,
                chain_logits,
                prior["pi"].unsqueeze(-1),
                local_e.unsqueeze(-1),
                endpoint_e.unsqueeze(-1),
            ],
            dim=-1,
        )
        det_h = self.detect_tcn(self.detect_in(detect_cat.transpose(1, 2)))
        logits = self.detect_out(det_h).squeeze(1)
        kappa = torch.sigmoid(logits)

        slot_attn = None
        slot_times = None
        slot_usage = None
        if self.slots is not None:
            slot_attn, slot_times = self.slots(frame_tokens, tau=self.slot_tau)
            slot_feat = torch.einsum("bkt,btd->bkd", slot_attn, frame_tokens)
            slot_usage = torch.sigmoid(self.use_head(slot_feat).squeeze(-1))
            attn_interp = slot_attn.detach() if self.detach_slot_recon else slot_attn
            mixed = interpolate_from_slots(
                x,
                attn_interp,
                bone_parents=self.bone_parents,
                bone_children=self.bone_children,
                num_joints=self.num_joints,
                cartesian=self.cartesian,
                nearest_tau=self.nearest_tau,
                eps=self.eps,
            )
        else:
            mixed = interpolate_from_gates(
                x,
                v,
                kappa,
                endpoint_floor=self.endpoint_floor,
                min_gap=self.interp_min_gap,
                copy_tau=self.copy_tau,
                eps=self.eps,
            )
        x_hat = mixed["x_hat"]
        spacing = mixed["spacing"]
        coverage = 1.0 / spacing

        recon = {
            "x_input": x,
            "x_recon": x_hat,
            "v": v,
            "a": a,
            "coverage": coverage,
            "inflection_score": kappa,
            "inflection_logits": logits,
            "placement": kappa / kappa.sum(dim=1, keepdim=True).clamp_min(self.eps),
            "score_budget": kappa,
            "duration": spacing,
            "confidence": kappa,
            "prior_pi": prior["pi"],
            "target_rate": prior["target_rate"],
            "periodicity": prior["periodicity"],
            "intensity": prior["intensity"],
            "energy": prior["energy"],
            "event_salience": prior.get("event_salience", prior["energy"]),
            "peak_times": prior.get("peak_times"),
            "peak_valid": prior.get("peak_valid"),
            "local_residual": local_e,
            "endpoint_residual": endpoint_e,
            "chain_logits": chain_logits,
            "t_left": mixed["t_left"],
            "t_right": mixed["t_right"],
            "copy_gate": mixed["copy_gate"],
        }
        if slot_attn is not None:
            recon["slot_attn"] = slot_attn
            recon["slot_times"] = slot_times
            recon["slot_usage"] = slot_usage

        if not return_aux and not return_reconstruction:
            return x_hat

        aux = compute_losses(
            x=x,
            x_hat=x_hat,
            score=kappa,
            spacing=spacing,
            prior=prior,
            joint_weights=self.joint_weights,
            angle_mask=self.angle_mask,
            dyn_acc_weight=self.dyn_acc_weight,
            cartesian=self.cartesian,
            rec_ref=self.rec_ref,
            translation_scale=self.translation_scale,
            slot_attn=slot_attn,
            slot_times=slot_times,
            slot_usage=slot_usage,
            slot_min_gap=self.slot_min_gap,
            slot_edge_margin=self.slot_edge_margin,
            match_delta=self.match_delta,
            lambda_fp=self.lambda_fp,
            lambda_fn=self.lambda_fn,
            max_event_peaks=self.max_event_peaks,
            event_edge=self.event_edge,
            event_peak_gap=self.event_peak_gap,
            sinkhorn_iters=self.sinkhorn_iters,
            match_temp=self.match_temp,
            eps=self.eps,
        )
        p = recon["placement"]
        copy = recon["copy_gate"]
        if slot_attn is not None and slot_usage is not None:
            used = slot_usage >= self.use_thresh
            n_hard = used.float().sum(dim=1).mean()
            soft_keys = slot_usage.sum(dim=1).mean()
            peak_frac = used.float().mean()
            edge_w = min(3, t)
            used_attn = slot_attn * used.unsqueeze(-1).to(dtype=slot_attn.dtype)
            first_s = used_attn[:, :, :edge_w].sum(dim=-1).mean()
            last_s = used_attn[:, :, t - edge_w :].sum(dim=-1).mean()
        else:
            n_hard = (copy > 0.5).float().sum(dim=1).mean()
            soft_keys = kappa.sum(dim=1).mean()
            peak_frac = (copy > 0.5).float().mean()
            first_s = copy[:, 0].mean()
            last_s = copy[:, -1].mean()
        aux.update(
            {
                "avg_gate": kappa.mean(),
                "avg_key_score": kappa.mean(),
                "avg_inflection_score": kappa.mean(),
                "inflection_sparsity": peak_frac,
                "avg_duration": spacing.mean(),
                "avg_confidence": kappa.mean(),
                "avg_coverage": coverage.mean(),
                "avg_copy_gate": copy.mean(),
                "soft_key_count": soft_keys,
                "n_hard_keys": n_hard,
                "placement_entropy": (
                    -(p.clamp_min(self.eps) * p.clamp_min(self.eps).log()).sum(dim=1).mean()
                ),
                "first_frame_score": first_s,
                "last_frame_score": last_s,
                "inflection_score": kappa,
                "avg_center_distance": x.new_zeros(()),
                "min_center_distance": x.new_zeros(()),
                "first_key_confidence": copy[:, 0].mean(),
                "first_key_duration": spacing[:, 0].mean(),
                "bias_l2": (
                    self.slots.logit_bias.pow(2).mean()
                    if self.slots is not None
                    else x.new_zeros(())
                ),
            }
        )
        if return_aux and return_reconstruction:
            return x_hat, aux, recon
        if return_aux:
            return x_hat, aux
        return x_hat, recon
