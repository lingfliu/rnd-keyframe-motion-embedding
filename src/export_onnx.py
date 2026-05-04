from __future__ import annotations

import argparse
from pathlib import Path

import torch

from model import STGT


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export STGT model to ONNX for Netron visualization."
    )
    p.add_argument("--output", type=str, default="runs/stgt.onnx")
    p.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint path.")
    p.add_argument("--num-joints", type=int, default=17)
    p.add_argument("--num-frames", type=int, default=96)
    p.add_argument("--num-classes", type=int, default=60)
    p.add_argument("--in-channels", type=int, default=3)
    p.add_argument("--hidden-dim", type=int, default=192)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--num-keyframes", type=int, default=8)
    p.add_argument("--dt", type=float, default=1.0)
    p.add_argument("--min-center-distance", type=float, default=4.0)
    p.add_argument("--min-assignment-mass", type=float, default=0.02)
    p.add_argument("--dyn-acc-weight", type=float, default=0.5)
    p.add_argument("--batch-size", type=int, default=1, help="Dummy batch size for export.")
    p.add_argument(
        "--opset",
        type=int,
        default=18,
        help="ONNX opset version. Use >=18 for Transformer compatibility.",
    )
    return p.parse_args()


def build_model(args: argparse.Namespace) -> STGT:
    model = STGT(
        num_joints=args.num_joints,
        num_frames=args.num_frames,
        num_classes=args.num_classes,
        in_channels=args.in_channels,
        hidden_dim=args.hidden_dim,
        num_transformer_layers=args.layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        num_keyframes=args.num_keyframes,
        dt=args.dt,
        min_center_distance=args.min_center_distance,
        min_assignment_mass=args.min_assignment_mass,
        dyn_acc_weight=args.dyn_acc_weight,
    )
    return model.eval()


def load_checkpoint_if_available(model: STGT, ckpt_path: str | None) -> None:
    if not ckpt_path:
        return
    ckpt = torch.load(Path(ckpt_path).expanduser().resolve(), map_location="cpu")
    # Training checkpoints in this repo store model state under "model".
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)


def main() -> None:
    args = parse_args()
    model = build_model(args)
    load_checkpoint_if_available(model, args.checkpoint)

    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Input shape follows training data: [B, T, J, C].
    dummy_input = torch.randn(
        args.batch_size,
        args.num_frames,
        args.num_joints,
        args.in_channels,
        dtype=torch.float32,
    )

    # Keep temporal axis dynamic for Netron inspection with variable sequence lengths.
    dynamic_axes = {
        "input": {0: "batch", 1: "time"},
        "logits": {0: "batch"},
    }

    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy_input,
            str(output_path),
            export_params=True,
            opset_version=args.opset,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
        )

    print(f"ONNX exported to: {output_path}")
    print("Open this file in Netron for architecture visualization.")


if __name__ == "__main__":
    main()
