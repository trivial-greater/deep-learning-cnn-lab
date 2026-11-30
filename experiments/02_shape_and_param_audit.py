"""Experiment 2: Layer-by-layer shape, activation size, and exact parameter audit."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from numpy_cnn_lab.blocks import InceptionModule, ResidualBlock
from numpy_cnn_lab.models import LeNet5Like, MiniGoogLeNet, MiniVGG


def print_audit(title: str, records: list[dict[str, object]]) -> None:
    print(f"\n=== {title} ===")
    print(f"{'Layer':<28} | {'Output Shape (C,H,W)':<20} | {'Act Size':>10} | {'Params':>10}")
    print("-" * 78)
    total_params = 0
    for rec in records:
        p = int(rec["params"])
        total_params += p
        print(
            f"{str(rec['name']):<28} | {str(rec['shape']):<20} | "
            f"{int(rec['activation_size']):>10,} | {p:>10,}"
        )
    print("-" * 78)
    print(f"{'TOTAL PARAMETERS':<63} | {total_params:>10,}")


def run() -> None:
    # 1. Exact LeNet-5 32x32x3 lecture example (corrected parameter counts!)
    lenet = LeNet5Like(num_classes=10, seed=42)
    x_lenet = np.zeros((1, 3, 32, 32), dtype=np.float64)
    print_audit("LeNet-5-Like (32x32x3 Input -> Corrected Parameter Audit)", lenet.inspect(x_lenet))

    # 2. Mini-VGG (3x3 same padding preserves HxW; MaxPool halves HxW)
    vgg = MiniVGG(in_channels=3, num_classes=10, seed=42)
    print_audit("Mini-VGG (3x3 Same Conv + MaxPool Halving)", vgg.inspect(x_lenet))

    # 3. ResidualBlock with dimension mismatch alignment (1x1 conv, stride=2)
    res_down = ResidualBlock(in_channels=64, out_channels=128, stride=2, rng=np.random.default_rng(42))
    x_res = np.zeros((1, 64, 28, 28), dtype=np.float64)
    y_res = res_down.forward(x_res)
    print("\n=== ResNet Shortcut Alignment (Channel + Spatial Mismatch) ===")
    print(f"Input: {x_res.shape} -> ResidualBlock(64->128, stride=2) -> Output: {y_res.shape}")
    print(f"Total params (main 2 convs + 1x1 shortcut): {res_down.param_count():,}")

    # 4. Inception Module concatenation check (28x28x192 -> 28x28x256)
    inc = InceptionModule(
        in_channels=192,
        c1x1=64,
        c3x3_reduce=96,
        c3x3=128,
        c5x5_reduce=16,
        c5x5=32,
        pool_proj=32,
        use_bottleneck=True,
        rng=np.random.default_rng(42),
    )
    x_inc = np.zeros((1, 192, 28, 28), dtype=np.float64)
    y_inc = inc.forward(x_inc)
    print("\n=== GoogLeNet Inception Module (3a: 192 -> 64+128+32+32 = 256) ===")
    print(f"Input: {x_inc.shape} -> Concat Output: {y_inc.shape} | Params: {inc.param_count():,}")

    # 5. MiniGoogLeNet with auxiliary side-branch
    goog = MiniGoogLeNet(in_channels=3, num_classes=10, seed=42)
    main_logits, aux_logits = goog.forward(x_lenet, return_aux=True)
    print("\n=== MiniGoogLeNet Auxiliary Side-Branch Check ===")
    print(f"Main logits: {main_logits.shape} | Auxiliary side-branch logits: {aux_logits.shape}")


if __name__ == "__main__":
    run()
