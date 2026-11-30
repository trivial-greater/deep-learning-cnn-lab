"""Experiment 1: Edge Detection (Sobel), Cross-Correlation vs Math Conv, and MaxPool.

Generates assets/01_edge_and_pool.png.
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from numpy_cnn_lab.layers import Conv2D, MaxPool2D, ReLU
from numpy_cnn_lab.synthetic_data import make_digit7_image


def run() -> None:
    img = make_digit7_image(size=16)

    # 1. Basic vertical edge filter
    vert_basic = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float64)
    # 2. Sobel vertical edge filter (higher weight on central row)
    vert_sobel = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=np.float64)
    # 3. Sobel horizontal edge filter
    horiz_sobel = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float64)

    def apply_fixed_kernel(x: np.ndarray, k2d: np.ndarray, math_conv: bool = False) -> np.ndarray:
        layer = Conv2D(1, 1, kernel_size=3, stride=1, padding=1, math_convolution=math_conv)
        layer.W[0, 0] = k2d
        layer.b[0] = 0.0
        return layer.forward(x)

    out_basic = apply_fixed_kernel(img, vert_basic, math_conv=False)
    out_sobel_cc = apply_fixed_kernel(img, vert_sobel, math_conv=False)
    out_sobel_mc = apply_fixed_kernel(img, vert_sobel, math_conv=True)
    out_horiz = apply_fixed_kernel(img, horiz_sobel, math_conv=False)

    # Verify cross-correlation vs 180-deg flipped math convolution on anti-symmetric Sobel kernel:
    # Since Sobel flipped 180 deg == -Sobel, out_sobel_mc should equal -out_sobel_cc!
    diff = np.max(np.abs(out_sobel_mc + out_sobel_cc))
    print(f"[Check] Max |MathConv(Sobel) - (-CrossCorr(Sobel))| = {diff:.2e}")

    relu_sobel = ReLU().forward(out_sobel_cc)
    pooled = MaxPool2D(kernel_size=2, stride=2).forward(relu_sobel)
    print(f"[Shape] Input={img.shape} -> Sobel={out_sobel_cc.shape} -> MaxPool2x2={pooled.shape}")

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.4), dpi=150)
    panels = [
        (img[0, 0], "1. Input Digit '7' (16x16)", "viridis"),
        (out_basic[0, 0], "2. Basic Vertical Filter\n[1,0,-1 / 1,0,-1 / 1,0,-1]", "coolwarm"),
        (out_sobel_cc[0, 0], "3. Sobel Vertical (Cross-Corr)\n[1,0,-1 / 2,0,-2 / 1,0,-1]", "coolwarm"),
        (out_sobel_mc[0, 0], "4. Sobel Vertical (True Math Conv)\n180-deg flip -> sign inverted", "coolwarm"),
        (out_horiz[0, 0], "5. Sobel Horizontal Filter\nHighlights top bar", "coolwarm"),
        (pooled[0, 0], "6. ReLU + 2x2 MaxPool (8x8)\n0 params, 75% fewer activations", "viridis"),
    ]

    for ax, (data, title, cmap) in zip(axes.flat, panels):
        im = ax.imshow(data, cmap=cmap)
        ax.set_title(title, fontsize=9.5, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("CNN Basics: Edge Filters, Cross-Correlation vs Math Convolution, and MaxPool", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    out_path = ROOT / "assets" / "01_edge_and_pool.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    run()
