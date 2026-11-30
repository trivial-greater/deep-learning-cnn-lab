"""Experiment 4: Inception Naive vs 1x1 Bottleneck — Exact MACs & Parameter Savings.

Reproduces the classic GoogLeNet 3a (28x28x192 -> 28x28x256) calculation and
generates assets/03_inception_bottleneck.png.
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

from numpy_cnn_lab.blocks import InceptionModule


def run() -> None:
    input_chw = (192, 28, 28)

    naive = InceptionModule(
        in_channels=192, c1x1=64, c3x3_reduce=96, c3x3=128,
        c5x5_reduce=16, c5x5=32, pool_proj=32, use_bottleneck=False,
        rng=np.random.default_rng(1),
    )
    bottleneck = InceptionModule(
        in_channels=192, c1x1=64, c3x3_reduce=96, c3x3=128,
        c5x5_reduce=16, c5x5=32, pool_proj=32, use_bottleneck=True,
        rng=np.random.default_rng(1),
    )

    m_naive = naive.macs_breakdown(input_chw)
    m_bottle = bottleneck.macs_breakdown(input_chw)

    print("=== GoogLeNet Inception (28x28x192): Naive vs 1x1 Bottleneck ===")
    print(f"{'Metric':<18} | {'Naive (No 1x1)':>16} | {'With 1x1 Bottleneck':>20} | {'Reduction':>10}")
    print("-" * 74)
    for key, label in [
        ("branch_1x1", "Branch 1x1 MACs"),
        ("branch_3x3", "Branch 3x3 MACs"),
        ("branch_5x5", "Branch 5x5 MACs"),
        ("branch_pool", "Branch Pool MACs"),
        ("total", "TOTAL MACs"),
    ]:
        a, b = m_naive[key], m_bottle[key]
        red = (1.0 - b / a) * 100.0 if a > 0 else 0.0
        print(f"{label:<18} | {a:>16,} | {b:>20,} | {red:>9.1f}%")

    p_naive = naive.param_count()
    p_bottle = bottleneck.param_count()
    print("-" * 74)
    print(
        f"{'TOTAL PARAMS':<18} | {p_naive:>16,} | {p_bottle:>20,} | "
        f"{(1.0 - p_bottle / p_naive) * 100.0:>9.1f}%"
    )
    print(f"Naive output channels     : {sum(naive.branch_channels)} (MaxPool alone adds 192!)")
    print(f"Bottleneck output channels: {sum(bottleneck.branch_channels)} (64+128+32+32)")

    # Plot side-by-side comparison
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), dpi=150)

    labels = ["1x1 Branch", "3x3 Branch", "5x5 Branch", "Pool Branch", "TOTAL"]
    keys = ["branch_1x1", "branch_3x3", "branch_5x5", "branch_pool", "total"]
    naive_m = [m_naive[k] / 1e6 for k in keys]
    bottle_m = [m_bottle[k] / 1e6 for k in keys]

    idx = np.arange(len(labels))
    w = 0.36
    axes[0].bar(idx - w / 2, naive_m, w, label="Naive (No 1x1 Bottleneck)", color="#ef4444", alpha=0.88)
    axes[0].bar(idx + w / 2, bottle_m, w, label="With 1x1 Bottleneck", color="#10b981", alpha=0.92)
    axes[0].set_xticks(idx)
    axes[0].set_xticklabels(labels, fontsize=8.5, rotation=15)
    axes[0].set_ylabel("Million MACs (Lower is Better)")
    axes[0].set_title("1. Compute Cost (Million Multiply-Adds)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5)

    for i, (nv, bv) in enumerate(zip(naive_m, bottle_m)):
        if nv > 5:
            axes[0].text(i - w / 2, nv + 4, f"{nv:.1f}M", ha="center", va="bottom", fontsize=7.5)
        if bv > 5:
            axes[0].text(i + w / 2, bv + 4, f"{bv:.1f}M", ha="center", va="bottom", fontsize=7.5)

    # Panel 2: Output channel budget comparison
    ch_names = ["1x1", "3x3", "5x5", "MaxPool"]
    naive_ch = list(naive.branch_channels)
    bottle_ch = list(bottleneck.branch_channels)
    c_idx = np.arange(len(ch_names))
    axes[1].bar(c_idx - w / 2, naive_ch, w, label=f"Naive Total = {sum(naive_ch)} ch", color="#f97316", alpha=0.88)
    axes[1].bar(c_idx + w / 2, bottle_ch, w, label=f"Bottleneck Total = {sum(bottle_ch)} ch", color="#3b82f6", alpha=0.92)
    axes[1].set_xticks(c_idx)
    axes[1].set_xticklabels(ch_names, fontsize=9)
    axes[1].set_ylabel("Output Channels per Branch")
    axes[1].set_title("2. Output Channel Allocation (Why Pool Needs 1x1)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.5)

    for i, (nc, bc) in enumerate(zip(naive_ch, bottle_ch)):
        axes[1].text(i - w / 2, nc + 3, str(nc), ha="center", va="bottom", fontsize=8)
        axes[1].text(i + w / 2, bc + 3, str(bc), ha="center", va="bottom", fontsize=8)

    fig.suptitle("Why 1x1 Convolution Makes Inception Practical (28x28x192 Input)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    out_path = ROOT / "assets" / "03_inception_bottleneck.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    run()
