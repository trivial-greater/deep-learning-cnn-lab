"""Experiment 3: Shallow vs Deep Plain CNN vs ResNet — Gradient Flow & Degradation.

Empirically reproduces the two exact conclusions from the study notes:
  1. Shallow networks (5 conv layers) work completely fine WITHOUT residual connections.
  2. Deep networks (17 conv layers) suffer severe gradient vanishing & degradation
     in Plain CNNs, whereas ResNet preserves a healthy Layer-1 gradient highway
     and converges cleanly to 100% accuracy.

Generates assets/02_resnet_vs_plain.png.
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

from numpy_cnn_lab.layers import SoftmaxCrossEntropy
from numpy_cnn_lab.models import DeepCNN
from numpy_cnn_lab.optim import Adam
from numpy_cnn_lab.synthetic_data import make_shape_dataset


def measure_layer1_grad_norm(num_blocks: int, use_residual: bool, x: np.ndarray, y: np.ndarray) -> float:
    model = DeepCNN(
        in_channels=1,
        base_channels=8,
        num_blocks=num_blocks,
        num_classes=4,
        use_residual=use_residual,
        block_init_scale=0.12,
        seed=7,
    )
    loss_fn = SoftmaxCrossEntropy()
    logits = model.forward(x)
    loss_fn.forward(logits, y)
    model.backward(loss_fn.backward())
    stem_layer = model.named_layers[0][1]
    grad_w = stem_layer.params_and_grads()[0][1]
    return float(np.linalg.norm(grad_w))


def train_model(
    use_residual: bool,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    num_blocks: int,
    epochs: int = 35,
    batch_size: int = 32,
) -> tuple[list[float], list[float]]:
    model = DeepCNN(
        in_channels=1,
        base_channels=8,
        num_blocks=num_blocks,
        num_classes=4,
        use_residual=use_residual,
        block_init_scale=0.12,
        seed=42,
    )
    loss_fn = SoftmaxCrossEntropy()
    opt = Adam(model.params_and_grads(), lr=1.5e-3)
    rng = np.random.default_rng(123)

    losses: list[float] = []
    test_accs: list[float] = []
    n = x_train.shape[0]

    for _ in range(epochs):
        perm = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            logits = model.forward(x_train[idx])
            loss = loss_fn.forward(logits, y_train[idx])
            model.backward(loss_fn.backward())
            opt.step()
            epoch_loss += loss
            batches += 1

        losses.append(epoch_loss / batches)
        preds = np.argmax(model.forward(x_test), axis=1)
        test_accs.append(float(np.mean(preds == y_test)))

    return losses, test_accs


def run() -> None:
    x_all, y_all = make_shape_dataset(num_samples=240, image_size=12, noise_std=0.14, seed=42)
    x_train, y_train = x_all[:180], y_all[:180]
    x_test, y_test = x_all[180:], y_all[180:]

    # Part 1: Layer-1 gradient norm vs depth
    block_counts = [1, 2, 4, 6, 8, 10, 12]
    depths = [1 + 2 * b for b in block_counts]
    plain_grads = [measure_layer1_grad_norm(b, False, x_train[:16], y_train[:16]) for b in block_counts]
    res_grads = [measure_layer1_grad_norm(b, True, x_train[:16], y_train[:16]) for b in block_counts]

    print("=== Part 1: Layer-1 Gradient L2 Norm vs Network Depth ===")
    for d, pg, rg in zip(depths, plain_grads, res_grads):
        print(f"Conv Layers={d:>2} | Plain CNN grad={pg:.3e} | ResNet grad={rg:.3e}")

    # Part 2: Shallow (5-layer) vs Deep (17-layer) training
    print("\n=== Part 2: Shallow (5-Layer) vs Deep (17-Layer) Training ===")
    p5_loss, p5_acc = train_model(False, x_train, y_train, x_test, y_test, num_blocks=2, epochs=35)
    r5_loss, r5_acc = train_model(True, x_train, y_train, x_test, y_test, num_blocks=2, epochs=35)
    p17_loss, p17_acc = train_model(False, x_train, y_train, x_test, y_test, num_blocks=8, epochs=35)
    r17_loss, r17_acc = train_model(True, x_train, y_train, x_test, y_test, num_blocks=8, epochs=35)

    for name, l, a in [
        (" 5-Layer Plain CNN", p5_loss, p5_acc),
        (" 5-Layer ResNet   ", r5_loss, r5_acc),
        ("17-Layer Plain CNN", p17_loss, p17_acc),
        ("17-Layer ResNet   ", r17_loss, r17_acc),
    ]:
        print(f"{name} -> Final Loss={l[-1]:.4f}, Test Acc={a[-1]*100:.1f}%")

    # Plot 3-panel summary figure
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), dpi=150)

    axes[0].semilogy(depths, np.maximum(plain_grads, 1e-16), "o-", color="#ef4444", linewidth=2, label="Plain CNN (no skip)")
    axes[0].semilogy(depths, np.maximum(res_grads, 1e-16), "s-", color="#2563eb", linewidth=2, label="ResNet (+ x shortcut)")
    axes[0].set_title("1. Layer-1 Gradient Norm vs Depth")
    axes[0].set_xlabel("Number of Conv Layers")
    axes[0].set_ylabel("||dL / dW_1||_2 (log scale)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    ep = np.arange(1, len(p5_loss) + 1)
    axes[1].plot(ep, p5_loss, ":", color="#f97316", linewidth=1.8, label="5-Layer Plain (works fine)")
    axes[1].plot(ep, r5_loss, ":", color="#10b981", linewidth=1.8, label="5-Layer ResNet")
    axes[1].plot(ep, p17_loss, "--", color="#ef4444", linewidth=2.2, label="17-Layer Plain (degrades!)")
    axes[1].plot(ep, r17_loss, "-", color="#2563eb", linewidth=2.2, label="17-Layer ResNet (converges!)")
    axes[1].set_title("2. Training Loss (Shallow vs Deep)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7.8)

    axes[2].plot(ep, [a * 100 for a in p5_acc], ":", color="#f97316", linewidth=1.8, label="5-Layer Plain")
    axes[2].plot(ep, [a * 100 for a in r5_acc], ":", color="#10b981", linewidth=1.8, label="5-Layer ResNet")
    axes[2].plot(ep, [a * 100 for a in p17_acc], "--", color="#ef4444", linewidth=2.2, label="17-Layer Plain")
    axes[2].plot(ep, [a * 100 for a in r17_acc], "-", color="#2563eb", linewidth=2.2, label="17-Layer ResNet")
    axes[2].set_title("3. Test Accuracy (Shallow vs Deep)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Accuracy (%)")
    axes[2].set_ylim(0, 108)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=7.8, loc="lower right")

    fig.suptitle("ResNet vs Plain CNN: Shallow Works Fine, Deep Needs Residual Shortcuts", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    out_path = ROOT / "assets" / "02_resnet_vs_plain.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    run()
