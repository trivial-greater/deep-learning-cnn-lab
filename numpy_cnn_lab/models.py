"""Classic CNN architectures built from pure-NumPy layers and blocks."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from .blocks import InceptionModule, PlainBlock, ResidualBlock
from .layers import Conv2D, Flatten, GlobalAvgPool2D, Layer, Linear, MaxPool2D, ReLU


class SequentialModel:
    """Simple sequential model wrapper with layer-by-layer shape inspection."""

    def __init__(self, named_layers: List[Tuple[str, Layer]]) -> None:
        self.named_layers = named_layers

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = x
        for _, layer in self.named_layers:
            h = layer.forward(h)
        return h

    def backward(self, dout: np.ndarray) -> np.ndarray:
        grad = dout
        for _, layer in reversed(self.named_layers):
            grad = layer.backward(grad)
        return grad

    def params_and_grads(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        pg: List[Tuple[np.ndarray, np.ndarray]] = []
        for _, layer in self.named_layers:
            pg.extend(layer.params_and_grads())
        return pg

    def total_params(self) -> int:
        return sum(layer.param_count() for _, layer in self.named_layers)

    def inspect(self, x: np.ndarray) -> List[Dict[str, object]]:
        """Run a forward pass and record every layer's output shape, size, and params."""
        records: List[Dict[str, object]] = [
            {
                "name": "Input",
                "shape": tuple(x.shape[1:]),
                "activation_size": int(np.prod(x.shape[1:])),
                "params": 0,
            }
        ]
        h = x
        for name, layer in self.named_layers:
            h = layer.forward(h)
            records.append(
                {
                    "name": name,
                    "shape": tuple(h.shape[1:]),
                    "activation_size": int(np.prod(h.shape[1:])),
                    "params": layer.param_count(),
                }
            )
        return records


class LeNet5Like(SequentialModel):
    """LeNet-5-style CNN matching the 32x32x3 lecture example.

    Input (3,32,32) -> CONV1(8,28,28) -> POOL1(8,14,14)
                    -> CONV2(16,10,10) -> POOL2(16,5,5)
                    -> Flatten(400) -> FC3(120) -> FC4(84) -> Linear(10)
    """

    def __init__(self, num_classes: int = 10, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        super().__init__(
            [
                ("CONV1 (f=5, s=1)", Conv2D(3, 8, kernel_size=5, stride=1, padding=0, rng=rng)),
                ("ReLU1", ReLU()),
                ("POOL1 (f=2, s=2)", MaxPool2D(kernel_size=2, stride=2)),
                ("CONV2 (f=5, s=1)", Conv2D(8, 16, kernel_size=5, stride=1, padding=0, rng=rng)),
                ("ReLU2", ReLU()),
                ("POOL2 (f=2, s=2)", MaxPool2D(kernel_size=2, stride=2)),
                ("Flatten", Flatten()),
                ("FC3 (400->120)", Linear(400, 120, rng=rng)),
                ("ReLU3", ReLU()),
                ("FC4 (120->84)", Linear(120, 84, rng=rng)),
                ("ReLU4", ReLU()),
                ("Output Linear (84->10)", Linear(84, num_classes, rng=rng)),
            ]
        )


class MiniVGG(SequentialModel):
    """Mini-VGG demonstrating 3x3 same-padding convs + MaxPool halving + channel doubling."""

    def __init__(self, in_channels: int = 3, num_classes: int = 10, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        super().__init__(
            [
                ("Block1_Conv1 (3x3 same)", Conv2D(in_channels, 16, kernel_size=3, padding=1, rng=rng)),
                ("Block1_ReLU1", ReLU()),
                ("Block1_Conv2 (3x3 same)", Conv2D(16, 16, kernel_size=3, padding=1, rng=rng)),
                ("Block1_ReLU2", ReLU()),
                ("Block1_MaxPool (2x2)", MaxPool2D(2, 2)),
                ("Block2_Conv1 (3x3 same)", Conv2D(16, 32, kernel_size=3, padding=1, rng=rng)),
                ("Block2_ReLU1", ReLU()),
                ("Block2_Conv2 (3x3 same)", Conv2D(32, 32, kernel_size=3, padding=1, rng=rng)),
                ("Block2_ReLU2", ReLU()),
                ("Block2_MaxPool (2x2)", MaxPool2D(2, 2)),
                ("GlobalAvgPool", GlobalAvgPool2D()),
                ("Classifier", Linear(32, num_classes, rng=rng)),
            ]
        )


class DeepCNN(SequentialModel):
    """Configurable Plain CNN vs ResNet for side-by-side depth & gradient experiments."""

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 12,
        num_blocks: int = 6,
        num_classes: int = 4,
        use_residual: bool = True,
        block_init_scale: Optional[float] = None,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.use_residual = use_residual
        layers: List[Tuple[str, Layer]] = [
            ("Stem_Conv", Conv2D(in_channels, base_channels, kernel_size=3, padding=1, rng=rng)),
            ("Stem_ReLU", ReLU()),
        ]
        block_cls = ResidualBlock if use_residual else PlainBlock
        for idx in range(num_blocks):
            layers.append(
                (
                    f"{'Res' if use_residual else 'Plain'}Block_{idx + 1}",
                    block_cls(
                        base_channels,
                        base_channels,
                        stride=1,
                        init_scale=block_init_scale,
                        rng=rng,
                    ),
                )
            )
        layers.extend(
            [
                ("GlobalAvgPool", GlobalAvgPool2D()),
                ("Classifier", Linear(base_channels, num_classes, rng=rng)),
            ]
        )
        super().__init__(layers)


class MiniGoogLeNet:
    """Compact multi-Inception network with an auxiliary side-branch classifier.

    Demonstrates:
      1. Stacked Inception modules with independent weights & growing channels
      2. Auxiliary mid-network classifier (L_total = L_main + 0.3 * L_aux)
      3. Global Average Pooling replacing heavy FC layers
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 10, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.stem = Conv2D(in_channels, 16, kernel_size=3, padding=1, rng=rng)
        self.stem_relu = ReLU()
        self.inc1 = InceptionModule(16, 8, 8, 12, 4, 6, 6, rng=rng)   # -> 32 ch
        self.pool1 = MaxPool2D(2, 2)
        self.inc2 = InceptionModule(32, 16, 12, 24, 6, 12, 12, rng=rng)  # -> 64 ch

        # Auxiliary side-branch tapped after inc1
        self.aux_gap = GlobalAvgPool2D()
        self.aux_fc = Linear(32, num_classes, rng=rng)

        # Main classifier head
        self.main_gap = GlobalAvgPool2D()
        self.main_fc = Linear(64, num_classes, rng=rng)

    def forward(self, x: np.ndarray, return_aux: bool = True) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        h = self.stem_relu.forward(self.stem.forward(x))
        h1 = self.inc1.forward(h)
        aux_logits = self.aux_fc.forward(self.aux_gap.forward(h1)) if return_aux else None
        h2 = self.inc2.forward(self.pool1.forward(h1))
        main_logits = self.main_fc.forward(self.main_gap.forward(h2))
        return main_logits, aux_logits

    def backward(
        self,
        d_main: np.ndarray,
        d_aux: Optional[np.ndarray] = None,
        aux_weight: float = 0.3,
    ) -> np.ndarray:
        dh2 = self.main_gap.backward(self.main_fc.backward(d_main))
        dh1_from_main = self.pool1.backward(self.inc2.backward(dh2))

        if d_aux is not None:
            dh1_from_aux = self.aux_gap.backward(self.aux_fc.backward(d_aux * aux_weight))
            dh1 = dh1_from_main + dh1_from_aux
        else:
            dh1 = dh1_from_main

        dh = self.inc1.backward(dh1)
        return self.stem.backward(self.stem_relu.backward(dh))

    def params_and_grads(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return (
            self.stem.params_and_grads()
            + self.inc1.params_and_grads()
            + self.inc2.params_and_grads()
            + self.aux_fc.params_and_grads()
            + self.main_fc.params_and_grads()
        )
