"""Building blocks: ResidualBlock, PlainBlock, and InceptionModule."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from .layers import Conv2D, Layer, MaxPool2D, ReLU


class PlainBlock(Layer):
    """Two-layer convolutional block WITHOUT skip connection: y = ReLU(F(x))."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        init_scale: Optional[float] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.conv1 = Conv2D(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1,
            init_scale=init_scale, rng=rng,
        )
        self.relu1 = ReLU()
        self.conv2 = Conv2D(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1,
            init_scale=init_scale, rng=rng,
        )
        self.relu_out = ReLU()

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = self.relu1.forward(self.conv1.forward(x))
        fx = self.conv2.forward(h)
        return self.relu_out.forward(fx)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        dfx = self.relu_out.backward(dout)
        dh = self.conv2.backward(dfx)
        dh = self.relu1.backward(dh)
        return self.conv1.backward(dh)

    def params_and_grads(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return self.conv1.params_and_grads() + self.conv2.params_and_grads()


class ResidualBlock(Layer):
    """ResNet building block: y = ReLU(F(x) + shortcut(x)).

    When in_channels != out_channels or stride != 1, a 1x1 Conv shortcut aligns
    both spatial dimensions and channel count so addition is exact.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        init_scale: Optional[float] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.conv1 = Conv2D(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1,
            init_scale=init_scale, rng=rng,
        )
        self.relu1 = ReLU()
        self.conv2 = Conv2D(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1,
            init_scale=init_scale, rng=rng,
        )
        self.shortcut: Optional[Conv2D] = None
        if stride != 1 or in_channels != out_channels:
            self.shortcut = Conv2D(
                in_channels, out_channels, kernel_size=1, stride=stride, padding=0,
                rng=rng,
            )
        self.relu_out = ReLU()

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = self.relu1.forward(self.conv1.forward(x))
        fx = self.conv2.forward(h)
        skip = self.shortcut.forward(x) if self.shortcut is not None else x
        return self.relu_out.forward(fx + skip)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        # Addition splits the upstream gradient identically to both branches:
        # dL/dx = dL/d(fx+skip) * dF/dx  +  dL/d(fx+skip) * d(skip)/dx
        dsum = self.relu_out.backward(dout)
        dh = self.conv2.backward(dsum)
        dh = self.relu1.backward(dh)
        dx_main = self.conv1.backward(dh)
        dx_skip = self.shortcut.backward(dsum) if self.shortcut is not None else dsum
        return dx_main + dx_skip

    def params_and_grads(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        pg = self.conv1.params_and_grads() + self.conv2.params_and_grads()
        if self.shortcut is not None:
            pg += self.shortcut.params_and_grads()
        return pg


class InceptionModule(Layer):
    """GoogLeNet Inception module with 4 parallel multi-scale branches.

    All 4 branches preserve H and W using matched padding:
      - 1x1 conv: padding=0
      - 3x3 conv: padding=1
      - 5x5 conv: padding=2
      - 3x3 maxpool (stride=1): padding=1
    Outputs are concatenated along the channel dimension (axis=1).
    """

    def __init__(
        self,
        in_channels: int,
        c1x1: int,
        c3x3_reduce: int,
        c3x3: int,
        c5x5_reduce: int,
        c5x5: int,
        pool_proj: int,
        use_bottleneck: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.in_channels = in_channels
        self.use_bottleneck = use_bottleneck
        self.branch_channels = (c1x1, c3x3, c5x5, pool_proj if use_bottleneck else in_channels)

        # Branch 1: 1x1 conv
        self.b1_conv = Conv2D(in_channels, c1x1, kernel_size=1, padding=0, rng=rng)
        self.b1_relu = ReLU()

        # Branch 2: [1x1 reduce] -> 3x3 conv
        self.b2_reduce = (
            Conv2D(in_channels, c3x3_reduce, kernel_size=1, padding=0, rng=rng)
            if use_bottleneck
            else None
        )
        self.b2_reduce_relu = ReLU() if use_bottleneck else None
        self.b2_conv = Conv2D(
            c3x3_reduce if use_bottleneck else in_channels,
            c3x3, kernel_size=3, padding=1, rng=rng,
        )
        self.b2_relu = ReLU()

        # Branch 3: [1x1 reduce] -> 5x5 conv
        self.b3_reduce = (
            Conv2D(in_channels, c5x5_reduce, kernel_size=1, padding=0, rng=rng)
            if use_bottleneck
            else None
        )
        self.b3_reduce_relu = ReLU() if use_bottleneck else None
        self.b3_conv = Conv2D(
            c5x5_reduce if use_bottleneck else in_channels,
            c5x5, kernel_size=5, padding=2, rng=rng,
        )
        self.b3_relu = ReLU()

        # Branch 4: 3x3 MaxPool (s=1, p=1) -> [1x1 proj]
        self.b4_pool = MaxPool2D(kernel_size=3, stride=1, padding=1)
        self.b4_proj = (
            Conv2D(in_channels, pool_proj, kernel_size=1, padding=0, rng=rng)
            if use_bottleneck
            else None
        )
        self.b4_relu = ReLU() if use_bottleneck else None

    def forward(self, x: np.ndarray) -> np.ndarray:
        out1 = self.b1_relu.forward(self.b1_conv.forward(x))

        h2 = self.b2_reduce_relu.forward(self.b2_reduce.forward(x)) if self.b2_reduce else x
        out2 = self.b2_relu.forward(self.b2_conv.forward(h2))

        h3 = self.b3_reduce_relu.forward(self.b3_reduce.forward(x)) if self.b3_reduce else x
        out3 = self.b3_relu.forward(self.b3_conv.forward(h3))

        h4 = self.b4_pool.forward(x)
        out4 = self.b4_relu.forward(self.b4_proj.forward(h4)) if self.b4_proj else h4

        return np.concatenate([out1, out2, out3, out4], axis=1)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        c1, c2, c3, _ = self.branch_channels
        splits = [c1, c1 + c2, c1 + c2 + c3]
        d1, d2, d3, d4 = np.split(dout, splits, axis=1)

        dx1 = self.b1_conv.backward(self.b1_relu.backward(d1))

        dh2 = self.b2_conv.backward(self.b2_relu.backward(d2))
        dx2 = self.b2_reduce.backward(self.b2_reduce_relu.backward(dh2)) if self.b2_reduce else dh2

        dh3 = self.b3_conv.backward(self.b3_relu.backward(d3))
        dx3 = self.b3_reduce.backward(self.b3_reduce_relu.backward(dh3)) if self.b3_reduce else dh3

        dh4 = self.b4_proj.backward(self.b4_relu.backward(d4)) if self.b4_proj else d4
        dx4 = self.b4_pool.backward(dh4)

        return dx1 + dx2 + dx3 + dx4

    def params_and_grads(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        pg = self.b1_conv.params_and_grads()
        if self.b2_reduce:
            pg += self.b2_reduce.params_and_grads()
        pg += self.b2_conv.params_and_grads()
        if self.b3_reduce:
            pg += self.b3_reduce.params_and_grads()
        pg += self.b3_conv.params_and_grads()
        if self.b4_proj:
            pg += self.b4_proj.params_and_grads()
        return pg

    def macs_breakdown(self, input_chw: Tuple[int, int, int]) -> Dict[str, int]:
        """Exact single-sample MACs breakdown by branch."""
        c, h, w = input_chw
        assert c == self.in_channels
        b1 = self.b1_conv.macs((c, h, w))
        if self.b2_reduce:
            b2 = self.b2_reduce.macs((c, h, w)) + self.b2_conv.macs((self.b2_reduce.out_channels, h, w))
        else:
            b2 = self.b2_conv.macs((c, h, w))
        if self.b3_reduce:
            b3 = self.b3_reduce.macs((c, h, w)) + self.b3_conv.macs((self.b3_reduce.out_channels, h, w))
        else:
            b3 = self.b3_conv.macs((c, h, w))
        b4 = self.b4_proj.macs((c, h, w)) if self.b4_proj else 0
        return {
            "branch_1x1": b1,
            "branch_3x3": b2,
            "branch_5x5": b3,
            "branch_pool": b4,
            "total": b1 + b2 + b3 + b4,
        }
