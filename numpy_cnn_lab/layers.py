"""Core neural network layers implemented from scratch in pure NumPy.

All spatial tensors use NCHW layout: (batch_size, channels, height, width).
Every layer exposes forward(), backward(), params_and_grads(), and param_count().
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np


def _to_pair(val: int | Tuple[int, int]) -> Tuple[int, int]:
    return (val, val) if isinstance(val, int) else val


def im2col(
    x: np.ndarray,
    kh: int,
    kw: int,
    stride: int,
    padding: int,
) -> Tuple[np.ndarray, int, int]:
    """Convert NCHW image batch into 2D column matrix for fast vectorized convolution."""
    n, c, h, w = x.shape
    h_out = (h + 2 * padding - kh) // stride + 1
    w_out = (w + 2 * padding - kw) // stride + 1
    if h_out <= 0 or w_out <= 0:
        raise ValueError(
            f"Invalid conv geometry: input=({h},{w}), kernel=({kh},{kw}), "
            f"stride={stride}, padding={padding}"
        )

    if padding > 0:
        x_pad = np.pad(
            x,
            ((0, 0), (0, 0), (padding, padding), (padding, padding)),
            mode="constant",
        )
    else:
        x_pad = x

    cols = np.empty((n, c, kh, kw, h_out, w_out), dtype=x.dtype)
    for y in range(kh):
        y_max = y + stride * h_out
        for x_i in range(kw):
            x_max = x_i + stride * w_out
            cols[:, :, y, x_i, :, :] = x_pad[:, :, y:y_max:stride, x_i:x_max:stride]

    cols_2d = cols.transpose(0, 4, 5, 1, 2, 3).reshape(n * h_out * w_out, -1)
    return cols_2d, h_out, w_out


def col2im(
    dcols: np.ndarray,
    x_shape: Tuple[int, int, int, int],
    kh: int,
    kw: int,
    stride: int,
    padding: int,
    h_out: int,
    w_out: int,
) -> np.ndarray:
    """Inverse of im2col: scatter column gradients back into NCHW input gradients."""
    n, c, h, w = x_shape
    h_pad = h + 2 * padding
    w_pad = w + 2 * padding
    dx_pad = np.zeros((n, c, h_pad, w_pad), dtype=dcols.dtype)

    cols = dcols.reshape(n, h_out, w_out, c, kh, kw).transpose(0, 3, 4, 5, 1, 2)
    for y in range(kh):
        y_max = y + stride * h_out
        for x_i in range(kw):
            x_max = x_i + stride * w_out
            dx_pad[:, :, y:y_max:stride, x_i:x_max:stride] += cols[:, :, y, x_i, :, :]

    if padding > 0:
        return dx_pad[:, :, padding:-padding, padding:-padding]
    return dx_pad


class Layer:
    """Minimal base interface for all layers."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def backward(self, dout: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def params_and_grads(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return []

    def param_count(self) -> int:
        return sum(p.size for p, _ in self.params_and_grads())


class Conv2D(Layer):
    """2D Convolution (cross-correlation by default, optional 180-deg flip).

    Weight shape: (out_channels, in_channels, kH, kW)
    Notice the iron rule: each filter's channel dimension MUST equal in_channels,
    while out_channels equals the number of filters.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Tuple[int, int],
        stride: int = 1,
        padding: int = 0,
        math_convolution: bool = False,
        init_scale: Optional[float] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kh, self.kw = _to_pair(kernel_size)
        self.stride = stride
        self.padding = padding
        self.math_convolution = math_convolution

        gen = rng if rng is not None else np.random.default_rng()
        fan_in = in_channels * self.kh * self.kw
        scale = init_scale if init_scale is not None else np.sqrt(2.0 / fan_in)
        self.W = (gen.standard_normal((out_channels, in_channels, self.kh, self.kw)) * scale).astype(np.float64)
        self.b = np.zeros((out_channels,), dtype=np.float64)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

        self._x_shape: Optional[Tuple[int, int, int, int]] = None
        self._cols: Optional[np.ndarray] = None
        self._h_out: int = 0
        self._w_out: int = 0

    def _effective_weight(self) -> np.ndarray:
        if self.math_convolution:
            return self.W[:, :, ::-1, ::-1]
        return self.W

    def forward(self, x: np.ndarray) -> np.ndarray:
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Channel mismatch: filter expects in_channels={self.in_channels}, "
                f"but received {x.shape[1]}"
            )
        cols, h_out, w_out = im2col(x, self.kh, self.kw, self.stride, self.padding)
        w_eff = self._effective_weight().reshape(self.out_channels, -1)
        out = cols @ w_eff.T + self.b
        out = out.reshape(x.shape[0], h_out, w_out, self.out_channels).transpose(0, 3, 1, 2)

        self._x_shape = x.shape
        self._cols = cols
        self._h_out = h_out
        self._w_out = w_out
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._x_shape is not None and self._cols is not None
        dout_flat = dout.transpose(0, 2, 3, 1).reshape(-1, self.out_channels)
        self.db[...] = dout_flat.sum(axis=0)
        dW_eff = (dout_flat.T @ self._cols).reshape(self.W.shape)
        if self.math_convolution:
            self.dW[...] = dW_eff[:, :, ::-1, ::-1]
        else:
            self.dW[...] = dW_eff

        w_eff = self._effective_weight().reshape(self.out_channels, -1)
        dcols = dout_flat @ w_eff
        return col2im(
            dcols,
            self._x_shape,
            self.kh,
            self.kw,
            self.stride,
            self.padding,
            self._h_out,
            self._w_out,
        )

    def params_and_grads(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return [(self.W, self.dW), (self.b, self.db)]

    def macs(self, input_chw: Tuple[int, int, int]) -> int:
        """Multiply-accumulate operations for a single sample of shape (C, H, W)."""
        c, h, w = input_chw
        assert c == self.in_channels
        h_out = (h + 2 * self.padding - self.kh) // self.stride + 1
        w_out = (w + 2 * self.padding - self.kw) // self.stride + 1
        return self.out_channels * h_out * w_out * (self.in_channels * self.kh * self.kw)


class MaxPool2D(Layer):
    """2D Max Pooling layer (0 learnable parameters; preserves channel count)."""

    def __init__(
        self,
        kernel_size: int | Tuple[int, int] = 2,
        stride: Optional[int] = None,
        padding: int = 0,
    ) -> None:
        self.kh, self.kw = _to_pair(kernel_size)
        self.stride = self.kh if stride is None else stride
        self.padding = padding

        self._x_shape: Optional[Tuple[int, int, int, int]] = None
        self._argmax: Optional[np.ndarray] = None
        self._h_out: int = 0
        self._w_out: int = 0

    def forward(self, x: np.ndarray) -> np.ndarray:
        n, c, h, w = x.shape
        h_out = (h + 2 * self.padding - self.kh) // self.stride + 1
        w_out = (w + 2 * self.padding - self.kw) // self.stride + 1

        if self.padding > 0:
            x_pad = np.pad(
                x,
                ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)),
                mode="constant",
                constant_values=-np.inf,
            )
        else:
            x_pad = x

        windows = np.empty((n, c, self.kh, self.kw, h_out, w_out), dtype=x.dtype)
        for y in range(self.kh):
            y_max = y + self.stride * h_out
            for x_i in range(self.kw):
                x_max = x_i + self.stride * w_out
                windows[:, :, y, x_i, :, :] = x_pad[:, :, y:y_max:self.stride, x_i:x_max:self.stride]

        flat = windows.reshape(n, c, self.kh * self.kw, h_out, w_out)
        self._argmax = np.argmax(flat, axis=2)
        out = np.max(flat, axis=2)
        self._x_shape = x.shape
        self._h_out = h_out
        self._w_out = w_out
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._x_shape is not None and self._argmax is not None
        n, c, h, w = self._x_shape
        h_pad = h + 2 * self.padding
        w_pad = w + 2 * self.padding
        dx_pad = np.zeros((n, c, h_pad, w_pad), dtype=dout.dtype)

        for y in range(self.kh):
            y_max = y + self.stride * self._h_out
            for x_i in range(self.kw):
                x_max = x_i + self.stride * self._w_out
                idx = y * self.kw + x_i
                mask = (self._argmax == idx)
                dx_pad[:, :, y:y_max:self.stride, x_i:x_max:self.stride] += dout * mask

        if self.padding > 0:
            return dx_pad[:, :, self.padding:-self.padding, self.padding:-self.padding]
        return dx_pad


class GlobalAvgPool2D(Layer):
    """Average each feature map spatially: (N, C, H, W) -> (N, C)."""

    def __init__(self) -> None:
        self._x_shape: Optional[Tuple[int, int, int, int]] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x_shape = x.shape
        return x.mean(axis=(2, 3))

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._x_shape is not None
        n, c, h, w = self._x_shape
        return np.broadcast_to(dout[:, :, None, None] / (h * w), (n, c, h, w)).copy()


class ReLU(Layer):
    """Element-wise Rectified Linear Unit."""

    def __init__(self) -> None:
        self._mask: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._mask = x > 0
        return np.where(self._mask, x, 0.0)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._mask is not None
        return dout * self._mask


class Flatten(Layer):
    """Flatten spatial & channel dimensions: (N, C, H, W) -> (N, C*H*W)."""

    def __init__(self) -> None:
        self._x_shape: Optional[Tuple[int, ...]] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._x_shape is not None
        return dout.reshape(self._x_shape)


class Linear(Layer):
    """Fully-connected layer: y = x @ W.T + b.

    W has shape (out_features, in_features), e.g., (10, 84) before Softmax.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        init_scale: Optional[float] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.in_features = in_features
        self.out_features = out_features
        gen = rng if rng is not None else np.random.default_rng()
        scale = init_scale if init_scale is not None else np.sqrt(2.0 / in_features)
        self.W = (gen.standard_normal((out_features, in_features)) * scale).astype(np.float64)
        self.b = np.zeros((out_features,), dtype=np.float64)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._x: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        return x @ self.W.T + self.b

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self._x is not None
        self.dW[...] = dout.T @ self._x
        self.db[...] = dout.sum(axis=0)
        return dout @ self.W

    def params_and_grads(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        return [(self.W, self.dW), (self.b, self.db)]


class SoftmaxCrossEntropy:
    """Combined Softmax activation + Cross-Entropy loss for multi-class classification."""

    def __init__(self) -> None:
        self._probs: Optional[np.ndarray] = None
        self._targets: Optional[np.ndarray] = None

    @staticmethod
    def softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def forward(self, logits: np.ndarray, targets: np.ndarray) -> float:
        probs = self.softmax(logits)
        n = logits.shape[0]
        eps = 1e-12
        loss = -np.mean(np.log(np.clip(probs[np.arange(n), targets], eps, 1.0)))
        self._probs = probs
        self._targets = targets
        return float(loss)

    def backward(self) -> np.ndarray:
        assert self._probs is not None and self._targets is not None
        n = self._probs.shape[0]
        grad = self._probs.copy()
        grad[np.arange(n), self._targets] -= 1.0
        return grad / n
