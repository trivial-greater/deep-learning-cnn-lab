"""Offline synthetic visual pattern dataset for fast CPU CNN experiments."""

from __future__ import annotations

from typing import Tuple
import numpy as np


def make_digit7_image(size: int = 16) -> np.ndarray:
    """Return a clean (1, 1, size, size) canonical handwritten-style digit '7'."""
    g = np.zeros((size, size), dtype=np.float64)
    top_r = max(1, size // 8)
    g[top_r : top_r + 2, 2 : size - 2] = 1.0
    for y in range(top_r + 1, size - 1):
        cx = (size - 3.5) - (y - (top_r + 1)) * 0.56
        for x in range(size):
            dist = abs(x - cx)
            if dist < 1.15:
                g[y, x] = max(g[y, x], 1.0 - 0.25 * dist)
    return g[None, None, :, :]


def make_shape_dataset(
    num_samples: int = 320,
    image_size: int = 12,
    noise_std: float = 0.12,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate 4-class 2D visual patterns with random shifts and Gaussian noise.

    Classes:
      0: Digit '7' (top bar + diagonal stroke)
      1: Plus '+'  (horizontal + vertical intersecting bars)
      2: Hollow square 'O' (closed 4-sided frame)
      3: Diagonal 'X' (two crossing diagonals)
    """
    rng = np.random.default_rng(seed)
    x = np.zeros((num_samples, 1, image_size, image_size), dtype=np.float64)
    y = np.zeros((num_samples,), dtype=np.int64)

    for i in range(num_samples):
        cls = i % 4
        y[i] = cls
        img = np.zeros((image_size, image_size), dtype=np.float64)
        dy = int(rng.integers(-1, 2))
        dx = int(rng.integers(-1, 2))

        def paint(r: int, c: int, val: float = 1.0) -> None:
            rr, cc = r + dy, c + dx
            if 0 <= rr < image_size and 0 <= cc < image_size:
                img[rr, cc] = max(img[rr, cc], val)

        if cls == 0:  # '7'
            for c in range(2, image_size - 2):
                paint(2, c)
            for r in range(2, image_size - 2):
                c = int(round((image_size - 3) - (r - 2) * 0.65))
                paint(r, c)
                paint(r, c - 1, 0.6)
        elif cls == 1:  # '+'
            mid = image_size // 2
            for k in range(2, image_size - 2):
                paint(mid, k)
                paint(k, mid)
        elif cls == 2:  # Hollow square 'O'
            for k in range(2, image_size - 2):
                paint(2, k)
                paint(image_size - 3, k)
                paint(k, 2)
                paint(k, image_size - 3)
        else:  # 'X'
            for k in range(2, image_size - 2):
                paint(k, k)
                paint(k, image_size - 1 - k)

        img += rng.normal(0.0, noise_std, size=img.shape)
        x[i, 0] = np.clip(img, 0.0, 1.0)

    perm = rng.permutation(num_samples)
    return x[perm], y[perm]
