"""Lightweight pure-NumPy optimizers (SGD and Adam)."""

from __future__ import annotations

from typing import List, Tuple
import numpy as np


class SGD:
    def __init__(self, params_and_grads: List[Tuple[np.ndarray, np.ndarray]], lr: float = 1e-2) -> None:
        self.params_and_grads = params_and_grads
        self.lr = lr

    def step(self) -> None:
        for param, grad in self.params_and_grads:
            param -= self.lr * grad


class Adam:
    def __init__(
        self,
        params_and_grads: List[Tuple[np.ndarray, np.ndarray]],
        lr: float = 3e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.params_and_grads = params_and_grads
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = [np.zeros_like(p) for p, _ in params_and_grads]
        self.v = [np.zeros_like(p) for p, _ in params_and_grads]

    def step(self) -> None:
        self.t += 1
        for i, (param, grad) in enumerate(self.params_and_grads):
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * grad
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (grad * grad)
            m_hat = self.m[i] / (1.0 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1.0 - self.beta2 ** self.t)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
