"""Comprehensive unit tests including finite-difference numerical gradient checks."""

from __future__ import annotations

import unittest
import numpy as np

from numpy_cnn_lab.blocks import InceptionModule, PlainBlock, ResidualBlock
from numpy_cnn_lab.layers import (
    Conv2D,
    Flatten,
    GlobalAvgPool2D,
    Linear,
    MaxPool2D,
    ReLU,
    SoftmaxCrossEntropy,
)
from numpy_cnn_lab.models import DeepCNN, LeNet5Like, MiniGoogLeNet, MiniVGG


def numeric_grad_array(fn, arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    grad = np.zeros_like(arr)
    it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = arr[idx]
        arr[idx] = orig + eps
        fp = fn()
        arr[idx] = orig - eps
        fm = fn()
        arr[idx] = orig
        grad[idx] = (fp - fm) / (2.0 * eps)
        it.iternext()
    return grad


class TestCNNLayersAndBlocks(unittest.TestCase):
    def test_conv2d_cross_corr_and_math_conv_grads(self) -> None:
        rng = np.random.default_rng(10)
        x = rng.standard_normal((2, 3, 6, 6))
        upstream = rng.standard_normal((2, 4, 6, 6))

        for math_conv in (False, True):
            layer = Conv2D(3, 4, kernel_size=3, stride=1, padding=1, math_convolution=math_conv, rng=rng)
            out = layer.forward(x)
            self.assertEqual(out.shape, (2, 4, 6, 6))
            dx = layer.backward(upstream)

            def loss_fn() -> float:
                return float(np.sum(layer.forward(x) * upstream))

            num_dx = numeric_grad_array(loss_fn, x)
            num_dw = numeric_grad_array(loss_fn, layer.W)
            num_db = numeric_grad_array(loss_fn, layer.b)

            np.testing.assert_allclose(dx, num_dx, rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(layer.dW, num_dw, rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(layer.db, num_db, rtol=1e-4, atol=1e-5)

    def test_maxpool_zero_params_and_grad(self) -> None:
        rng = np.random.default_rng(11)
        x = rng.standard_normal((2, 3, 6, 6))
        pool = MaxPool2D(kernel_size=3, stride=1, padding=1)
        self.assertEqual(pool.param_count(), 0)
        out = pool.forward(x)
        self.assertEqual(out.shape, (2, 3, 6, 6))
        upstream = rng.standard_normal(out.shape)
        dx = pool.backward(upstream)
        num_dx = numeric_grad_array(lambda: float(np.sum(pool.forward(x) * upstream)), x)
        np.testing.assert_allclose(dx, num_dx, rtol=1e-4, atol=1e-5)

    def test_linear_and_softmax_ce_grad(self) -> None:
        rng = np.random.default_rng(12)
        x = rng.standard_normal((4, 8))
        targets = np.array([0, 2, 1, 3])
        fc = Linear(8, 4, rng=rng)
        ce = SoftmaxCrossEntropy()

        logits = fc.forward(x)
        ce.forward(logits, targets)
        dx = fc.backward(ce.backward())

        def loss_fn() -> float:
            return ce.forward(fc.forward(x), targets)

        np.testing.assert_allclose(dx, numeric_grad_array(loss_fn, x), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(fc.dW, numeric_grad_array(loss_fn, fc.W), rtol=1e-4, atol=1e-5)

    def test_lenet5_exact_shapes_and_corrected_params(self) -> None:
        model = LeNet5Like(num_classes=10, seed=42)
        records = model.inspect(np.zeros((1, 3, 32, 32)))
        by_name = {r["name"]: r for r in records}

        self.assertEqual(by_name["CONV1 (f=5, s=1)"]["shape"], (8, 28, 28))
        self.assertEqual(by_name["CONV1 (f=5, s=1)"]["params"], 608)
        self.assertEqual(by_name["POOL1 (f=2, s=2)"]["shape"], (8, 14, 14))
        self.assertEqual(by_name["POOL1 (f=2, s=2)"]["params"], 0)
        self.assertEqual(by_name["CONV2 (f=5, s=1)"]["shape"], (16, 10, 10))
        self.assertEqual(by_name["CONV2 (f=5, s=1)"]["params"], 3216)
        self.assertEqual(by_name["POOL2 (f=2, s=2)"]["shape"], (16, 5, 5))
        self.assertEqual(by_name["POOL2 (f=2, s=2)"]["params"], 0)
        self.assertEqual(by_name["FC3 (400->120)"]["params"], 48120)
        self.assertEqual(by_name["FC4 (120->84)"]["params"], 10164)
        self.assertEqual(by_name["Output Linear (84->10)"]["params"], 850)

    def test_residual_zero_weights_exact_identity_and_grad(self) -> None:
        rng = np.random.default_rng(13)
        x = np.abs(rng.standard_normal((2, 4, 5, 5))) + 0.1  # strictly positive

        # 1. Zero-weight identity preservation
        block = ResidualBlock(4, 4, stride=1, rng=rng)
        block.conv1.W.fill(0.0)
        block.conv2.W.fill(0.0)
        out = block.forward(x)
        np.testing.assert_allclose(out, x, rtol=1e-7, atol=1e-7)

        # 2. Downsampling + channel projection shortcut gradient check
        down = ResidualBlock(3, 5, stride=2, rng=rng)
        x2 = rng.standard_normal((2, 3, 6, 6))
        y2 = down.forward(x2)
        self.assertEqual(y2.shape, (2, 5, 3, 3))
        upstream = rng.standard_normal(y2.shape)
        dx2 = down.backward(upstream)
        num_dx2 = numeric_grad_array(lambda: float(np.sum(down.forward(x2) * upstream)), x2)
        np.testing.assert_allclose(dx2, num_dx2, rtol=1e-4, atol=1e-5)

    def test_inception_concat_grad_and_bottleneck_savings(self) -> None:
        rng = np.random.default_rng(14)
        inc = InceptionModule(
            in_channels=6, c1x1=2, c3x3_reduce=3, c3x3=4,
            c5x5_reduce=2, c5x5=2, pool_proj=2, use_bottleneck=True, rng=rng,
        )
        x = rng.standard_normal((2, 6, 6, 6))
        y = inc.forward(x)
        self.assertEqual(y.shape, (2, 10, 6, 6))  # 2 + 4 + 2 + 2 = 10
        upstream = rng.standard_normal(y.shape)
        dx = inc.backward(upstream)
        num_dx = numeric_grad_array(lambda: float(np.sum(inc.forward(x) * upstream)), x)
        np.testing.assert_allclose(dx, num_dx, rtol=1e-4, atol=1e-5)

        # Verify 1x1 bottleneck saves >85% MACs on GoogLeNet 3a 5x5 branch
        naive = InceptionModule(192, 64, 96, 128, 16, 32, 32, use_bottleneck=False, rng=rng)
        bottle = InceptionModule(192, 64, 96, 128, 16, 32, 32, use_bottleneck=True, rng=rng)
        m_n = naive.macs_breakdown((192, 28, 28))
        m_b = bottle.macs_breakdown((192, 28, 28))
        self.assertGreater(1.0 - m_b["branch_5x5"] / m_n["branch_5x5"], 0.85)

    def test_minigooglenet_auxiliary_branch_backward(self) -> None:
        rng = np.random.default_rng(15)
        net = MiniGoogLeNet(in_channels=3, num_classes=4, seed=42)
        x = rng.standard_normal((2, 3, 12, 12))
        y = np.array([1, 3])
        ce_main = SoftmaxCrossEntropy()
        ce_aux = SoftmaxCrossEntropy()

        main_logits, aux_logits = net.forward(x, return_aux=True)
        assert aux_logits is not None
        ce_main.forward(main_logits, y)
        ce_aux.forward(aux_logits, y)
        dx = net.backward(ce_main.backward(), ce_aux.backward(), aux_weight=0.3)

        def total_loss() -> float:
            ml, al = net.forward(x, return_aux=True)
            assert al is not None
            return ce_main.forward(ml, y) + 0.3 * ce_aux.forward(al, y)

        num_dx = numeric_grad_array(total_loss, x)
        np.testing.assert_allclose(dx, num_dx, rtol=1e-4, atol=1e-5)

    def test_deep_resnet_preserves_gradient_better_than_plain(self) -> None:
        rng = np.random.default_rng(16)
        x = rng.standard_normal((4, 1, 8, 8))
        y = np.array([0, 1, 2, 3])
        ce = SoftmaxCrossEntropy()

        plain = DeepCNN(1, 6, num_blocks=8, num_classes=4, use_residual=False, block_init_scale=0.12, seed=9)
        res = DeepCNN(1, 6, num_blocks=8, num_classes=4, use_residual=True, block_init_scale=0.12, seed=9)

        ce.forward(plain.forward(x), y)
        plain.backward(ce.backward())
        g_plain = np.linalg.norm(plain.named_layers[0][1].params_and_grads()[0][1])

        ce.forward(res.forward(x), y)
        res.backward(ce.backward())
        g_res = np.linalg.norm(res.named_layers[0][1].params_and_grads()[0][1])

        self.assertGreater(g_res, g_plain * 100.0)


if __name__ == "__main__":
    unittest.main()
