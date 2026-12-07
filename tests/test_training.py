"""End-to-end MLX training, convergence, and architecture tests for all KAN types."""

import math
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pytest

from mlx_kans import (
    KAN,
    KANAttention,
    KANConv1d,
    KANConv2d,
    KANGRU,
    KATBlock,
    MultKANLayer,
)


def _train_feynman_regression(model, steps=120, lr=2e-2):
    """Train model on f(x, y) = sin(pi * x) + 0.5 * y^2."""
    rng = np.random.default_rng(0)
    x_np = rng.uniform(-1.0, 1.0, size=(128, 2)).astype(np.float32)
    y_np = (np.sin(np.pi * x_np[:, 0]) + 0.5 * (x_np[:, 1] ** 2))[:, None].astype(np.float32)
    x = mx.array(x_np)
    y = mx.array(y_np)

    def loss_fn(m, inp, tgt):
        pred = m(inp)
        return mx.mean((pred - tgt) ** 2)

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    opt = optim.AdamW(learning_rate=lr)

    init_loss = float(loss_fn(model, x, y).item())
    for _ in range(steps):
        loss, grads = loss_and_grad(model, x, y)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
    final_loss = float(loss_fn(model, x, y).item())
    return init_loss, final_loss, x


@pytest.mark.parametrize(
    "variant",
    [
        "bspline",
        "fast",
        "faster",
        "relu",
        "cheby1",
        "cheby2",
        "jacobi",
        "legendre",
        "gegenbauer",
        "hermite_prob",
        "hermite_phys",
        "laguerre",
        "bernstein",
        "fourier",
        "wav",
        "rational",
    ],
)
def test_all_kan_variants_train_and_converge(variant):
    mx.random.seed(42)
    model = KAN([2, 8, 1], variant=variant)
    init_loss, final_loss, x = _train_feynman_regression(model, steps=100, lr=2e-2)
    assert np.isfinite(final_loss), f"{variant} produced non-finite loss"
    assert final_loss < init_loss * 0.25, f"{variant} did not converge: {init_loss:.4f} -> {final_loss:.4f}"

    # Verify compile_for_inference works for EVERY variant!
    compiled = model.compile_for_inference(lut_size=256, x_range=(-3.0, 3.0), interp="linear")
    y_orig = model(x)
    y_comp = compiled(x)
    mx.eval(y_orig, y_comp)
    assert np.isfinite(np.asarray(y_comp)).all()


def test_bspline_coarse_to_fine_grid_extension_and_symbolic():
    mx.random.seed(123)
    model = KAN([2, 6, 1], variant="bspline", grid_size=4, spline_order=3)
    init_loss, mid_loss, x = _train_feynman_regression(model, steps=80, lr=2e-2)
    model.extend_grid(new_grid_size=8, x=x)
    assert model.layers[0].grid_size == 8
    _, final_loss, _ = _train_feynman_regression(model, steps=80, lr=1e-2)
    assert final_loss < init_loss * 0.1

    # Regularization loss & symbolic summary
    reg = model.regularization_loss(l1_weight=1.0, entropy_weight=0.1)
    mx.eval(reg)
    assert float(reg.item()) > 0.0

    sym = model.layers[0].suggest_symbolic(0, 0, x_range=(-1.0, 1.0), top_k=2)
    assert len(sym) == 2 and sym[0]["r2"] > 0.5


def test_multkan_learns_multiplication():
    mx.random.seed(7)
    layer1 = MultKANLayer(2, n_add=2, n_mult=2, mult_arity=2, variant="bspline")
    layer2 = KAN([4, 1], variant="bspline")

    class MultNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = layer1
            self.l2 = layer2

        def __call__(self, x):
            return self.l2(self.l1(x))

    net = MultNet()
    rng = np.random.default_rng(7)
    x = mx.array(rng.uniform(-1.0, 1.0, size=(128, 2)).astype(np.float32))
    y = (x[:, 0:1] * x[:, 1:2])

    def loss_fn(m, inp, tgt):
        return mx.mean((m(inp) - tgt) ** 2)

    lg = nn.value_and_grad(net, loss_fn)
    opt = optim.AdamW(learning_rate=2e-2)
    init_l = float(loss_fn(net, x, y).item())
    for _ in range(100):
        l, g = lg(net, x, y)
        opt.update(net, g)
        mx.eval(net.parameters(), opt.state)
    final_l = float(loss_fn(net, x, y).item())
    assert final_l < init_l * 0.05


def test_conv_kan_1d_and_2d_training():
    mx.random.seed(9)
    conv2 = KANConv2d(3, 6, kernel_size=3, stride=1, padding=1, variant="fast")
    x2 = mx.random.normal((2, 8, 8, 3))
    y2 = mx.random.normal((2, 8, 8, 6))

    lg2 = nn.value_and_grad(conv2, lambda m, a, b: mx.mean((m(a) - b) ** 2))
    opt2 = optim.AdamW(learning_rate=1e-2)
    l0, g = lg2(conv2, x2, y2)
    opt2.update(conv2, g)
    mx.eval(l0, conv2.parameters(), opt2.state)
    for _ in range(15):
        l1, g = lg2(conv2, x2, y2)
        opt2.update(conv2, g)
        mx.eval(l1, conv2.parameters(), opt2.state)
    assert float(l1.item()) < float(l0.item())

    # Compiled conv2d inference
    conv2_baked = conv2.compile_for_inference(lut_size=128, x_range=(-3.0, 3.0))
    out_exact = conv2(x2)
    out_baked = conv2_baked(x2)
    mx.eval(out_exact, out_baked)
    assert out_baked.shape == out_exact.shape

    # 1D Conv KAN
    conv1 = KANConv1d(4, 8, kernel_size=3, stride=1, padding=1, variant="cheby")
    x1 = mx.random.normal((2, 16, 4))
    y1 = mx.random.normal((2, 16, 8))
    lg1 = nn.value_and_grad(conv1, lambda m, a, b: mx.mean((m(a) - b) ** 2))
    l1_0, g1 = lg1(conv1, x1, y1)
    mx.eval(l1_0, g1)
    assert np.isfinite(float(l1_0.item()))


def test_kat_transformer_and_kan_gru():
    mx.random.seed(11)
    block = KATBlock(d_model=32, num_heads=4, d_ff=64, num_groups=4, kan_attention=True)
    x = mx.random.normal((2, 10, 32))
    target = mx.random.normal((2, 10, 32))
    lg = nn.value_and_grad(block, lambda m, a, b: mx.mean((m(a) - b) ** 2))
    opt = optim.AdamW(learning_rate=5e-3)
    l0, g = lg(block, x, target)
    opt.update(block, g)
    mx.eval(l0, block.parameters(), opt.state)
    for _ in range(10):
        l1, g = lg(block, x, target)
        opt.update(block, g)
        mx.eval(l1, block.parameters(), opt.state)
    assert float(l1.item()) < float(l0.item())

    # KAN-GRU
    gru = KANGRU(input_size=6, hidden_size=8, variant="faster")
    xs = mx.random.normal((3, 5, 6))
    ys = mx.random.normal((3, 5, 8))
    lg_g = nn.value_and_grad(gru, lambda m, a, b: mx.mean((m(a)[0] - b) ** 2))
    opt_g = optim.AdamW(learning_rate=1e-2)
    gl0, gg = lg_g(gru, xs, ys)
    opt_g.update(gru, gg)
    mx.eval(gl0, gru.parameters(), opt_g.state)
    for _ in range(10):
        gl1, gg = lg_g(gru, xs, ys)
        opt_g.update(gru, gg)
        mx.eval(gl1, gru.parameters(), opt_g.state)
    assert float(gl1.item()) < float(gl0.item())
