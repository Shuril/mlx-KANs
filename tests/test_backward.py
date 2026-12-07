"""Finite-difference gradient verification for ALL mlx_kans custom Metal VJPs."""

import mlx.core as mx
import numpy as np
import pytest

from mlx_kans.kernels import (
    bspline_kan,
    fourier_kan,
    im2col_1d,
    im2col_2d,
    poly_kan,
    rational_activation,
    rbf_kan,
    relu_kan,
    wav_kan,
)


def finite_diff_grad(fn, arrays, arg_idx, eps=1e-3):
    """Central finite-difference gradient of scalar loss fn(*arrays) w.r.t. arrays[arg_idx]."""
    base = np.asarray(arrays[arg_idx], dtype=np.float32).copy()
    grad_num = np.zeros_like(base, dtype=np.float64)
    flat = base.reshape(-1)
    gflat = grad_num.reshape(-1)

    for i in range(flat.size):
        orig = flat[i]
        flat[i] = orig + eps
        a_plus = list(arrays)
        a_plus[arg_idx] = mx.array(base)
        lp = float(fn(*a_plus).item())

        flat[i] = orig - eps
        a_minus = list(arrays)
        a_minus[arg_idx] = mx.array(base)
        lm = float(fn(*a_minus).item())

        flat[i] = orig
        gflat[i] = (lp - lm) / (2.0 * eps)

    return grad_num


def check_vjp(fn, arrays, check_indices, eps=1e-3, rtol=2e-2, atol=3e-3):
    """Verify MLX custom VJP gradients against central finite differences."""
    grads = mx.grad(fn, argnums=tuple(check_indices))(*arrays)
    if len(check_indices) == 1:
        grads = (grads,)
    mx.eval(*grads)
    for idx, g_ana in zip(check_indices, grads):
        g_num = finite_diff_grad(fn, arrays, idx, eps=eps)
        np.testing.assert_allclose(
            np.asarray(g_ana, dtype=np.float64),
            g_num,
            rtol=rtol,
            atol=atol,
            err_msg=f"Gradient mismatch on arg {idx}",
        )


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("act", ["silu", "gelu", "tanh", "none"])
@pytest.mark.parametrize("backend", ["fused", "gemm"])
def test_bspline_vjp(k, act, backend):
    rng = np.random.default_rng(100 + k)
    B, Din, Dout, G = 4, 3, 5, 4
    K = G + k
    # Stay slightly off exact knots for smooth finite diff (especially k=1)
    x = mx.array(rng.uniform(-0.85, 0.85, size=(B, Din)).astype(np.float32) + 0.013)
    h = 2.0 / G
    knots = np.linspace(-1.0 - k * h, 1.0 + k * h, G + 2 * k + 1, dtype=np.float32)
    grid = mx.array(np.broadcast_to(knots[None, :], (Din, knots.size)).copy())
    ws = mx.array(rng.normal(0, 0.3, size=(Din, K, Dout)).astype(np.float32))
    wb = mx.array(rng.normal(0, 0.3, size=(Din, Dout)).astype(np.float32))
    bias = mx.array(rng.normal(0, 0.1, size=(Dout,)).astype(np.float32))
    v = mx.array(rng.normal(0, 1.0, size=(B, Dout)).astype(np.float32))

    def loss(x_, ws_, wb_, b_):
        y = bspline_kan(x_, grid, ws_, wb_ if act != "none" else None, b_, k=k, base_act=act, backend=backend)
        return mx.sum(y * v)

    indices = [0, 1, 2, 3] if act != "none" else [0, 1, 3]
    check_vjp(loss, [x, ws, wb, bias], indices)


@pytest.mark.parametrize("mode", ["gaussian", "rswaf"])
@pytest.mark.parametrize("per_in", [False, True])
def test_rbf_vjp(mode, per_in):
    rng = np.random.default_rng(200)
    B, Din, Dout, G = 4, 3, 4, 4
    x = mx.array(rng.normal(0, 0.8, size=(B, Din)).astype(np.float32))
    if per_in:
        c = mx.array(rng.uniform(-1.5, 1.5, size=(Din, G)).astype(np.float32))
        s = mx.array(rng.uniform(0.7, 1.4, size=(Din, G)).astype(np.float32))
    else:
        c = mx.array(np.linspace(-1.5, 1.5, G, dtype=np.float32))
        s = mx.array(np.full((G,), 1.0, dtype=np.float32))
    wr = mx.array(rng.normal(0, 0.3, size=(Din, G, Dout)).astype(np.float32))
    wb = mx.array(rng.normal(0, 0.3, size=(Din, Dout)).astype(np.float32))
    bias = mx.array(rng.normal(0, 0.1, size=(Dout,)).astype(np.float32))
    v = mx.array(rng.normal(0, 1.0, size=(B, Dout)).astype(np.float32))

    def loss(x_, c_, s_, wr_, wb_, b_):
        y = rbf_kan(x_, c_, s_, wr_, wb_, b_, mode=mode, base_act="silu", learn_grid=True)
        return mx.sum(y * v)

    check_vjp(loss, [x, c, s, wr, wb, bias], [0, 1, 2, 3, 4, 5])


def test_relukan_vjp():
    rng = np.random.default_rng(300)
    B, Din, Dout, G, k = 4, 3, 5, 4, 3
    K = G + k
    x = mx.array(rng.uniform(-0.9, 0.9, size=(B, Din)).astype(np.float32))
    wr = mx.array(rng.normal(0, 0.3, size=(Din, K, Dout)).astype(np.float32))
    wb = mx.array(rng.normal(0, 0.3, size=(Din, Dout)).astype(np.float32))
    bias = mx.array(rng.normal(0, 0.1, size=(Dout,)).astype(np.float32))
    v = mx.array(rng.normal(0, 1.0, size=(B, Dout)).astype(np.float32))

    def loss(x_, wr_, wb_, b_):
        y = relu_kan(x_, wr_, wb_, b_, x_min=-1.0, x_max=1.0, k=k, base_act="silu")
        return mx.sum(y * v)

    check_vjp(loss, [x, wr, wb, bias], [0, 1, 2, 3])


@pytest.mark.parametrize(
    "poly_type",
    ["cheby1", "cheby2", "jacobi", "legendre", "hermite_prob", "hermite_phys", "laguerre", "bernstein"],
)
def test_poly_vjp(poly_type):
    rng = np.random.default_rng(400)
    B, Din, Dout, deg = 4, 3, 4, 4
    K = deg + 1
    x = mx.array(rng.uniform(-1.0, 1.0, size=(B, Din)).astype(np.float32))
    wp = mx.array(rng.normal(0, 0.25, size=(Din, K, Dout)).astype(np.float32))
    wb = mx.array(rng.normal(0, 0.25, size=(Din, Dout)).astype(np.float32))
    bias = mx.array(rng.normal(0, 0.1, size=(Dout,)).astype(np.float32))
    v = mx.array(rng.normal(0, 1.0, size=(B, Dout)).astype(np.float32))

    def loss(x_, wp_, wb_, b_):
        y = poly_kan(x_, wp_, wb_, b_, poly_type=poly_type, alpha=0.5, beta=0.7, normalize=True, base_act="silu")
        return mx.sum(y * v)

    check_vjp(loss, [x, wp, wb, bias], [0, 1, 2, 3])


def test_fourier_vjp():
    rng = np.random.default_rng(500)
    B, Din, Dout, G = 4, 3, 4, 4
    x = mx.array(rng.uniform(-2.0, 2.0, size=(B, Din)).astype(np.float32))
    wf = mx.array(rng.normal(0, 0.2, size=(Din, 2 * G, Dout)).astype(np.float32))
    wb = mx.array(rng.normal(0, 0.2, size=(Din, Dout)).astype(np.float32))
    bias = mx.array(rng.normal(0, 0.1, size=(Dout,)).astype(np.float32))
    v = mx.array(rng.normal(0, 1.0, size=(B, Dout)).astype(np.float32))

    def loss(x_, wf_, wb_, b_):
        y = fourier_kan(x_, wf_, wb_, b_, base_act="silu")
        return mx.sum(y * v)

    check_vjp(loss, [x, wf, wb, bias], [0, 1, 2, 3])


@pytest.mark.parametrize("wavelet", ["mexican_hat", "morlet", "dog", "shannon"])
def test_wavkan_vjp(wavelet):
    rng = np.random.default_rng(600)
    B, Din, Dout = 4, 3, 4
    x = mx.array(rng.uniform(-1.0, 1.0, size=(B, Din)).astype(np.float32))
    ww = mx.array(rng.normal(0, 0.3, size=(Din, Dout)).astype(np.float32))
    mu = mx.array(rng.normal(0, 0.3, size=(Din, Dout)).astype(np.float32))
    sc = mx.array(rng.uniform(0.7, 1.5, size=(Din, Dout)).astype(np.float32))
    wb = mx.array(rng.normal(0, 0.2, size=(Din, Dout)).astype(np.float32))
    bias = mx.array(rng.normal(0, 0.1, size=(Dout,)).astype(np.float32))
    v = mx.array(rng.normal(0, 1.0, size=(B, Dout)).astype(np.float32))

    def loss(x_, ww_, mu_, sc_, wb_, b_):
        y = wav_kan(x_, ww_, mu_, sc_, wb_, b_, wavelet=wavelet, base_act="silu")
        return mx.sum(y * v)

    check_vjp(loss, [x, ww, mu, sc, wb, bias], [0, 1, 2, 3, 4, 5])


def test_rational_vjp():
    rng = np.random.default_rng(700)
    B, D, G = 4, 6, 2
    # Avoid x=0 cusp where S(x) == 0
    x = mx.array(rng.choice([-1.0, 1.0], size=(B, D)).astype(np.float32) * rng.uniform(0.4, 1.5, size=(B, D)).astype(np.float32))
    a = mx.array(rng.normal(0, 0.3, size=(G, 6)).astype(np.float32))
    b = mx.array(rng.uniform(0.1, 0.4, size=(G, 4)).astype(np.float32))
    v = mx.array(rng.normal(0, 1.0, size=(B, D)).astype(np.float32))

    def loss(x_, a_, b_):
        return mx.sum(rational_activation(x_, a_, b_) * v)

    check_vjp(loss, [x, a, b], [0, 1, 2])


def test_im2col_vjp():
    rng = np.random.default_rng(800)
    x2 = mx.array(rng.normal(0, 1.0, size=(1, 4, 4, 2)).astype(np.float32))
    v2 = mx.array(rng.normal(0, 1.0, size=(16, 18)).astype(np.float32))

    def loss2(a):
        return mx.sum(im2col_2d(a, (3, 3), stride=(1, 1), padding=(1, 1)) * v2)

    check_vjp(loss2, [x2], [0])

    x1 = mx.array(rng.normal(0, 1.0, size=(1, 6, 2)).astype(np.float32))
    v1 = mx.array(rng.normal(0, 1.0, size=(6, 6)).astype(np.float32))

    def loss1(a):
        return mx.sum(im2col_1d(a, kernel_size=3, stride=1, padding=1) * v1)

    check_vjp(loss1, [x1], [0])
