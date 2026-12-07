"""Numerical forward correctness tests for all mlx_kans Metal kernels vs fp64 NumPy."""

import math
import mlx.core as mx
import numpy as np
import pytest

from mlx_kans.kernels import (
    baked_lut_kan,
    bspline_basis,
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
from mlx_kans.layers import BSplineKANLayer, ChebyKANLayer


def np_silu(x):
    return x / (1.0 + np.exp(-x))


def np_bspline_basis(x, grid, k):
    """Pure fp64 Cox-de Boor reference implementation."""
    x64 = x.astype(np.float64)
    g64 = grid.astype(np.float64)
    B, Din = x64.shape
    M = g64.shape[1] - 1  # number of degree-0 intervals
    # Degree 0: [B, Din, M]
    # Standard right-inclusive endpoint at t[G+k]
    G = g64.shape[1] - 2 * k - 1
    vals = ((x64[:, :, None] >= g64[None, :, :-1]) & (x64[:, :, None] < g64[None, :, 1:])).astype(np.float64)
    # Right endpoint x == t[G+k] belongs to span G+k-1
    at_right = (x64 == g64[None, :, G + k])
    vals[:, :, G + k - 1] = np.where(at_right, 1.0, vals[:, :, G + k - 1])
    # Mask outside [t[k], t[G+k]]
    in_dom = (x64 >= g64[None, :, k]) & (x64 <= g64[None, :, G + k])
    vals = vals * in_dom[:, :, None]

    for deg in range(1, k + 1):
        num1 = x64[:, :, None] - g64[None, :, :-(deg + 1)]
        den1 = g64[None, :, deg:-1] - g64[None, :, :-(deg + 1)]
        num2 = g64[None, :, deg + 1:] - x64[:, :, None]
        den2 = g64[None, :, deg + 1:] - g64[None, :, 1:-deg]
        t1 = np.where(np.abs(den1) > 1e-12, num1 / np.where(np.abs(den1) > 1e-12, den1, 1.0), 0.0)
        t2 = np.where(np.abs(den2) > 1e-12, num2 / np.where(np.abs(den2) > 1e-12, den2, 1.0), 0.0)
        vals = t1 * vals[:, :, :-1] + t2 * vals[:, :, 1:]
    return vals


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("backend", ["fused", "gemm"])
@pytest.mark.parametrize("shape", [(1, 7, 11), (17, 13, 33), (32, 16, 64)])
def test_bspline_forward_exact(k, backend, shape):
    rng = np.random.default_rng(42 + k)
    B, Din, Dout = shape
    G = 6
    K = G + k
    x_np = rng.uniform(-1.3, 1.3, size=(B, Din)).astype(np.float32)
    # Non-uniform per-input knots!
    grid_np = np.zeros((Din, G + 2 * k + 1), dtype=np.float32)
    for d in range(Din):
        interior = np.sort(rng.uniform(-1.0, 1.0, size=(G + 1,))).astype(np.float32)
        interior = np.linspace(-1.0, 1.0, G + 1, dtype=np.float32) + rng.uniform(-0.04, 0.04, size=(G + 1,)).astype(np.float32)
        interior = np.sort(interior)
        h = (interior[-1] - interior[0]) / G
        left = interior[0] - np.arange(k, 0, -1, dtype=np.float32) * h
        right = interior[-1] + np.arange(1, k + 1, dtype=np.float32) * h
        grid_np[d] = np.concatenate([left, interior, right])

    ws_np = rng.normal(0, 0.2, size=(Din, K, Dout)).astype(np.float32)
    wb_np = rng.normal(0, 0.2, size=(Din, Dout)).astype(np.float32)
    b_np = rng.normal(0, 0.1, size=(Dout,)).astype(np.float32)

    basis_ref = np_bspline_basis(x_np, grid_np, k)
    y_ref = basis_ref.reshape(B, Din * K) @ ws_np.astype(np.float64).reshape(Din * K, Dout)
    y_ref += np_silu(x_np.astype(np.float64)) @ wb_np.astype(np.float64) + b_np.astype(np.float64)

    y_mlx = bspline_kan(
        mx.array(x_np), mx.array(grid_np), mx.array(ws_np), mx.array(wb_np), mx.array(b_np),
        k=k, base_act="silu", backend=backend,
    )
    mx.eval(y_mlx)
    np.testing.assert_allclose(np.asarray(y_mlx), y_ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_bspline_mixed_precision(dtype):
    rng = np.random.default_rng(7)
    B, Din, Dout, G, k = 16, 12, 24, 5, 3
    K = G + k
    x_np = rng.uniform(-0.9, 0.9, size=(B, Din)).astype(np.float32)
    knots = np.linspace(-1.0 - 3 * 0.4, 1.0 + 3 * 0.4, G + 2 * k + 1, dtype=np.float32)
    grid_np = np.broadcast_to(knots[None, :], (Din, knots.size)).copy()
    ws_np = rng.normal(0, 0.2, size=(Din, K, Dout)).astype(np.float32)
    wb_np = rng.normal(0, 0.2, size=(Din, Dout)).astype(np.float32)
    b_np = rng.normal(0, 0.1, size=(Dout,)).astype(np.float32)

    y32 = bspline_kan(mx.array(x_np), mx.array(grid_np), mx.array(ws_np), mx.array(wb_np), mx.array(b_np), k=k)
    y16 = bspline_kan(
        mx.array(x_np).astype(dtype), mx.array(grid_np),
        mx.array(ws_np).astype(dtype), mx.array(wb_np).astype(dtype), mx.array(b_np).astype(dtype), k=k
    )
    mx.eval(y32, y16)
    tol = 2e-2 if dtype == mx.bfloat16 else 5e-3
    np.testing.assert_allclose(np.asarray(y16.astype(mx.float32)), np.asarray(y32), rtol=tol, atol=tol)


@pytest.mark.parametrize("mode", ["gaussian", "rswaf"])
@pytest.mark.parametrize("per_in", [False, True])
@pytest.mark.parametrize("backend", ["fused", "gemm"])
def test_rbf_rswaf_forward(mode, per_in, backend):
    rng = np.random.default_rng(10)
    B, Din, Dout, G = 12, 9, 17, 7
    x_np = rng.normal(0, 1.0, size=(B, Din)).astype(np.float32)
    if per_in:
        c_np = rng.uniform(-2.0, 2.0, size=(Din, G)).astype(np.float32)
        s_np = rng.uniform(0.5, 2.0, size=(Din, G)).astype(np.float32)
        u = (x_np.astype(np.float64)[:, :, None] - c_np.astype(np.float64)[None, :, :]) * s_np.astype(np.float64)[None, :, :]
    else:
        c_np = np.linspace(-2.0, 2.0, G, dtype=np.float32)
        s_np = np.full((G,), 1.2, dtype=np.float32)
        u = (x_np.astype(np.float64)[:, :, None] - c_np.astype(np.float64)[None, None, :]) * s_np.astype(np.float64)[None, None, :]

    phi = np.exp(-(u ** 2)) if mode == "gaussian" else (1.0 - np.tanh(u) ** 2)
    wr_np = rng.normal(0, 0.2, size=(Din, G, Dout)).astype(np.float32)
    wb_np = rng.normal(0, 0.2, size=(Din, Dout)).astype(np.float32)
    b_np = rng.normal(0, 0.1, size=(Dout,)).astype(np.float32)

    y_ref = phi.reshape(B, Din * G) @ wr_np.astype(np.float64).reshape(Din * G, Dout)
    y_ref += np_silu(x_np.astype(np.float64)) @ wb_np.astype(np.float64) + b_np.astype(np.float64)

    y_mlx = rbf_kan(
        mx.array(x_np), mx.array(c_np), mx.array(s_np), mx.array(wr_np), mx.array(wb_np), mx.array(b_np),
        mode=mode, base_act="silu", backend=backend,
    )
    mx.eval(y_mlx)
    np.testing.assert_allclose(np.asarray(y_mlx), y_ref, rtol=1e-4, atol=1e-4)


def test_relukan_forward():
    rng = np.random.default_rng(11)
    B, Din, Dout, G, k = 15, 11, 19, 6, 3
    K = G + k
    x_np = rng.uniform(-1.5, 1.5, size=(B, Din)).astype(np.float32)
    wr_np = rng.normal(0, 0.2, size=(Din, K, Dout)).astype(np.float32)
    wb_np = rng.normal(0, 0.2, size=(Din, Dout)).astype(np.float32)
    b_np = rng.normal(0, 0.1, size=(Dout,)).astype(np.float32)

    lo, hi = -1.0, 1.0
    h = (hi - lo) / G
    W = (k + 1) * h
    norm_c = 16.0 / (W ** 4)
    idx = np.arange(K, dtype=np.float64)
    si = lo + (idx - k) * h
    ei = lo + (idx + 1) * h
    x64 = x_np.astype(np.float64)[:, :, None]
    p = np.maximum(0.0, ei[None, None, :] - x64) * np.maximum(0.0, x64 - si[None, None, :])
    R = norm_c * (p ** 2)
    y_ref = R.reshape(B, Din * K) @ wr_np.astype(np.float64).reshape(Din * K, Dout)
    y_ref += np_silu(x_np.astype(np.float64)) @ wb_np.astype(np.float64) + b_np.astype(np.float64)

    y_mlx = relu_kan(mx.array(x_np), mx.array(wr_np), mx.array(wb_np), mx.array(b_np), x_min=lo, x_max=hi, k=k, base_act="silu")
    mx.eval(y_mlx)
    np.testing.assert_allclose(np.asarray(y_mlx), y_ref, rtol=1e-4, atol=1e-4)


def np_poly_basis(x, degree, poly_type, alpha=0.5, beta=0.5, normalize=True):
    x64 = x.astype(np.float64)
    B, Din = x64.shape
    out = np.zeros((B, Din, degree + 1), dtype=np.float64)
    if poly_type in ("cheby1", "cheby2"):
        u = np.tanh(x64)
        out[:, :, 0] = 1.0
        out[:, :, 1] = 2.0 * u if poly_type == "cheby2" else u
        for n in range(2, degree + 1):
            out[:, :, n] = 2.0 * u * out[:, :, n - 1] - out[:, :, n - 2]
    elif poly_type in ("jacobi", "legendre"):
        if poly_type == "legendre":
            alpha = beta = 0.0
        u = np.tanh(x64)
        out[:, :, 0] = 1.0
        out[:, :, 1] = 0.5 * ((alpha - beta) + (alpha + beta + 2.0) * u)
        for n in range(2, degree + 1):
            ab = alpha + beta
            s = 2.0 * n + ab
            c0 = 2.0 * n * (n + ab) * (s - 2.0)
            c1 = (s - 1.0) * (alpha ** 2 - beta ** 2)
            c2 = (s - 2.0) * (s - 1.0) * s
            c3 = 2.0 * (n + alpha - 1.0) * (n + beta - 1.0) * s
            out[:, :, n] = ((c1 + c2 * u) * out[:, :, n - 1] - c3 * out[:, :, n - 2]) / c0
    elif poly_type in ("hermite_prob", "hermite_phys"):
        out[:, :, 0] = 1.0
        out[:, :, 1] = 2.0 * x64 if poly_type == "hermite_phys" else x64
        for n in range(2, degree + 1):
            if poly_type == "hermite_phys":
                out[:, :, n] = 2.0 * x64 * out[:, :, n - 1] - 2.0 * (n - 1) * out[:, :, n - 2]
            else:
                out[:, :, n] = x64 * out[:, :, n - 1] - (n - 1) * out[:, :, n - 2]
        if normalize:
            for n in range(1, degree + 1):
                denom = math.sqrt((2.0 ** n if poly_type == "hermite_phys" else 1.0) * math.factorial(n))
                out[:, :, n] /= denom
    elif poly_type == "laguerre":
        z = np.where(x64 > 20.0, x64, np.log1p(np.exp(np.minimum(x64, 20.0))))
        out[:, :, 0] = 1.0
        out[:, :, 1] = 1.0 + alpha - z
        for n in range(2, degree + 1):
            out[:, :, n] = ((2.0 * n - 1.0 + alpha - z) * out[:, :, n - 1] - (n - 1.0 + alpha) * out[:, :, n - 2]) / n
        if normalize:
            out *= np.exp(-0.5 * z)[:, :, None]
    elif poly_type == "bernstein":
        u = 1.0 / (1.0 + np.exp(-x64))
        for i in range(degree + 1):
            out[:, :, i] = math.comb(degree, i) * (u ** i) * ((1.0 - u) ** (degree - i))
    return out


@pytest.mark.parametrize(
    "poly_type",
    ["cheby1", "cheby2", "jacobi", "legendre", "hermite_prob", "hermite_phys", "laguerre", "bernstein"],
)
@pytest.mark.parametrize("backend", ["fused", "gemm"])
def test_polynomial_kans_forward(poly_type, backend):
    rng = np.random.default_rng(20)
    B, Din, Dout, deg = 10, 8, 15, 5
    K = deg + 1
    x_np = rng.uniform(-1.5, 1.5, size=(B, Din)).astype(np.float32)
    wp_np = rng.normal(0, 0.2, size=(Din, K, Dout)).astype(np.float32)
    b_np = rng.normal(0, 0.1, size=(Dout,)).astype(np.float32)

    basis_ref = np_poly_basis(x_np, deg, poly_type, alpha=0.5, beta=0.7, normalize=True)
    y_ref = basis_ref.reshape(B, Din * K) @ wp_np.astype(np.float64).reshape(Din * K, Dout) + b_np.astype(np.float64)

    y_mlx = poly_kan(
        mx.array(x_np), mx.array(wp_np), None, mx.array(b_np),
        poly_type=poly_type, alpha=0.5, beta=0.7, normalize=True, backend=backend,
    )
    mx.eval(y_mlx)
    np.testing.assert_allclose(np.asarray(y_mlx), y_ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("backend", ["fused", "gemm"])
def test_fourier_forward(backend):
    rng = np.random.default_rng(30)
    B, Din, Dout, G = 12, 9, 17, 6
    x_np = rng.uniform(-3.0, 3.0, size=(B, Din)).astype(np.float32)
    wf_np = rng.normal(0, 0.2, size=(Din, 2 * G, Dout)).astype(np.float32)
    b_np = rng.normal(0, 0.1, size=(Dout,)).astype(np.float32)

    k = np.arange(1, G + 1, dtype=np.float64)[None, None, :]
    ang = x_np.astype(np.float64)[:, :, None] * k
    basis = np.concatenate([np.cos(ang), np.sin(ang)], axis=-1)
    y_ref = basis.reshape(B, Din * 2 * G) @ wf_np.astype(np.float64).reshape(Din * 2 * G, Dout) + b_np.astype(np.float64)

    y_mlx = fourier_kan(mx.array(x_np), mx.array(wf_np), None, mx.array(b_np), backend=backend)
    mx.eval(y_mlx)
    np.testing.assert_allclose(np.asarray(y_mlx), y_ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("wavelet", ["mexican_hat", "morlet", "dog", "shannon"])
def test_wavkan_forward(wavelet):
    rng = np.random.default_rng(40)
    B, Din, Dout = 10, 7, 13
    x_np = rng.normal(0, 1.0, size=(B, Din)).astype(np.float32)
    ww_np = rng.normal(0, 0.3, size=(Din, Dout)).astype(np.float32)
    mu_np = rng.normal(0, 0.5, size=(Din, Dout)).astype(np.float32)
    sc_np = rng.uniform(0.5, 2.0, size=(Din, Dout)).astype(np.float32)
    wb_np = rng.normal(0, 0.2, size=(Din, Dout)).astype(np.float32)
    b_np = rng.normal(0, 0.1, size=(Dout,)).astype(np.float32)

    t = (x_np.astype(np.float64)[:, :, None] - mu_np.astype(np.float64)[None, :, :]) / sc_np.astype(np.float64)[None, :, :]
    if wavelet == "mexican_hat":
        psi = (1.0 - t ** 2) * np.exp(-0.5 * t ** 2)
    elif wavelet == "morlet":
        psi = np.cos(5.0 * t) * np.exp(-0.5 * t ** 2)
    elif wavelet == "dog":
        psi = -t * np.exp(-0.5 * t ** 2)
    else:
        u = 2.0 * np.pi * t
        psi = np.where(np.abs(u) < 1e-6, 1.0, np.sin(u) / np.where(np.abs(u) < 1e-6, 1.0, u))

    y_ref = np.sum(psi * ww_np.astype(np.float64)[None, :, :], axis=1)
    y_ref += np_silu(x_np.astype(np.float64)) @ wb_np.astype(np.float64) + b_np.astype(np.float64)

    y_mlx = wav_kan(
        mx.array(x_np), mx.array(ww_np), mx.array(mu_np), mx.array(sc_np),
        mx.array(wb_np), mx.array(b_np), wavelet=wavelet, base_act="silu",
    )
    mx.eval(y_mlx)
    np.testing.assert_allclose(np.asarray(y_mlx), y_ref, rtol=1e-4, atol=1e-4)


def test_rational_forward():
    rng = np.random.default_rng(50)
    B, D, G = 16, 24, 4
    x_np = rng.normal(0, 1.2, size=(B, D)).astype(np.float32)
    a_np = rng.normal(0, 0.3, size=(G, 6)).astype(np.float32)
    b_np = rng.normal(0, 0.2, size=(G, 4)).astype(np.float32)

    group_size = D // G
    y_ref = np.zeros((B, D), dtype=np.float64)
    for d in range(D):
        g = d // group_size
        xv = x_np[:, d].astype(np.float64)
        P = sum(a_np[g, i] * (xv ** i) for i in range(6))
        S = sum(b_np[g, j] * (xv ** (j + 1)) for j in range(4))
        y_ref[:, d] = P / (1.0 + np.abs(S))

    y_mlx = rational_activation(mx.array(x_np), mx.array(a_np), mx.array(b_np))
    mx.eval(y_mlx)
    np.testing.assert_allclose(np.asarray(y_mlx), y_ref, rtol=1e-4, atol=1e-4)


def test_im2col_2d_and_1d_forward():
    rng = np.random.default_rng(60)
    x2d = rng.normal(0, 1.0, size=(2, 6, 7, 3)).astype(np.float32)
    cols = im2col_2d(mx.array(x2d), (3, 3), stride=(2, 1), padding=(1, 1), dilation=(1, 1))
    mx.eval(cols)
    # Verify against NumPy
    xpad = np.pad(x2d, ((0, 0), (1, 1), (1, 1), (0, 0)))
    H_out, W_out = 3, 7
    ref = []
    for n in range(2):
        for oh in range(H_out):
            for ow in range(W_out):
                patch = xpad[n, oh * 2 : oh * 2 + 3, ow : ow + 3, :].reshape(-1)
                ref.append(patch)
    np.testing.assert_allclose(np.asarray(cols), np.stack(ref, axis=0), rtol=1e-5, atol=1e-5)

    x1d = rng.normal(0, 1.0, size=(2, 10, 4)).astype(np.float32)
    c1d = im2col_1d(mx.array(x1d), kernel_size=3, stride=2, padding=1, dilation=1)
    mx.eval(c1d)
    xp1 = np.pad(x1d, ((0, 0), (1, 1), (0, 0)))
    ref1 = [xp1[n, ol * 2 : ol * 2 + 3, :].reshape(-1) for n in range(2) for ol in range(5)]
    np.testing.assert_allclose(np.asarray(c1d), np.stack(ref1, axis=0), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_baked_lut_matches_trained_layer(interp):
    layer = ChebyKANLayer(6, 8, degree=5)
    baked = layer.bake_lut(lut_size=256, x_range=(-2.5, 2.5), interp=interp)
    x = mx.random.uniform(-2.0, 2.0, shape=(16, 6))
    y_exact = layer(x)
    y_lut = baked(x)
    mx.eval(y_exact, y_lut)
    tol = 5e-4 if interp == "cubic" else 2e-3
    np.testing.assert_allclose(np.asarray(y_lut), np.asarray(y_exact), rtol=tol, atol=tol)
