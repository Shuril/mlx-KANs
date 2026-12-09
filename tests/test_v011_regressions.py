"""Regression tests for v0.1.0 external audit findings and sibling fixes."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import pytest
from scipy import special

from mlx_kans import (
    BakedLUTKANLayer,
    KANLinear,
    RationalActivation,
    native,
)
from mlx_kans.kernels import _loader


# ---------------------------------------------------------------------------
# 1. MLX < 0.32 compatibility: fallback when compile_options is unsupported
# ---------------------------------------------------------------------------
def test_metal_kernel_loader_compile_options_fallback(monkeypatch):
    orig_mk = mx.fast.metal_kernel
    calls = []

    def fake_old_metal_kernel(*args, **kwargs):
        calls.append(set(kwargs.keys()))
        if "compile_options" in kwargs:
            raise TypeError("metal_kernel() got an unexpected keyword argument 'compile_options'")
        return orig_mk(*args, **kwargs)

    monkeypatch.setattr(mx.fast, "metal_kernel", fake_old_metal_kernel)
    monkeypatch.setattr(_loader, "_SUPPORTS_COMPILE_OPTIONS", None)
    _loader.get_metal_kernel.cache_clear()
    try:
        kern = _loader.get_metal_kernel(
            "bspline.metal", "bspline_basis_fwd", ("x", "grid"), ("basis",)
        )
        assert kern is not None
        assert _loader._SUPPORTS_COMPILE_OPTIONS is False
        assert "compile_options" in calls[0]
        assert "compile_options" not in calls[1]
        # Second distinct kernel skips compile_options immediately without raising
        kern2 = _loader.get_metal_kernel(
            "bspline.metal", "bspline_basis_bwd_dx", ("x", "grid", "dbasis"), ("dx",)
        )
        assert kern2 is not None
        assert "compile_options" not in calls[2]
    finally:
        _loader.get_metal_kernel.cache_clear()
        monkeypatch.setattr(_loader, "_SUPPORTS_COMPILE_OPTIONS", None)


# ---------------------------------------------------------------------------
# 2. Symbolic regression R^2 scale invariance and constant-target handling
# ---------------------------------------------------------------------------
def _eval_symbolic_fit(fit: dict, x: np.ndarray) -> np.ndarray:
    xd = x.astype(np.float64)
    u = fit["b"] * xd + fit["c"]
    name = fit["name"]
    if name == "x":
        f = u
    elif name == "x^2":
        f = u ** 2
    elif name == "x^3":
        f = u ** 3
    elif name == "sin":
        f = np.sin(u)
    else:
        raise AssertionError(f"Unexpected best symbolic candidate: {name}")
    return fit["a"] * f + fit["d"]


@pytest.mark.parametrize("amp", [1.0, 1e-8, 1e-15])
def test_symbolic_fit_scale_invariance(amp):
    x = np.linspace(-1.0, 1.0, 101, dtype=np.float32)
    y = (amp * (x.astype(np.float64) ** 2)).astype(np.float32)
    fit = native.fit_symbolic_1d(x, y, top_k=1)[0]
    assert fit["name"] == "x^2", f"amp={amp}: got {fit}"
    pred = _eval_symbolic_fit(fit, x)
    yd = y.astype(np.float64)
    true_r2 = 1.0 - np.sum((yd - pred) ** 2) / np.sum((yd - yd.mean()) ** 2)
    assert abs(fit["r2"] - true_r2) < 1e-6
    assert true_r2 > 0.9999


def test_symbolic_fit_exact_constant_target():
    x = np.linspace(-1.0, 1.0, 101, dtype=np.float32)
    for c in (0.0, 5.0, 1e-12):
        y = np.full(101, c, dtype=np.float32)
        fit = native.fit_symbolic_1d(x, y, top_k=1)[0]
        assert fit["r2"] == 1.0
        assert abs(fit["d"] - c) <= 1e-6 * max(1.0, abs(c))


def test_symbolic_fit_narrow_x_domain():
    x = np.linspace(-1e-13, 1e-13, 101, dtype=np.float32)
    y = ((x.astype(np.float64) / 1e-13) ** 2).astype(np.float32)
    fit = native.fit_symbolic_1d(x, y, top_k=1)[0]
    assert fit["name"] == "x^2"
    assert fit["r2"] > 0.999


# ---------------------------------------------------------------------------
# 3. Gegenbauer basis matches scipy.special.eval_gegenbauer across backends
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("lam", [0.5, 1.0, 2.5])
def test_gegenbauer_matches_scipy_amx_metal_lut_and_grad(lam):
    deg = 6
    xs = np.array([[-2.0], [-0.8], [-0.2], [0.0], [0.3], [0.7], [1.5]], dtype=np.float32)
    u = np.tanh(xs.astype(np.float64)).ravel()
    ref = np.stack([special.eval_gegenbauer(n, lam, u) for n in range(deg + 1)], axis=1)
    eye = mx.array(np.eye(deg + 1, dtype=np.float32)[None, :, :])

    m_amx = KANLinear(1, deg + 1, "gegenbauer", degree=deg, lam=lam, use_bias=False, backend="amx")
    m_fused = KANLinear(1, deg + 1, "gegenbauer", degree=deg, lam=lam, use_bias=False, backend="metal")
    m_amx.w_poly = eye
    m_fused.w_poly = eye

    out_amx = m_amx(xs)
    out_gpu = m_fused(mx.array(xs))
    mx.eval(out_gpu)
    np.testing.assert_allclose(out_amx, ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(out_gpu), ref, rtol=1e-4, atol=1e-4)

    # Baked LUT matches exact Gegenbauer
    lut_layer = m_fused.bake_lut(x_range=(-2.0, 2.0), lut_size=257, interp="cubic")
    out_lut = lut_layer(mx.array(xs))
    mx.eval(out_lut)
    np.testing.assert_allclose(np.asarray(out_lut), ref, rtol=2e-3, atol=2e-3)

    # Analytical VJP wrt x matches central finite differences
    x_pt = mx.array([[0.35]], dtype=mx.float32)
    w_rand = mx.array(np.linspace(0.1, 0.7, deg + 1, dtype=np.float32).reshape(1, deg + 1, 1))
    m_grad = KANLinear(1, 1, "gegenbauer", degree=deg, lam=lam, use_bias=False, backend="metal")
    m_grad.w_poly = w_rand

    def f(x_in):
        return mx.sum(m_grad(x_in))

    dx = mx.grad(f)(x_pt)
    eps = 1e-3
    num_dx = (f(x_pt + eps) - f(x_pt - eps)) / (2.0 * eps)
    mx.eval(dx, num_dx)
    np.testing.assert_allclose(np.asarray(dx), np.asarray(num_dx), rtol=2e-3, atol=2e-3)


def test_gegenbauer_lam_1_degree_1_exact():
    m = KANLinear(1, 1, "gegenbauer", degree=1, lam=1.0, use_bias=False, backend="amx")
    m.w_poly = mx.array([[[0.0], [1.0]]], dtype=mx.float32)
    val = m(np.array([[np.arctanh(0.5)]], dtype=np.float32))
    np.testing.assert_allclose(val, [[1.0]], rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. RationalActivation init validation and non-zero db gradient on GPU
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("init", ["gelu", "relu", "silu", "swish"])
def test_rational_non_default_degrees_reject_preset_init(init):
    with pytest.raises(ValueError, match="requires \\(m_degree, n_degree\\) == \\(5, 4\\)"):
        RationalActivation(1, 3, 2, init=init)


def test_rational_default_degrees_distinct_inits():
    x = mx.linspace(-3.0, 3.0, 61).reshape(61, 1)
    curves = {}
    for init in ("gelu", "relu", "silu", "identity"):
        act = RationalActivation(1, 5, 4, init=init)
        y = act(x)
        mx.eval(y)
        curves[init] = np.asarray(y)
    assert np.max(np.abs(curves["gelu"] - curves["relu"])) > 0.05
    assert np.max(np.abs(curves["gelu"] - curves["identity"])) > 0.5
    assert np.max(np.abs(curves["relu"] - curves["identity"])) > 0.5


@pytest.mark.parametrize("degrees", [(5, 4), (3, 2)])
def test_rational_identity_init_trains_denominator_on_gpu(degrees):
    m_deg, n_deg = degrees
    act = RationalActivation(1, m_deg, n_deg, init="identity")
    x = mx.linspace(-2.5, 2.5, 64).reshape(64, 1)
    target = mx.sin(x)

    def loss_fn(model):
        return mx.mean((model(x) - target) ** 2)

    loss0, grads0 = nn.value_and_grad(act, loss_fn)(act)
    mx.eval(loss0, grads0)
    db_norm = float(mx.sqrt(mx.sum(grads0["b"] ** 2)).item())
    assert db_norm > 1e-4, f"Denominator gradient vanished for {degrees}: db={grads0['b']}"

    opt = optim.Adam(learning_rate=5e-2)
    for _ in range(15):
        loss, grads = nn.value_and_grad(act, loss_fn)(act)
        opt.update(act, grads)
        mx.eval(act.parameters(), opt.state, loss)

    b_norm = float(mx.sqrt(mx.sum(act.b ** 2)).item())
    assert b_norm > 1e-3, "Denominator parameters b did not move during Adam training"
    assert float(loss.item()) < float(loss0.item())


# ---------------------------------------------------------------------------
# 5. edge_importance accuracy at extreme scales (NEON + scalar tail + tiling)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("val", [0.0, 1e-25, 1e20, 1e38, -3.5])
@pytest.mark.parametrize("shape", [(4, 1, 5), (8, 12, 25)])
def test_edge_importance_no_underflow_or_overflow(val, shape):
    values = np.full(shape, val, dtype=np.float32)
    l1, rms = native.edge_importance(values)
    expected = abs(float(val))
    np.testing.assert_allclose(l1, expected, rtol=1e-6, atol=0.0)
    np.testing.assert_allclose(rms, expected, rtol=1e-6, atol=0.0)


# ---------------------------------------------------------------------------
# 6. LUT interpolation does not overflow on extreme values [-3e38, 3e38]
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("pair", [(-3e38, 3e38), (3e38, -3e38)])
def test_lut_extreme_values_cpu_metal_and_baked(pair):
    v0, v1 = pair
    pts = np.array([[-1.0], [0.0], [1.0]], dtype=np.float32)
    expected = np.array([v0, 0.0, v1], dtype=np.float32)

    lut_c = np.array([[[v0, v1]]], dtype=np.float32)  # [D_out=1, D_in=1, L=2]
    out_cpu = native.lut_eval_cpu(pts, lut_c, None, -1.0, 1.0).ravel()
    out_mtl = native.metal_lut_forward(pts, lut_c, None, -1.0, 1.0).ravel()
    np.testing.assert_allclose(out_cpu, expected, rtol=1e-6)
    np.testing.assert_allclose(out_mtl, expected, rtol=1e-6)

    for d_out in (1, 4):
        lut_b = mx.array(
            np.broadcast_to(np.array([[[v0], [v1]]], dtype=np.float32), (1, 2, d_out)).copy()
        )
        for interp in ("linear", "cubic"):
            for be in ("metal", "amx"):
                bl = BakedLUTKANLayer(lut_b, bias=None, x_min=-1.0, x_max=1.0, interp=interp, backend=be)
                out = bl(pts if be == "amx" else mx.array(pts))
                if isinstance(out, mx.array):
                    mx.eval(out)
                    out = np.asarray(out)
                for c in range(d_out):
                    np.testing.assert_allclose(out[:, c], expected, rtol=1e-6)


# ---------------------------------------------------------------------------
# 7. B-spline scale invariance on narrow grids and repeated knots
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scale", [1.0, 1e-13, 1e-30])
def test_bspline_narrow_grid_partition_of_unity_and_deriv(scale):
    m_amx = KANLinear(
        1, 1, "bspline", grid_size=4, spline_order=3,
        grid_range=(-scale, scale), base_activation=None, use_bias=False, backend="amx",
    )
    m_gpu = KANLinear(
        1, 1, "bspline", grid_size=4, spline_order=3,
        grid_range=(-scale, scale), base_activation=None, use_bias=False, backend="metal",
    )
    m_amx.w_spl = mx.ones_like(m_amx.w_spl)
    m_gpu.w_spl = mx.ones_like(m_gpu.w_spl)

    x_zero = np.zeros((1, 1), dtype=np.float32)
    out_amx = m_amx(x_zero)
    out_gpu = m_gpu(mx.array(x_zero))
    mx.eval(out_gpu)
    np.testing.assert_allclose(out_amx, [[1.0]], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(out_gpu), [[1.0]], rtol=1e-5, atol=1e-5)

    # Also check native C bspline_basis_cpu
    basis = native.bspline_basis_cpu(x_zero, np.asarray(m_amx.grid), 4, 3)
    np.testing.assert_allclose(np.sum(basis), 1.0, rtol=1e-5, atol=1e-5)

    # Check inverse derivative scaling on narrow grid (non-constant weights)
    if scale >= 1e-13:
        w = mx.array(np.arange(1, 8, dtype=np.float32).reshape(1, 7, 1))
        m_gpu.w_spl = w
        x_pt = mx.array([[0.25 * scale]], dtype=mx.float32)
        dx = mx.grad(lambda z: mx.sum(m_gpu(z)))(x_pt)
        mx.eval(dx)
        assert np.isfinite(float(dx.item()))
        assert abs(float(dx.item())) > 0.0


def test_bspline_repeated_knots_do_not_produce_nan():
    # Clamped cubic knot vector with repeated boundary knots
    grid = np.array([[0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0]], dtype=np.float32)
    x = np.array([[0.0], [0.25], [0.5], [0.75], [1.0]], dtype=np.float32)
    basis = native.bspline_basis_cpu(x, grid, 2, 3)
    assert np.all(np.isfinite(basis))
    np.testing.assert_allclose(np.sum(basis, axis=-1), 1.0, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 8. fit_bspline_coeffs honors ridge_lambda=0.0 on full-rank problems
# ---------------------------------------------------------------------------
def test_fit_bspline_coeffs_zero_ridge_exact_and_singular_backoff():
    x = np.array([[0.0], [0.001]], dtype=np.float32)
    grid = np.array([[-1.0, 0.0, 1.0, 2.0]], dtype=np.float32)
    w0 = native.fit_bspline_coeffs(x, x[..., None], grid, 1, 1, 0.0)
    w0_np = np.asarray(w0).ravel()
    # Exact least-squares solution for y = x on [0, 1] linear B-spline is [0.0, 1.0]
    np.testing.assert_allclose(w0_np, [0.0, 1.0], atol=1e-6)

    # Rank-deficient case (duplicate x points) still succeeds via backoff without NaN
    x_sing = np.array([[0.5], [0.5]], dtype=np.float32)
    y_sing = np.array([[[1.0]], [[1.0]]], dtype=np.float32)
    w_sing = native.fit_bspline_coeffs(x_sing, y_sing, grid, 1, 1, 0.0)
    assert np.all(np.isfinite(np.asarray(w_sing)))
