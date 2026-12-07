"""Tests for native C, ARM64 NEON, and Objective-C direct Metal runtime (_mlx_kans_c)."""

import mlx.core as mx
import numpy as np
import pytest

from mlx_kans import BSplineKANLayer, ChebyKANLayer, native
from mlx_kans.kernels import baked_lut_kan, bspline_basis


def test_metal_device_info():
    info = native.metal_device_info()
    assert "Apple" in info["device_name"]
    assert info["has_unified_memory"] is True
    assert info["simd_width"] == 32
    assert info["max_threads_per_threadgroup"] >= 256


def test_c_bspline_basis_matches_metal():
    rng = np.random.default_rng(1)
    B, Din, G, k = 16, 5, 6, 3
    x = rng.uniform(-1.1, 1.1, size=(B, Din)).astype(np.float32)
    h = 2.0 / G
    knots = np.linspace(-1.0 - k * h, 1.0 + k * h, G + 2 * k + 1, dtype=np.float32)
    grid = np.broadcast_to(knots[None, :], (Din, knots.size)).copy()

    b_cpu = native.bspline_basis_cpu(x, grid, G=G, k=k)
    b_gpu = bspline_basis(mx.array(x), mx.array(grid), k=k)
    mx.eval(b_gpu)
    np.testing.assert_allclose(b_cpu, np.asarray(b_gpu), rtol=1e-5, atol=1e-5)


def test_adaptive_grid_update_and_extend_preserves_function():
    layer = BSplineKANLayer(4, 5, grid_size=5, spline_order=3)
    x = mx.random.uniform(-0.8, 0.8, shape=(128, 4))
    y_before = layer(x)
    mx.eval(y_before)

    # 1. Adaptive grid update on same G
    layer.update_grid(x, grid_eps=0.1, margin=0.05)
    y_after_update = layer(x)
    mx.eval(y_after_update)
    np.testing.assert_allclose(np.asarray(y_after_update), np.asarray(y_before), rtol=5e-2, atol=5e-2)

    # 2. Coarse-to-fine grid extension G=5 -> G=12 should preserve function VERY accurately!
    layer.extend_grid(new_grid_size=12, x=x)
    assert layer.grid_size == 12
    assert layer.w_spl.shape == (4, 15, 5)
    y_after_ext = layer(x)
    mx.eval(y_after_ext)
    np.testing.assert_allclose(np.asarray(y_after_ext), np.asarray(y_after_update), rtol=1e-2, atol=1e-2)


def test_c_symbolic_regression_accuracy():
    x = np.linspace(-1.5, 1.5, 200, dtype=np.float32)

    # Test sin(2x + 0.3)
    y_sin = (1.7 * np.sin(2.0 * x + 0.3) - 0.4).astype(np.float32)
    fits = native.fit_symbolic_1d(x, y_sin, top_k=3)
    assert fits[0]["r2"] > 0.999

    # Test x^2
    y_sq = (2.5 * (x - 0.2) ** 2 + 1.0).astype(np.float32)
    fits_sq = native.fit_symbolic_1d(x, y_sq, top_k=3)
    assert fits_sq[0]["name"] == "x^2"
    assert fits_sq[0]["r2"] > 0.9999

    # Test exp
    y_exp = (0.8 * np.exp(1.2 * x) + 0.5).astype(np.float32)
    fits_exp = native.fit_symbolic_1d(x, y_exp, top_k=3)
    assert fits_exp[0]["r2"] > 0.999


def test_neon_edge_importance():
    rng = np.random.default_rng(2)
    y_edges = rng.normal(0, 1.0, size=(64, 8, 12)).astype(np.float32)
    l1, l2 = native.edge_importance(y_edges)
    np.testing.assert_allclose(l1, np.mean(np.abs(y_edges), axis=0), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(l2, np.sqrt(np.mean(y_edges ** 2, axis=0)), rtol=1e-5, atol=1e-5)


def test_direct_metal_runtime_matches_mlx():
    rng = np.random.default_rng(3)
    B, Din, Dout, G, k = 16, 8, 12, 5, 3
    layer = BSplineKANLayer(Din, Dout, grid_size=G, spline_order=k, base_activation="silu")
    x = mx.array(rng.uniform(-0.9, 0.9, size=(B, Din)).astype(np.float32))
    y_mlx = layer(x)
    mx.eval(y_mlx, layer.grid, layer.w_spl, layer.w_base, layer.bias)

    # Direct C/Metal runtime uses [D_out, D_in, K] and [D_out, D_in]
    w_spl_odk = np.transpose(np.asarray(layer.w_spl), (2, 0, 1))
    w_base_od = np.transpose(np.asarray(layer.w_base), (1, 0))
    y_direct = native.metal_bspline_forward(
        x, layer.grid, w_spl_odk, w_base_od, layer.bias, G=G, k=k, base_act="silu"
    )
    np.testing.assert_allclose(y_direct, np.asarray(y_mlx), rtol=1e-4, atol=1e-4)

    # Direct Metal Cheby forward
    cheby = ChebyKANLayer(Din, Dout, degree=5)
    yc_mlx = cheby(x)
    mx.eval(yc_mlx, cheby.w_poly, cheby.bias)
    c_odk = np.transpose(np.asarray(cheby.w_poly), (2, 0, 1))
    yc_direct = native.metal_cheby_forward(x, c_odk, cheby.bias, kind=1)
    np.testing.assert_allclose(yc_direct, np.asarray(yc_mlx), rtol=1e-4, atol=1e-4)

    # Direct Metal LUT forward & C CPU LUT eval
    baked = cheby.bake_lut(lut_size=128, x_range=(-2.5, 2.5))
    yl_mlx = baked(x)
    mx.eval(yl_mlx, baked.lut, baked.bias)
    lut_odl = np.transpose(np.asarray(baked.lut), (2, 0, 1))
    yl_cpu = native.lut_eval_cpu(x, lut_odl, baked.bias, -2.5, 2.5)
    yl_metal = native.metal_lut_forward(x, lut_odl, baked.bias, -2.5, 2.5)
    np.testing.assert_allclose(yl_cpu, np.asarray(yl_mlx), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(yl_metal, np.asarray(yl_mlx), rtol=1e-4, atol=1e-4)
