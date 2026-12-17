"""Regression and verification tests for v0.1.2 bug fixes and Metal vec4 optimizations."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

import mlx_kans as mk


def _fd_grad(fn, x: mx.array, eps: float = 1e-3) -> np.ndarray:
    x_np = np.asarray(x, dtype=np.float64)
    g = np.zeros_like(x_np)
    for idx in np.ndindex(x_np.shape):
        xp = x_np.copy()
        xp[idx] += eps
        xm = x_np.copy()
        xm[idx] -= eps
        fp = float(fn(mx.array(xp, dtype=mx.float32)).item())
        fm = float(fn(mx.array(xm, dtype=mx.float32)).item())
        g[idx] = (fp - fm) / (2.0 * eps)
    return g


@pytest.mark.parametrize("variant", ["fast", "faster"])
@pytest.mark.parametrize("num_grids", [1, 3, 4, 8, 12])
@pytest.mark.parametrize("per_input_grid", [False, True])
@pytest.mark.parametrize("base_act", [None, "silu"])
def test_rbf_vec4_and_scalar_parity_and_nan(variant, num_grids, per_input_grid, base_act):
    mx.random.seed(11)
    layer = mk.KANLinear(
        6, 8, variant=variant, num_grids=num_grids,
        per_input_grid=per_input_grid, learn_grid=True, base_activation=base_act,
    )
    x = mx.random.normal((5, 6)) * 0.8
    y_m = layer(x)
    y_a = layer.forward_amx(x)
    mx.eval(y_m)
    np.testing.assert_allclose(np.asarray(y_m), y_a, atol=1e-4, rtol=1e-4)

    # Analytical dx vs finite difference
    w_out = mx.arange(1, 9, dtype=mx.float32) * 0.1
    fn = lambda z: mx.sum(layer(z) * w_out)
    dx_ana = mx.grad(fn)(x)
    mx.eval(dx_ana)
    dx_num = _fd_grad(fn, x)
    np.testing.assert_allclose(np.asarray(dx_ana), dx_num, atol=2e-2, rtol=2e-2)

    # NaN propagation must survive vec4 path (metal::min(NaN, 88) trap)
    x_nan_np = np.asarray(x).copy()
    x_nan_np[0, 2] = np.nan
    y_nan = layer(mx.array(x_nan_np))
    mx.eval(y_nan)
    assert np.all(np.isnan(np.asarray(y_nan)[0]))
    assert np.all(np.isfinite(np.asarray(y_nan)[1:]))


@pytest.mark.parametrize("grid_size", [1, 3, 4, 8, 12])
@pytest.mark.parametrize("base_act", [None, "silu"])
def test_fourier_vec4_and_scalar_parity(grid_size, base_act):
    mx.random.seed(22)
    layer = mk.FourierKANLayer(6, 8, grid_size=grid_size, base_activation=base_act)
    x = mx.random.normal((5, 6)) * 0.6
    y_m = layer(x)
    y_a = layer.forward_amx(x)
    mx.eval(y_m)
    np.testing.assert_allclose(np.asarray(y_m), y_a, atol=1e-4, rtol=1e-4)

    w_out = mx.arange(1, 9, dtype=mx.float32) * 0.1
    fn = lambda z: mx.sum(layer(z) * w_out)
    dx_ana = mx.grad(fn)(x)
    mx.eval(dx_ana)
    dx_num = _fd_grad(fn, x)
    np.testing.assert_allclose(np.asarray(dx_ana), dx_num, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("grid_size,k", [(4, 3), (5, 3), (9, 3)])
@pytest.mark.parametrize("variant", ["bspline", "relu"])
def test_bspline_and_relukan_vec4_zeroing_parity(grid_size, k, variant):
    mx.random.seed(33)
    kw = {"grid_size": grid_size, "spline_order": k} if variant == "bspline" else {"grid_size": grid_size, "k": k}
    layer = mk.KANLinear(6, 8, variant=variant, **kw)
    # Include in-range and out-of-range inputs to exercise both branches
    x = mx.array(np.linspace(-2.5, 2.5, 30, dtype=np.float32).reshape(5, 6))
    y_m = layer(x)
    y_a = layer.forward_amx(x)
    mx.eval(y_m)
    np.testing.assert_allclose(np.asarray(y_m), y_a, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("wavelet", ["mexican_hat", "morlet", "dog", "shannon"])
@pytest.mark.parametrize("d_out", [3, 4, 7, 8])
def test_wavkan_bwd_params_vec4_and_unaligned(wavelet, d_out):
    mx.random.seed(44)
    layer = mk.WavKANLayer(4, d_out, wavelet=wavelet, base_activation="silu")
    x = mx.random.normal((5, 4)) * 0.6
    y_m = layer(x)
    y_a = layer.forward_amx(x)
    mx.eval(y_m)
    np.testing.assert_allclose(np.asarray(y_m), y_a, atol=1e-4, rtol=1e-4)

    def loss_fn(w_wav, mu, scale):
        return mx.sum(mk.kernels.wav_kan(x, w_wav, mu, scale, layer.w_base, layer.bias, wavelet=wavelet))

    gw, gm, gs = mx.grad(loss_fn, argnums=(0, 1, 2))(layer.w_wav, layer.mu, layer.scale)
    mx.eval(gw, gm, gs)
    np.testing.assert_allclose(np.asarray(gw), _fd_grad(lambda z: loss_fn(z, layer.mu, layer.scale), layer.w_wav), atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(np.asarray(gm), _fd_grad(lambda z: loss_fn(layer.w_wav, z, layer.scale), layer.mu), atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(np.asarray(gs), _fd_grad(lambda z: loss_fn(layer.w_wav, layer.mu, z), layer.scale), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("k", [8, 12])
def test_native_metal_bspline_high_order(k):
    mx.random.seed(55)
    G = 4
    layer = mk.BSplineKANLayer(4, 3, grid_size=G, spline_order=k, base_activation="silu")
    x = mx.random.normal((5, 4)) * 0.5
    y_mlx = layer(x)
    mx.eval(y_mlx, layer.grid, layer.w_spl, layer.w_base, layer.bias)
    w_spl_odk = np.ascontiguousarray(np.transpose(np.asarray(layer.w_spl), (2, 0, 1)))
    w_base_od = np.ascontiguousarray(np.transpose(np.asarray(layer.w_base), (1, 0)))
    y_metal = mk.native.metal_bspline_forward(
        x, layer.grid, w_spl_odk, w_base_od, layer.bias, G=G, k=k, base_act="silu"
    )
    np.testing.assert_allclose(y_metal, np.asarray(y_mlx), atol=1e-4, rtol=1e-4)


def test_validation_fixes():
    # Gegenbauer invalid lam in native.amx_poly_forward
    with pytest.raises(ValueError, match="Gegenbauer"):
        mk.native.amx_poly_forward(
            np.ones((2, 4), np.float32),
            np.ones((4, 4, 2), np.float32),
            None,
            None,
            poly_type="gegenbauer",
            alpha=-0.5,
        )

    # Empty batch errors in update_grid, extend_grid, edge_scores
    layer = mk.BSplineKANLayer(4, 3, grid_size=4, spline_order=3)
    empty = mx.zeros((0, 4), dtype=mx.float32)
    with pytest.raises(ValueError, match="at least 1 sample"):
        layer.update_grid(empty)
    with pytest.raises(ValueError, match="at least 1 sample"):
        layer.extend_grid(8, x=empty)
    with pytest.raises(ValueError, match="at least 1 sample"):
        layer.edge_scores(empty)
    with pytest.raises(ValueError, match="int"):
        layer.extend_grid(8.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="int"):
        layer.extend_grid(True)
    with pytest.raises(ValueError, match="ridge_lambda"):
        layer.update_grid(mx.ones((4, 4)), ridge_lambda=-1.0)

    # BakedKAN mismatched consecutive layer widths
    l0 = mk.BakedLUTKANLayer(mx.zeros((4, 8, 6)))
    l1 = mk.BakedLUTKANLayer(mx.zeros((5, 8, 2)))
    with pytest.raises(ValueError, match="out_features"):
        mk.BakedKAN([l0, l1], [None, None])


def test_integer_inputs_across_modules():
    x2 = mx.ones((2, 8), dtype=mx.int32)
    x3 = mx.ones((2, 3, 8), dtype=mx.int32)
    x4 = mx.ones((2, 5, 5, 2), dtype=mx.int32)

    y_kan = mk.KAN([8, 8, 4], norm="layernorm")(x2)
    y_kat = mk.KATBlock(8, num_heads=2)(x3)
    y_c2 = mk.KANConv2d(2, 4, 3)(x4)
    y_c1 = mk.KANConv1d(2, 4, 3)(mx.ones((2, 6, 2), dtype=mx.int32))
    y_gru, h_gru = mk.KANGRU(8, 4)(x3)
    baked = mk.KAN([8, 4], variant="fast").compile_for_inference(lut_size=32)
    y_bk = baked(x2)

    mx.eval(y_kan, y_kat, y_c2, y_c1, y_gru, h_gru, y_bk)
    for arr in (y_kan, y_kat, y_c2, y_c1, y_gru, h_gru, y_bk):
        assert mx.issubdtype(arr.dtype, mx.floating)
        assert bool(mx.all(mx.isfinite(arr)).item())


@pytest.mark.parametrize("base_act", [None, "silu", "gelu", "tanh", "relu", "identity"])
def test_relukan_eval_edges_inf_nan_parity(base_act):
    mx.random.seed(123)
    layer = mk.ReLUKANLayer(3, 4, grid_size=5, k=3, base_activation=base_act, use_bias=False)
    x_ext = mx.array(
        [
            [float("inf"), 0.2, -0.3],
            [float("-inf"), 0.2, -0.3],
            [1e38, -1e38, 0.5],
            [float("nan"), 0.2, -0.3],
        ],
        dtype=mx.float32,
    )
    y_call = layer(x_ext)
    y_amx = layer.forward_amx(x_ext)
    y_eb = mx.sum(layer.eval_edges_batch(x_ext), axis=-1)
    mx.eval(y_call, y_eb)
    yc, ye = np.asarray(y_call), np.asarray(y_eb)
    for r in range(x_ext.shape[0]):
        assert np.isnan(yc[r]).any() == np.isnan(y_amx[r]).any() == np.isnan(ye[r]).any()
        assert np.isinf(yc[r]).any() == np.isinf(y_amx[r]).any() == np.isinf(ye[r]).any()
        if np.all(np.isfinite(yc[r])):
            np.testing.assert_allclose(ye[r], yc[r], atol=1e-4, rtol=1e-4)

    t_ext = mx.array([float("inf"), float("-inf"), 1e38, -1e38, float("nan"), 0.0], dtype=mx.float32)
    eg = layer.eval_edge_grid(t_ext)
    mx.eval(eg)
    eg_np = np.asarray(eg)
    if base_act is None:
        assert np.all(eg_np[:, :4, :] == 0.0)
        assert np.all(np.isnan(eg_np[:, 4, :]))
        assert np.all(np.isfinite(eg_np[:, 5, :]))


@pytest.mark.parametrize("norm", [None, "layernorm", "rmsnorm"])
def test_kan_grid_update_and_extend_integer_inputs(norm):
    mx.random.seed(7)
    model = mk.KAN([4, 4, 3], variant="bspline", grid_size=4, norm=norm, residual=True)
    x_int = mx.array(np.arange(64, dtype=np.int32).reshape(16, 4))
    model.update_grid(x_int)
    model.extend_grid(8, x=x_int)
    y = model(x_int)
    mx.eval(y)
    assert y.shape == (16, 3)
    assert bool(mx.all(mx.isfinite(y)).item())
