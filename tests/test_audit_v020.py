"""Regression tests for v0.2.0 audit fixes."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn

import mlx_kans as mk
from mlx_kans.kernels.functional import ACT_MAP, _apply_base_act_mlx


def test_relu_base_act_vjp_at_infinities_and_nan():
    """ReLU base activation VJP must return 0 at -inf, 1 at +inf, and NaN at NaN."""
    x = mx.array([-float("inf"), -2.0, 0.0, 2.0, float("inf"), float("nan")], dtype=mx.float32)
    gx = mx.grad(lambda inp: mx.sum(_apply_base_act_mlx(inp, ACT_MAP["relu"])))(x)
    mx.eval(gx)
    g_np = np.asarray(gx)
    assert g_np[0] == 0.0
    assert g_np[1] == 0.0
    assert g_np[2] == 0.0
    assert g_np[3] == 1.0
    assert g_np[4] == 1.0
    assert np.isnan(g_np[5])


@pytest.mark.parametrize("variant", ["fast", "relu", "cheby1", "fourier"])
def test_fused_relu_base_act_bwd_at_infinities(variant: str):
    """Fused backends with base_activation='relu' must not produce NaN dx at ±inf."""
    layer = mk.KANLinear(2, 3, variant=variant, base_activation="relu", backend="fused")
    if variant == "fast":
        layer.w_rbf = mx.zeros_like(layer.w_rbf)
    elif variant == "relu":
        layer.w_relu = mx.zeros_like(layer.w_relu)
    elif variant == "cheby1":
        layer.w_poly = mx.zeros_like(layer.w_poly)
    elif variant == "fourier":
        layer.w_fourier = mx.zeros_like(layer.w_fourier)

    x = mx.array([[-float("inf"), float("inf")]], dtype=mx.float32)
    gx = mx.grad(lambda inp: mx.sum(layer(inp)))(x)
    mx.eval(gx)
    g_np = np.asarray(gx)
    # Fourier sin/cos(±inf) is NaN in the basis branch; others must be finite
    if variant != "fourier":
        assert np.all(np.isfinite(g_np)), f"{variant} fused relu bwd gave non-finite dx at ±inf: {g_np}"


def test_poly_overflow_params_rejected():
    """Jacobi, Gegenbauer, and Laguerre reject float32-overflowing shape parameters."""
    with pytest.raises(ValueError):
        mk.JacobiKANLayer(4, 4, degree=3, alpha=2e38, beta=2e38)
    with pytest.raises(ValueError):
        mk.GegenbauerKANLayer(4, 4, degree=3, lam=2e38)
    with pytest.raises(ValueError):
        mk.LaguerreKANLayer(4, 4, degree=3, alpha=1e39)

    w = np.ones((4, 4, 4), dtype=np.float32)
    x = np.ones((2, 4), dtype=np.float32)
    with pytest.raises(ValueError):
        mk.native.amx_poly_forward(x, w, None, None, poly_type="jacobi", alpha=2e38, beta=2e38)
    with pytest.raises(ValueError):
        mk.native.amx_poly_forward(x, w, None, None, poly_type="gegenbauer", alpha=2e38)
    with pytest.raises(ValueError):
        mk.native.amx_poly_forward(x, w, None, None, poly_type="laguerre", alpha=1e39)


def test_update_and_extend_grid_upfront_validation():
    """update_grid and extend_grid validate grid_eps, margin, ridge_lambda, and x upfront."""
    bs = mk.BSplineKANLayer(4, 3, grid_size=5)
    x = mx.ones((4, 4), dtype=mx.float32)
    for bad_kw in [{"grid_eps": -0.1}, {"grid_eps": 1.5}, {"margin": -0.1}, {"ridge_lambda": -1.0}]:
        with pytest.raises(ValueError):
            bs.update_grid(x, **bad_kw)
        with pytest.raises(ValueError):
            bs.extend_grid(10, x=None, **bad_kw)

    m_fast = mk.KAN([4, 3], variant="fast")
    for bad_kw in [{"grid_eps": -0.1}, {"grid_eps": 1.5}, {"margin": -0.1}, {"ridge_lambda": -1.0}]:
        with pytest.raises(ValueError):
            m_fast.update_grid(x, **bad_kw)
        with pytest.raises(ValueError):
            m_fast.extend_grid(10, **bad_kw)
    with pytest.raises(ValueError):
        m_fast.update_grid(mx.zeros((0, 4), dtype=mx.float32))
    with pytest.raises(ValueError):
        m_fast.update_grid(mx.ones((4, 5), dtype=mx.float32))


def test_katffn_amx_numpy_consistent_return_type():
    """KATFFN always returns mx.array consistently across train/eval and dropout settings."""
    x_np = np.random.default_rng(0).standard_normal((2, 4, 8)).astype(np.float32)
    for drop in (0.0, 0.1):
        ffn = mk.KATFFN(8, 16, dropout=drop, backend="amx")
        y_train = ffn(x_np)
        ffn.eval()
        y_eval = ffn(x_np)
        assert isinstance(y_train, mx.array)
        assert isinstance(y_eval, mx.array)
        assert y_train.shape == (2, 4, 8)
        assert y_eval.shape == (2, 4, 8)


def test_bool_rejected_for_integer_hyperparameters():
    """Boolean values must not be silently coerced to 0/1 for integer hyperparameters."""
    cases = [
        lambda: mk.BSplineKANLayer(True, 4),
        lambda: mk.BSplineKANLayer(4, 4, grid_size=True),
        lambda: mk.BSplineKANLayer(4, 4, spline_order=True),
        lambda: mk.FastKANLayer(4, 4, num_grids=True),
        lambda: mk.ReLUKANLayer(4, 4, grid_size=True),
        lambda: mk.ReLUKANLayer(4, 4, k=True),
        lambda: mk.ChebyKANLayer(4, 4, degree=True),
        lambda: mk.ChebyKANLayer(4, 4, kind=True),
        lambda: mk.FourierKANLayer(4, 4, grid_size=True),
        lambda: mk.GRKANLayer(4, 4, num_groups=True),
        lambda: mk.RationalActivation(num_groups=2, m_degree=True, n_degree=4, init="identity"),
        lambda: mk.MultKANLayer(4, True, 2),
        lambda: mk.KAN([True, 4]),
        lambda: mk.KATFFN(True),
        lambda: mk.KANAttention(4, num_heads=True),
        lambda: mk.KATBlock(4, num_heads=True),
        lambda: mk.KANGRUCell(True, 4),
    ]
    for fn in cases:
        with pytest.raises(ValueError):
            fn()


def test_relukan_extreme_grid_range_metal_amx_parity():
    """ReLU-KAN handles extreme float32 grid_range without overflow or Metal/AMX divergence."""
    mx.random.seed(0)
    # Previously AMX overflowed unnormalized si/ei to ±inf/NaN here
    rl1 = mk.ReLUKANLayer(2, 3, grid_size=16, k=3, grid_range=(-1.6e38, 1.6e38), base_activation=None, use_bias=False)
    x1 = mx.array([[-1.5e38, -1.0e38], [0.0, 1.5e38], [0.5e38, -0.5e38]], dtype=mx.float32)
    y_metal1 = np.asarray(rl1(x1))
    y_amx1 = rl1.forward_amx(np.asarray(x1))
    y_amx1_b1 = rl1.forward_amx(np.asarray(x1[:1]))
    y_edges1 = np.asarray(mx.sum(rl1.eval_edges_batch(x1), axis=-1))
    assert np.all(np.isfinite(y_metal1))
    assert np.all(np.isfinite(y_amx1))
    assert np.allclose(y_metal1, y_amx1, rtol=1e-4, atol=1e-4)
    assert np.allclose(y_metal1[:1], y_amx1_b1, rtol=1e-4, atol=1e-4)
    assert np.allclose(y_metal1, y_edges1, rtol=1e-4, atol=1e-4)

    # Previously xv - x_min overflowed float32 for grid_range=(-2e38, 2e38), zeroing outputs
    rl2 = mk.ReLUKANLayer(2, 2, grid_size=20, k=3, grid_range=(-2e38, 2e38), base_activation=None, use_bias=False)
    rl2.w_relu = mx.ones_like(rl2.w_relu)
    x2 = mx.array([[1.5e38, 1.8e38]], dtype=mx.float32)
    y_metal2 = np.asarray(rl2(x2))
    rl2.backend = "fused"
    y_fused2 = np.asarray(rl2(x2))
    rl2.backend = "auto"
    y_amx2 = rl2.forward_amx(np.asarray(x2))
    y_edges2 = np.asarray(mx.sum(rl2.eval_edges_batch(x2), axis=-1))
    assert np.all(y_metal2 > 0.0), f"Expected positive ReLU-KAN activation, got {y_metal2}"
    assert np.allclose(y_metal2, y_fused2, rtol=1e-4, atol=1e-4)
    assert np.allclose(y_metal2, y_amx2, rtol=1e-4, atol=1e-4)
    assert np.allclose(y_metal2, y_edges2, rtol=1e-4, atol=1e-4)


def test_bake_lut_and_compile_for_inference_validate_upfront(monkeypatch):
    """bake_lut and compile_for_inference reject invalid lut_size/x_range/interp/backend before eval."""
    bl = mk.BSplineKANLayer(2, 2, grid_size=3, spline_order=2, backend="amx")

    def _boom(*args, **kwargs):
        raise AssertionError("eval_edge_grid should not be called for invalid arguments")

    monkeypatch.setattr(bl, "eval_edge_grid", _boom)
    with pytest.raises(ValueError):
        bl.bake_lut(lut_size=(1 << 24) + 2)
    with pytest.raises(ValueError):
        bl.bake_lut(lut_size=16, interp="quadratic")
    with pytest.raises(ValueError):
        bl.bake_lut(lut_size=16, backend="invalid")
    with pytest.raises(ValueError):
        bl.bake_lut(lut_size=16, x_range=(1.0, 1.0 + 1e-12))

    model = mk.KAN([2, 2], variant="bspline", backend="amx")
    monkeypatch.setattr(model.layers[0], "eval_edge_grid", _boom)
    with pytest.raises(ValueError):
        model.compile_for_inference(lut_size=(1 << 24) + 2)
    with pytest.raises(ValueError):
        model.compile_for_inference(lut_size=16, interp="quadratic")
    with pytest.raises(ValueError):
        model.compile_for_inference(lut_size=16, backend="invalid")


def test_big_endian_numpy_inputs_supported():
    """Non-native byteorder NumPy arrays work seamlessly on Metal layers and functional ops."""
    x_le = np.array([[0.1, -0.2], [0.3, 0.4]], dtype="<f4")
    x_be = x_le.astype(">f4")
    layer = mk.BSplineKANLayer(2, 3, grid_size=4, spline_order=3)
    y_le = np.asarray(layer(x_le))
    y_be = np.asarray(layer(x_be))
    assert np.allclose(y_le, y_be, atol=1e-6)

    y_fn_le = np.asarray(mk.kernels.bspline_basis(x_le, layer.grid, k=3))
    y_fn_be = np.asarray(mk.kernels.bspline_basis(x_be, layer.grid, k=3))
    assert np.allclose(y_fn_le, y_fn_be, atol=1e-6)


@pytest.mark.parametrize("dt", [mx.float16, mx.bfloat16])
def test_bspline_bake_lut_preserves_low_precision_dtype(dt):
    """bake_lut and compile_for_inference preserve float16/bfloat16 on BSpline layers (ignoring float32 grid)."""
    layer = mk.BSplineKANLayer(4, 5, grid_size=4, spline_order=3, dtype=dt)
    baked = layer.bake_lut(lut_size=32)
    assert baked.lut.dtype == dt
    assert baked.bias is not None and baked.bias.dtype == dt

    model = mk.KAN([4, 6, 3], variant="bspline", norm="layernorm", dtype=dt)
    compiled = model.compile_for_inference(lut_size=32)
    for b_layer in compiled.layers:
        assert b_layer.lut.dtype == dt
    assert compiled.norms[1] is not None and compiled.norms[1].weight.dtype == dt


def test_gelu_base_act_vjp_at_saturation_boundary():
    """GELU base activation VJP must be 1.0 at x == 20.0 (not 0.0 from clip boundary)."""
    xs = mx.array([-float("inf"), -20.0, 19.999, 20.0, 20.001, float("inf"), float("nan")], dtype=mx.float32)
    gx = mx.grad(lambda a: mx.sum(_apply_base_act_mlx(a, ACT_MAP["gelu"])))(xs)
    mx.eval(gx)
    g_np = np.asarray(gx)
    assert g_np[0] == 0.0
    assert abs(g_np[1]) < 1e-5
    assert np.isclose(g_np[2], 1.0, atol=1e-5)
    assert np.isclose(g_np[3], 1.0, atol=1e-5)
    assert np.isclose(g_np[4], 1.0, atol=1e-5)
    assert g_np[5] == 1.0
    assert np.isnan(g_np[6])

    # GEMM vs Fused parity at x == 20.0
    fk_gemm = mk.FastKANLayer(4, 5, base_activation="gelu", backend="gemm")
    fk_fused = mk.FastKANLayer(4, 5, base_activation="gelu", backend="fused")
    fk_fused.centers = fk_gemm.centers
    fk_fused.inv_scale = fk_gemm.inv_scale
    fk_fused.w_rbf = fk_gemm.w_rbf
    fk_fused.w_base = fk_gemm.w_base
    fk_fused.bias = fk_gemm.bias
    x20 = mx.full((2, 4), 20.0, dtype=mx.float32)
    g_gemm = mx.grad(lambda a: mx.sum(fk_gemm(a)))(x20)
    g_fused = mx.grad(lambda a: mx.sum(fk_fused(a)))(x20)
    mx.eval(g_gemm, g_fused)
    assert np.allclose(np.asarray(g_gemm), np.asarray(g_fused), atol=1e-4)


def test_fourier_and_shannon_precise_trig_large_args():
    """FourierKAN and Shannon WavKAN preserve accurate trig values & grads for large arguments."""
    f = mk.FourierKANLayer(1, 1, grid_size=4, base_activation=None, use_bias=False)
    f.w_fourier = mx.array([[[1], [0], [0], [0], [0], [0], [0], [0]]], dtype=mx.float32)
    x = mx.array([[1e8]], dtype=mx.float32)
    y_m = f(x)
    gx_m = mx.grad(lambda a: mx.sum(f(a)))(x)
    mx.eval(y_m, gx_m)
    y_amx = f.forward_amx(x)
    assert np.allclose(np.asarray(y_m), y_amx, atol=1e-5)
    assert np.isclose(float(y_m.item()), float(mx.cos(x).item()), atol=1e-5)
    assert np.isclose(float(gx_m.item()), float((-mx.sin(x)).item()), atol=1e-5)

    w = mk.WavKANLayer(1, 1, wavelet="shannon", base_activation=None, use_bias=False)
    w.w_wav = mx.ones((1, 1), dtype=mx.float32)
    w.mu = mx.zeros((1, 1), dtype=mx.float32)
    w.scale = mx.array([[1e-5]], dtype=mx.float32)
    xw = mx.array([[100.0]], dtype=mx.float32)
    yw_m = w(xw)
    gxw_m = mx.grad(lambda a: mx.sum(w(a)))(xw)
    mx.eval(yw_m, gxw_m)
    yw_amx = w.forward_amx(xw)
    assert np.allclose(np.asarray(yw_m), yw_amx, atol=1e-6)
    assert abs(float(gxw_m.item())) > 5e-3


def test_laguerre_and_bernstein_zero_grad_below_clamp():
    """Laguerre and Bernstein return exact 0.0 gradient where forward is clamped constant (x < -40)."""
    for cls, kw in [
        (mk.LaguerreKANLayer, {"degree": 3, "damped": True, "use_bias": False}),
        (mk.BernsteinKANLayer, {"degree": 3, "use_bias": False}),
    ]:
        m = cls(1, 1, **kw)
        m.w_poly = mx.ones((1, 4, 1), dtype=mx.float32)
        x = mx.array([[-float("inf")], [-100.0], [-41.0]], dtype=mx.float32)
        gx = mx.grad(lambda a, mod=m: mx.sum(mod(a)))(x)
        mx.eval(gx)
        assert np.all(np.asarray(gx) == 0.0), f"{cls.__name__} non-zero dx below clamp: {gx}"


def test_shifted_odd_ulp_domain_no_half_ulp_shift():
    """BakedLUT and ReLUKAN must map odd-ULP shifted ranges accurately without 50% shift."""
    lut = mx.array([[[0.0], [10.0]]], dtype=mx.float32)
    for lo, hi in [(1e7, 1e7 + 1.0), (1e6, 1e6 + 0.0625), (1e5, 1e5 + 0.0078125)]:
        pts = np.array([[lo], [hi]], dtype=np.float32)
        bl_m = mk.BakedLUTKANLayer(lut, x_min=lo, x_max=hi, interp="linear", backend="metal")
        y_m = np.asarray(bl_m(mx.array(pts))).reshape(-1)
        y_a = bl_m.forward_amx(pts).reshape(-1)
        lut_om = np.ascontiguousarray(np.transpose(np.asarray(lut), (2, 0, 1)))
        y_cpu = mk.native.lut_eval_cpu(pts, lut_om, None, lo, hi).reshape(-1)
        y_dm = mk.native.metal_lut_forward(pts, lut_om, None, lo, hi).reshape(-1)
        for arr in (y_m, y_a, y_cpu, y_dm):
            assert np.allclose(arr, [0.0, 10.0], atol=1e-4), f"range ({lo}, {hi}) got {arr}"

    w_relu = mx.array([[[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]]], dtype=mx.float32)
    rl_ref = mk.ReLUKANLayer(1, 1, grid_size=4, k=2, grid_range=(0.0, 1.0), base_activation=None, use_bias=False)
    rl_ref.w_relu = w_relu
    rl_shift = mk.ReLUKANLayer(1, 1, grid_size=4, k=2, grid_range=(1e7, 1e7 + 1.0), base_activation=None, use_bias=False)
    rl_shift.w_relu = w_relu
    expected = np.asarray(rl_ref(mx.array([[0.0], [1.0]], dtype=mx.float32))).reshape(-1)
    x_shift = np.array([[1e7], [1e7 + 1.0]], dtype=np.float32)
    y_m = np.asarray(rl_shift(mx.array(x_shift))).reshape(-1)
    y_a = rl_shift.forward_amx(x_shift).reshape(-1)
    y_e = np.asarray(mx.sum(rl_shift.eval_edges_batch(mx.array(x_shift)), axis=-1)).reshape(-1)
    assert np.allclose(y_m, expected, atol=1e-4)
    assert np.allclose(y_a, expected, atol=1e-4)
    assert np.allclose(y_e, expected, atol=1e-4)


def test_bspline_large_knot_span_no_metal_ftz_collapse():
    """BSpline Metal kernels preserve partition of unity even when knot span > 1 / FLT_MIN."""
    for k in (1, 2, 3, 4):
        layer = mk.BSplineKANLayer(
            2, 2, grid_size=5, spline_order=k, grid_range=(-7.5e37, 7.5e37), base_activation=None, use_bias=False
        )
        layer.w_spl = mx.ones_like(layer.w_spl)
        x_np = np.array([[0.0, 2e37], [-3e37, 4e37]], dtype=np.float32)
        x_mx = mx.array(x_np)
        b_metal = np.asarray(mk.kernels.bspline_basis(x_mx, layer.grid, k=k))
        b_cpu = mk.native.bspline_basis_cpu(x_np, np.asarray(layer.grid), G=5, k=k)
        assert np.allclose(b_metal.sum(axis=-1), 1.0, atol=1e-4), f"k={k} Metal basis collapsed: {b_metal.sum(axis=-1)}"
        assert np.allclose(b_metal, b_cpu, atol=1e-4)

        y_gemm = np.asarray(layer(x_mx))
        layer.backend = "fused"
        y_fused = np.asarray(layer(x_mx))
        layer.backend = "auto"
        y_amx = layer.forward_amx(x_np)
        w_om = np.ascontiguousarray(np.transpose(np.asarray(layer.w_spl), (2, 0, 1)))
        y_dm = mk.native.metal_bspline_forward(x_np, np.asarray(layer.grid), w_om, None, None, G=5, k=k, base_act=None)
        for arr in (y_gemm, y_fused, y_amx, y_dm):
            assert np.allclose(arr, 2.0, atol=1e-4), f"k={k} expected 2.0, got {arr}"


def test_subnormal_scale_ranges_rejected_and_jacobi_no_ftz_collapse():
    """Subnormal scales are rejected upfront for LUT/ReLU/FastKAN; Jacobi avoids Metal FTZ collapse."""
    # BakedLUT with subnormal scale (L=2, [-3e38, 3e38] -> scale=1.67e-39 < FLT_MIN)
    lut2 = mx.ones((1, 2, 2), dtype=mx.float32)
    with pytest.raises(ValueError):
        mk.BakedLUTKANLayer(lut2, x_min=-3e38, x_max=3e38)
    with pytest.raises(ValueError):
        mk.native.amx_lut_forward(np.zeros((1, 1), dtype=np.float32), np.ones((1, 2, 2), dtype=np.float32), None, -3e38, 3e38)

    # ReLU-KAN with subnormal inv_h / inv_W
    with pytest.raises(ValueError):
        mk.ReLUKANLayer(2, 2, grid_size=2, k=3, grid_range=(-3e38, 3e38))

    # FastKAN / FasterKAN with subnormal inv_scale
    with pytest.raises(ValueError):
        mk.FastKANLayer(2, 2, num_grids=2, grid_range=(-1e38, 1e38))
    with pytest.raises(ValueError):
        mk.FasterKANLayer(2, 2, num_grids=2, grid_range=(-1e38, 1e38))

    # Jacobi with alpha=1e38, beta=0 must NOT silently collapse P_2 to 0 on Metal GPU
    jac = mk.JacobiKANLayer(1, 1, degree=2, alpha=1e38, beta=0.0, use_bias=False)
    jac.w_poly = mx.array([[[0.0], [0.0], [1.0]]], dtype=mx.float32)
    x_j = mx.array([[0.5]], dtype=mx.float32)
    y_jm = float(jac(x_j).item())
    jac.backend = "fused"
    y_jf = float(jac(x_j).item())
    y_ja = float(jac.forward_amx(x_j)[0, 0])
    assert np.isinf(y_jm) and np.isinf(y_jf) and np.isinf(y_ja), f"Jacobi FTZ mismatch: {y_jm}, {y_jf}, {y_ja}"


def test_bspline_wide_span_no_subtraction_overflow_and_small_b_parity():
    """B-spline Cox-de Boor handles knot spans > FLT_MAX without NaN or small-B AMX collapse."""
    x_cal = np.array([[-1.65e38], [-1.64e38], [-1.63e38], [1.63e38], [1.64e38], [1.65e38]], dtype=np.float32)
    layer = mk.BSplineKANLayer(1, 2, grid_size=3, spline_order=3, base_activation=None, use_bias=False)
    layer.update_grid(mx.array(x_cal), grid_eps=0.0, margin=0.0)
    y_m = np.asarray(layer(mx.array(x_cal)))
    y_a = layer.forward_amx(x_cal)
    assert np.all(np.isfinite(y_m)) and np.all(np.isfinite(y_a))
    assert np.allclose(y_m, y_a, atol=1e-4)

    # Small-batch AMX fast path (B=1, k != 3, K > k + 1) with adjacent knot gap > FLT_MAX
    # Also verifies no RuntimeWarning from float32 subtraction in _validate_bspline_grid_np
    for k, knots in [
        (1, [-3.4e38, -2.5e38, 2.5e38, 3.0e38, 3.4e38]),
        (2, [-3.4e38, -3.0e38, -2.5e38, 2.5e38, 3.0e38, 3.3e38, 3.4e38]),
        (4, [-3.4e38, -3.3e38, -3.2e38, -3.0e38, -2.5e38, 2.5e38, 3.0e38, 3.1e38, 3.2e38, 3.3e38, 3.4e38]),
    ]:
        bl = mk.BSplineKANLayer(1, 2, grid_size=2, spline_order=k, base_activation=None, use_bias=False)
        bl.grid = mx.array(np.array([knots], dtype=np.float32))
        bl.w_spl = mx.ones_like(bl.w_spl)
        x1 = np.array([[0.0]], dtype=np.float32)
        y_metal = np.asarray(bl(mx.array(x1)))[0, 0]
        y_amx1 = bl.forward_amx(x1)[0, 0]
        y_amx4 = bl.forward_amx(np.repeat(x1, 4, axis=0))[0, 0]
        assert np.isclose(y_metal, 1.0, atol=1e-5)
        assert np.isclose(y_amx1, 1.0, atol=1e-5)
        assert np.isclose(y_amx4, 1.0, atol=1e-5)


def test_jacobi_p1_no_intermediate_overflow_parity():
    """Jacobi P_1 distributes 0.5 before adding so Metal, AMX scalar, AMX NEON, and CPU match."""
    j = mk.JacobiKANLayer(1, 2, degree=1, alpha=2.0e38, beta=0.0, use_bias=False)
    j.w_poly = mx.array([[[0.0, 0.0], [1e-37, 1e-37]]], dtype=mx.float32)
    x1 = mx.array([[10.0]], dtype=mx.float32)
    x4 = mx.repeat(x1, 4, axis=0)
    y_gemm = np.asarray(j(x1))[0]
    j.backend = "fused"
    y_fused = np.asarray(j(x1))[0]
    j.backend = "auto"
    y_amx1 = j.forward_amx(x1)[0]
    y_amx4 = j.forward_amx(x4)[0]
    y_cpu = np.asarray(j._eval_basis_cpu(x1))[0, 0, 1] * 1e-37
    for arr in (y_gemm, y_fused, y_amx1, y_amx4):
        assert np.allclose(arr, 20.0, rtol=1e-5), f"expected 20.0, got {arr}"
    assert np.isclose(y_cpu, 20.0, rtol=1e-5)


def test_relukan_extended_active_support_no_overflow():
    """ReLU-KAN uses midpoint anchor when extended active support (G+k)*h overflows float32."""
    layer = mk.ReLUKANLayer(1, 2, grid_size=16, k=3, grid_range=(-1.6e38, 1.6e38), base_activation=None, use_bias=False)
    layer.w_relu = mx.ones_like(layer.w_relu)
    xs = np.array([[1.75e38], [1.85e38], [1.95e38]], dtype=np.float32)
    y_m = np.asarray(layer(mx.array(xs)))[:, 0]
    y_a = layer.forward_amx(xs)[:, 0]
    y_e = np.asarray(mx.sum(layer.eval_edges_batch(mx.array(xs)), axis=-1))[:, 0]
    assert np.all(y_m > 0.5), f"ReLU-KAN extended support collapsed: {y_m}"
    assert np.allclose(y_m, y_a, rtol=1e-4, atol=1e-4)
    assert np.allclose(y_m, y_e, rtol=1e-4, atol=1e-4)


def test_c_bindings_reject_misaligned_float32_buffers():
    """Raw C-API bindings reject unaligned float32 memoryviews instead of invoking UB."""
    from mlx_kans import _mlx_kans_c

    raw = bytearray(4096)
    x_m = memoryview(raw)[1:17].cast("f")
    l1_m = memoryview(raw)[201:217].cast("f")
    l2_m = memoryview(raw)[301:317].cast("f")
    with pytest.raises(ValueError, match="aligned"):
        _mlx_kans_c.edge_importance(x_m, l1_m, l2_m, 1, 2, 2)
    with pytest.raises(ValueError, match="aligned"):
        _mlx_kans_c.fit_symbolic_1d(x_m, l1_m, 2)


def test_fit_bspline_coeffs_ignores_out_of_domain_samples():
    """Out-of-domain samples have zero B-spline basis and must not corrupt boundary coefficients."""
    from mlx_kans import native

    G, k = 8, 3
    layer = mk.BSplineKANLayer(1, 1, grid_size=G, spline_order=k, grid_range=(-1.0, 1.0), base_activation=None, use_bias=False)
    layer.w_spl = mx.ones_like(layer.w_spl)
    x_all = np.linspace(-2.0, 2.0, 200, dtype=np.float32)[:, None]
    y_spl = np.asarray(layer(mx.array(x_all)))[:, :, None]  # [B, D_in=1, D_out=1]
    coef = np.asarray(native.fit_bspline_coeffs(x_all, y_spl, layer.grid, G_new=G, k=k, ridge_lambda=1e-6))
    assert np.allclose(coef, 1.0, atol=1e-3), f"Boundary coefficients corrupted by out-of-domain samples: {coef}"


def test_compute_adaptive_grid_and_extend_grid_preserve_exact_endpoints():
    """Adaptive grid & extend_grid must never shrink [lo, hi] below data endpoints due to float32 rounding."""
    from mlx_kans import native

    # All-NaN fallback across G=1..100 must keep t[k] == -1.0 and t[G+k] == 1.0
    x_nan = np.full((8, 1), np.nan, dtype=np.float32)
    for G in (5, 25, 31, 41, 47, 49, 50, 73, 100):
        grid = np.asarray(native.compute_adaptive_grid(x_nan, G=G, k=3, grid_eps=0.5, margin=0.0))
        assert grid[0, 3] == -1.0 and grid[0, G + 3] == 1.0, f"G={G}: endpoints {(grid[0, 3], grid[0, G + 3])}"

    # Random domains & grid_eps with margin=0.0 must contain [x.min(), x.max()]
    rng = np.random.default_rng(42)
    for _ in range(100):
        lo = float(rng.uniform(-10.0, 0.0))
        hi = float(rng.uniform(0.5, 12.0))
        G = int(rng.integers(3, 30))
        eps = float(rng.choice([0.0, 0.02, 0.5, 1.0]))
        x = rng.uniform(lo, hi, size=(64, 2)).astype(np.float32)
        grid = np.asarray(native.compute_adaptive_grid(x, G=G, k=3, grid_eps=eps, margin=0.0))
        for d in range(2):
            assert grid[d, 3] <= float(x[:, d].min())
            assert grid[d, G + 3] >= float(x[:, d].max())

    # BSplineKANLayer.extend_grid(x=None) must preserve right endpoint support (no drop to 0)
    layer = mk.BSplineKANLayer(1, 1, grid_size=5, spline_order=3, grid_range=(-6.454740, 9.709910), base_activation=None, use_bias=False)
    layer.w_spl = mx.ones_like(layer.w_spl)
    x_hi = mx.array([[float(np.asarray(layer.grid)[0, 5 + 3])]], dtype=mx.float32)
    assert float(layer(x_hi).item()) == pytest.approx(1.0, abs=1e-4)
    layer.extend_grid(18)
    assert float(layer(x_hi).item()) == pytest.approx(1.0, abs=1e-3)


def test_amx_autograd_barrier_fires_when_primary_weight_is_frozen():
    """AMX layers must raise RuntimeError in autograd even if the primary weight is frozen."""
    x = mx.random.normal((4, 4))

    bs = mk.BSplineKANLayer(4, 3, backend="amx", base_activation="silu", use_bias=True)
    bs.freeze(keys=["w_spl"])
    with pytest.raises(RuntimeError, match="AMX"):
        nn.value_and_grad(bs, lambda m: mx.sum(m(x) ** 2))(bs)

    gr = mk.GRKANLayer(4, 3, backend="amx", use_bias=True)
    gr.freeze(keys=["weight"])
    with pytest.raises(RuntimeError, match="AMX"):
        nn.value_and_grad(gr, lambda m: mx.sum(m(x) ** 2))(gr)

    fk = mk.FastKANLayer(4, 3, backend="amx", learn_grid=True, use_layernorm=True, base_activation="silu")
    fk.freeze(keys=["w_rbf", "w_base", "bias", "norm"])
    with pytest.raises(RuntimeError, match="AMX"):
        nn.value_and_grad(fk, lambda m: mx.sum(m(x) ** 2))(fk)


def test_kanlinear_symmetric_cheby1_and_hermite_prob_validation():
    """variant='cheby1' and 'hermite_prob' must reject conflicting kind/physicists kwargs symmetrically."""
    with pytest.raises(ValueError, match="cheby1"):
        mk.KANLinear(4, 3, variant="cheby1", kind=2)
    with pytest.raises(ValueError, match="cheby1"):
        mk.KANLinear(4, 3, variant="cheby1", kind=True)
    with pytest.raises(ValueError, match="cheby2"):
        mk.KANLinear(4, 3, variant="cheby2", kind=1)
    with pytest.raises(ValueError, match="hermite_prob"):
        mk.KANLinear(4, 3, variant="hermite_prob", physicists=True)
    with pytest.raises(ValueError, match="hermite_phys"):
        mk.KANLinear(4, 3, variant="hermite_phys", physicists=False)

    assert mk.KANLinear(4, 3, variant="cheby1", kind=1).poly_type == "cheby1"
    assert mk.KANLinear(4, 3, variant="hermite_prob", physicists=False).poly_type == "hermite_prob"


def test_shannon_wavelet_derivative_no_cancellation_near_zero():
    """Shannon wavelet fwd & VJP must avoid catastrophic cancellation around |u| in [1e-4, 1.0]."""
    import math

    ww = mx.ones((1, 1), dtype=mx.float32)
    mu = mx.zeros((1, 1), dtype=mx.float32)
    sc = mx.ones((1, 1), dtype=mx.float32)

    for u in (1e-4, 9.99e-4, 1.0001e-3, 1.2e-3, 2e-3, 1e-2, 0.25, 0.499, 0.501, 1.0):
        t = u / (2.0 * math.pi)
        x = mx.array([[t]], dtype=mx.float32)
        val, grads = mx.value_and_grad(
            lambda z, m, s: mx.sum(mk.kernels.wav_kan(z, ww, m, s, None, None, wavelet="shannon", base_act=None)),
            argnums=(0, 1, 2),
        )(x, mu, sc)
        mx.eval(val, *grads)
        exact_psi = math.sin(u) / u
        exact_dpsi = (2.0 * math.pi / u) * (math.cos(u) - math.sin(u) / u)
        assert abs(float(val.item()) - exact_psi) < 1e-6, f"u={u}: psi mismatch"
        dx, dmu, dsc = (float(g.item()) for g in grads)
        assert abs(dx - exact_dpsi) / abs(exact_dpsi) < 1e-4, f"u={u}: dx={dx}, exact={exact_dpsi}"
        assert abs(dmu - (-exact_dpsi)) / abs(exact_dpsi) < 1e-4, f"u={u}: dmu={dmu}"
        assert abs(dsc - (-t * exact_dpsi)) / abs(t * exact_dpsi) < 1e-4, f"u={u}: dsc={dsc}"


def test_amx_and_native_accept_mx_float64():
    """CPU/AMX & native wrappers must cast mx.float64 on CPU stream instead of raising autograd RuntimeError."""
    from mlx_kans import native

    x64 = mx.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=mx.float64)
    x32 = mx.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=mx.float32)

    bs = mk.BSplineKANLayer(3, 4, backend="amx")
    np.testing.assert_allclose(bs.forward_amx(x64), bs.forward_amx(x32), atol=1e-6)
    y64 = bs(x64)
    assert y64.dtype == mx.float64

    fk = mk.FastKANLayer(3, 4, use_layernorm=True, backend="amx")
    np.testing.assert_allclose(fk.forward_amx(x64), fk.forward_amx(x32), atol=1e-6)

    bk = fk.bake_lut(lut_size=32, backend="amx")
    np.testing.assert_allclose(bk.forward_amx(x64), bk.forward_amx(x32), atol=1e-6)

    g64 = native.compute_adaptive_grid(x64, G=4, k=3)
    g32 = native.compute_adaptive_grid(x32, G=4, k=3)
    np.testing.assert_allclose(np.asarray(g64), np.asarray(g32), atol=1e-6)


def test_amx_and_native_accept_misaligned_numpy_float32():
    """Misaligned C-contiguous float32 NumPy views must be safely copied in native/AMX wrappers."""
    from mlx_kans import native

    raw = bytearray(12 * 4 + 16)
    arr_mis = np.frombuffer(raw, dtype=np.float32, count=12, offset=1).reshape(4, 3)
    arr_mis[:] = np.linspace(-0.5, 0.5, 12, dtype=np.float32).reshape(4, 3)
    assert arr_mis.flags.c_contiguous and not arr_mis.flags.aligned

    bs_metal = mk.BSplineKANLayer(3, 4, backend="auto")
    bs_amx = mk.BSplineKANLayer(3, 4, backend="amx")
    bs_amx.w_spl = bs_metal.w_spl
    bs_amx.w_base = bs_metal.w_base
    bs_amx.bias = bs_metal.bias
    np.testing.assert_allclose(bs_amx(arr_mis), np.asarray(bs_metal(arr_mis)), atol=1e-5)

    res = native.fit_symbolic_1d(arr_mis.ravel(), arr_mis.ravel())
    assert res[0]["r2"] > 0.99


def test_fastkan_mixed_dtype_parity_with_wider_grid():
    """rbf_kan (gemm/fused/B=0), AMX, eval_edge_grid, and eval_edges_batch must promote centers/inv_scale dtype."""
    layer = mk.FastKANLayer(3, 4, num_grids=5, learn_grid=True, dtype=mx.float16)
    layer.centers = layer.centers.astype(mx.float32)
    layer.inv_scale = layer.inv_scale.astype(mx.float32)
    x = mx.random.normal((2, 3)).astype(mx.float16)
    x0 = mx.zeros((0, 3), dtype=mx.float16)

    for be in ("gemm", "fused", "amx"):
        layer.backend = be
        y = layer(x)
        assert y.dtype == mx.float32, f"backend={be}: expected float32, got {y.dtype}"
    layer.backend = "gemm"
    assert layer(x0).dtype == mx.float32
    assert layer.eval_edges_batch(x).dtype == mx.float32
    assert layer.eval_edge_grid(mx.linspace(-1.0, 1.0, 8, dtype=mx.float16)).dtype == mx.float32

    # VJP must preserve input/param dtypes under mixed precision
    grads = mx.grad(
        lambda z, c, s: mx.sum(
            mk.kernels.rbf_kan(z, c, s, layer.w_rbf, layer.w_base, layer.bias, learn_grid=True)
        ),
        argnums=(0, 1, 2),
    )(x, layer.centers, layer.inv_scale)
    mx.eval(*grads)
    assert grads[0].dtype == mx.float16
    assert grads[1].dtype == mx.float32
    assert grads[2].dtype == mx.float32


def test_bspline_metal_no_ftz_collapse_near_flt_min():
    """B-spline fwd/bwd on normal domains near FLT_MIN must not suffer Metal GPU subnormal FTZ."""
    from mlx_kans import kernels, native

    layer = mk.BSplineKANLayer(
        2, 2, grid_size=5, spline_order=3, grid_range=(0.0, 1e-37), base_activation=None, use_bias=False
    )
    x = mx.array([[5e-38, 4.5e-38]], dtype=mx.float32)
    x_np = np.asarray(x)

    bm = kernels.bspline_basis(x, layer.grid, k=3)
    mx.eval(bm)
    bc = native.bspline_basis_cpu(x_np, np.asarray(layer.grid), G=5, k=3)
    np.testing.assert_allclose(np.asarray(bm), bc, atol=1e-6)
    np.testing.assert_allclose(np.sum(np.asarray(bm), axis=-1), 1.0, atol=1e-6)

    y_gemm = layer(x)
    layer.backend = "fused"
    y_fused = layer(x)
    layer.backend = "auto"
    y_amx = layer.forward_amx(x_np)
    y_direct = native.metal_bspline_forward(
        x_np, np.asarray(layer.grid), np.asarray(layer.w_spl).transpose(2, 0, 1).copy(),
        None, None, G=5, k=3, base_act=None,
    )
    mx.eval(y_gemm, y_fused)
    np.testing.assert_allclose(np.asarray(y_gemm), y_amx, atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(np.asarray(y_fused), y_amx, atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(y_direct, y_amx, atol=1e-5, rtol=1e-4)

    gx = mx.grad(lambda z: mx.sum(layer(z)))(x)
    mx.eval(gx)
    assert np.all(np.isfinite(np.asarray(gx)))
    assert np.all(np.abs(np.asarray(gx)) > 0.0), f"dx collapsed under GPU FTZ: {gx}"


def test_lut_relukan_rbf_metal_no_ftz_parity_near_flt_min():
    """BakedLUT, ReLUKAN, FastKAN, and FasterKAN must match AMX on normal domains near FLT_MIN."""
    from mlx_kans import native

    lo, hi = 4e-38, 1.4e-37
    x = mx.array([[4.5e-38, 5e-38]], dtype=mx.float32)
    x_np = np.asarray(x)

    # BakedLUT (linear & cubic, MLX Metal & Direct Metal vs AMX)
    lut = mx.array(np.arange(16, dtype=np.float32).reshape(2, 4, 2))
    for interp in ("linear", "cubic"):
        bm = mk.BakedLUTKANLayer(lut, bias=None, x_min=lo, x_max=hi, interp=interp, backend="metal")
        ba = mk.BakedLUTKANLayer(lut, bias=None, x_min=lo, x_max=hi, interp=interp, backend="amx")
        ym = bm(x)
        mx.eval(ym)
        np.testing.assert_allclose(np.asarray(ym), ba(x_np), atol=1e-5, rtol=1e-5)
    lut_odl = np.asarray(lut).transpose(2, 0, 1).copy()
    yd = native.metal_lut_forward(x_np, lut_odl, None, x_min=lo, x_max=hi)
    yc = native.lut_eval_cpu(x_np, lut_odl, None, x_min=lo, x_max=hi)
    np.testing.assert_allclose(yd, yc, atol=1e-5, rtol=1e-5)

    # ReLU-KAN
    rl = mk.ReLUKANLayer(2, 2, grid_size=4, k=3, grid_range=(lo, hi), base_activation=None, use_bias=False)
    yr_a = rl.forward_amx(x_np)
    for be in ("gemm", "fused"):
        rl.backend = be
        yr_m = rl(x)
        mx.eval(yr_m)
        np.testing.assert_allclose(np.asarray(yr_m), yr_a, atol=1e-5, rtol=1e-4)
    yr_e = mx.sum(rl.eval_edges_batch(x), axis=-1)
    mx.eval(yr_e)
    np.testing.assert_allclose(np.asarray(yr_e), yr_a, atol=1e-5, rtol=1e-4)

    # FastKAN & FasterKAN
    for cls in (mk.FastKANLayer, mk.FasterKANLayer):
        fl = cls(2, 2, num_grids=5, grid_range=(lo, hi), base_activation=None, use_bias=False, learn_grid=True)
        yf_a = fl.forward_amx(x_np)
        for be in ("gemm", "fused"):
            fl.backend = be
            yf_m = fl(x)
            mx.eval(yf_m)
            np.testing.assert_allclose(np.asarray(yf_m), yf_a, atol=1e-5, rtol=1e-4)
        yf_e = mx.sum(fl.eval_edges_batch(x), axis=-1)
        mx.eval(yf_e)
        np.testing.assert_allclose(np.asarray(yf_e), yf_a, atol=1e-5, rtol=1e-4)


def test_bspline_uniform_grid_rejects_subnormal_spacing():
    """BSplineKANLayer must reject grid_range with subnormal knot spacing h < FLT_MIN."""
    with pytest.raises(ValueError, match="underflows float32"):
        mk.BSplineKANLayer(2, 2, grid_size=5, spline_order=3, grid_range=(0.0, 5e-38))


def test_compute_adaptive_grid_degenerate_constant_large_G_is_symmetric():
    """Degenerate constant data with large G and |mid| must widen symmetrically around mid."""
    from mlx_kans import native

    val = 1e5
    G, k = 10000, 3
    grid = np.asarray(native.compute_adaptive_grid(np.full((32, 1), val, dtype=np.float32), G=G, k=k))
    lo = float(grid[0, k])
    hi = float(grid[0, G + k])
    mid = 0.5 * (lo + hi)
    assert lo < val < hi
    assert abs(mid - val) < 1e-2 * (hi - lo), f"Skewed grid [{lo}, {hi}] for constant {val}"


def test_metal_vec4_kernels_safe_on_offset_sliced_inputs():
    """Offset-sliced row-contiguous MLX tensors (4-byte aligned) must match aligned tensors across all vec4 kernels."""
    for dtype in (mx.float32, mx.float16, mx.bfloat16):
        raw = mx.linspace(-1.0, 1.0, 40, dtype=dtype)
        x_aligned = raw[:32].reshape(8, 4)
        # Offset by 1 element so buffer base address is NOT 16-byte / 8-byte aligned
        buf = mx.concatenate([mx.zeros((1,), dtype=dtype), raw[:32]])
        x_offset = buf[1:33].reshape(8, 4)
        mx.eval(x_aligned, x_offset)

        for layer in (
            mk.BSplineKANLayer(4, 4, backend="fused", dtype=dtype),
            mk.FastKANLayer(4, 4, num_grids=4, backend="fused", dtype=dtype),
            mk.ReLUKANLayer(4, 4, grid_size=4, k=2, backend="fused", dtype=dtype),
            mk.FourierKANLayer(4, 4, grid_size=4, backend="fused", dtype=dtype),
            mk.WavKANLayer(4, 4, dtype=dtype),
            mk.GRKANLayer(4, 4, dtype=dtype),
        ):
            y1 = layer(x_aligned)
            y2 = layer(x_offset)
            mx.eval(y1, y2)
            np.testing.assert_allclose(
                np.asarray(y1.astype(mx.float32)), np.asarray(y2.astype(mx.float32)), atol=1e-5
            )


def test_kan_extend_grid_rejects_nonpositive_grid_size_even_without_bspline():
    """KAN.extend_grid must reject new_grid_size < 1 even when no BSplineKANLayer is present."""
    model = mk.KAN([4, 6, 3], variant="fast")
    with pytest.raises(ValueError, match="new_grid_size"):
        model.extend_grid(0)
    with pytest.raises(ValueError, match="new_grid_size"):
        model.extend_grid(-5)


def test_metal_subnormal_operands_parity_across_all_local_basis_kernels():
    """Subnormal inputs & knots (e.g. 1e-38 in [0, 2e-38] or [-1e-38, 1e-38]) must not flush to zero on Metal GPU."""
    from mlx_kans import native

    # 1. Baked LUT on [0.0, 2e-38] and [1e-38, 3e-38]
    lut3 = mx.array(np.array([[[0.0], [10.0], [20.0]]], dtype=np.float32))
    x3 = np.array([[0.0], [1e-38], [2e-38]], dtype=np.float32)
    for interp in ("linear", "cubic"):
        bm = mk.BakedLUTKANLayer(lut3, bias=None, x_min=0.0, x_max=2e-38, interp=interp, backend="metal")
        ba = mk.BakedLUTKANLayer(lut3, bias=None, x_min=0.0, x_max=2e-38, interp=interp, backend="amx")
        ym = bm(mx.array(x3))
        mx.eval(ym)
        np.testing.assert_allclose(np.asarray(ym), ba(x3), atol=1e-5)
    lut3_odl = np.asarray(lut3).transpose(2, 0, 1).copy()
    np.testing.assert_allclose(
        native.metal_lut_forward(x3, lut3_odl, None, x_min=0.0, x_max=2e-38),
        native.lut_eval_cpu(x3, lut3_odl, None, x_min=0.0, x_max=2e-38),
        atol=1e-5,
    )

    lut2 = mx.array(np.array([[[10.0], [30.0]]], dtype=np.float32))
    x2 = np.array([[1e-38], [2e-38], [3e-38]], dtype=np.float32)
    bm2 = mk.BakedLUTKANLayer(lut2, bias=None, x_min=1e-38, x_max=3e-38, interp="linear", backend="metal")
    ba2 = mk.BakedLUTKANLayer(lut2, bias=None, x_min=1e-38, x_max=3e-38, interp="linear", backend="amx")
    ym2 = bm2(mx.array(x2))
    mx.eval(ym2)
    np.testing.assert_allclose(np.asarray(ym2), ba2(x2), atol=1e-5)

    # 2. B-spline on (0.0, 2e-38) and (-1e-38, 1e-38) (fwd + bwd + Direct Metal)
    for rng_pair, xs_vals in (
        ((0.0, 2e-38), [[0.0], [1e-38], [2e-38]]),
        ((-1e-38, 1e-38), [[-1e-38], [0.0], [1e-38]]),
    ):
        bs = mk.BSplineKANLayer(1, 1, grid_size=1, spline_order=1, grid_range=rng_pair, base_activation=None, use_bias=False)
        bs.w_spl = mx.array([[[1.0], [3.0]]], dtype=mx.float32)
        xs = np.array(xs_vals, dtype=np.float32)
        ya = bs.forward_amx(xs)
        for be in ("gemm", "fused"):
            bs.backend = be
            ym = bs(mx.array(xs))
            mx.eval(ym)
            np.testing.assert_allclose(np.asarray(ym), ya, atol=1e-5)
        bs.backend = "auto"
        yd = native.metal_bspline_forward(
            xs, np.asarray(bs.grid), np.asarray(bs.w_spl).transpose(2, 0, 1).copy(),
            None, None, G=1, k=1, base_act=None,
        )
        np.testing.assert_allclose(yd, ya, atol=1e-5)
        gx = mx.grad(lambda z, m=bs: mx.sum(m(z)))(mx.array(xs))
        mx.eval(gx)
        np.testing.assert_allclose(np.asarray(gx), 1e38, rtol=1e-4)

    # 3. ReLU-KAN on (0.0, 2e-38)
    rl = mk.ReLUKANLayer(1, 1, grid_size=1, k=1, grid_range=(0.0, 2e-38), base_activation=None, use_bias=False)
    rl.w_relu = mx.array([[[1.0], [3.0]]], dtype=mx.float32)
    ya_r = rl.forward_amx(x3)
    for be in ("gemm", "fused"):
        rl.backend = be
        ym_r = rl(mx.array(x3))
        mx.eval(ym_r)
        np.testing.assert_allclose(np.asarray(ym_r), ya_r, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(mx.sum(rl.eval_edges_batch(mx.array(x3)), axis=-1)), ya_r, atol=1e-5
    )

    # 4. FastKAN & FasterKAN on (0.0, 2e-38) and (-1e-38, 1e-38)
    for cls, rng_pair, xs_vals in (
        (mk.FastKANLayer, (0.0, 2e-38), [[0.0], [1e-38], [2e-38]]),
        (mk.FasterKANLayer, (-1e-38, 1e-38), [[-1e-38], [0.0], [1e-38]]),
    ):
        fl = cls(1, 1, num_grids=2, grid_range=rng_pair, base_activation=None, use_bias=False)
        fl.w_rbf = mx.array([[[1.0], [3.0]]], dtype=mx.float32)
        xs = np.array(xs_vals, dtype=np.float32)
        ya_f = fl.forward_amx(xs)
        for be in ("gemm", "fused"):
            fl.backend = be
            ym_f = fl(mx.array(xs))
            mx.eval(ym_f)
            np.testing.assert_allclose(np.asarray(ym_f), ya_f, atol=1e-5)
        np.testing.assert_allclose(
            np.asarray(mx.sum(fl.eval_edges_batch(mx.array(xs)), axis=-1)), ya_f, atol=1e-5
        )


def test_poly_vjp_no_nan_at_saturated_inputs_with_large_derivatives():
    """Polynomial VJPs must return 0.0 (not NaN from inf*0) when outer activation derivative is 0."""
    import math

    cases = [
        (
            mk.GegenbauerKANLayer(2, 2, degree=32, lam=85.0, base_activation=None),
            1.0 / math.comb(201, 32),
            mx.array([[12.0, -12.0]], dtype=mx.float32),
        ),
        (
            mk.JacobiKANLayer(2, 2, degree=32, alpha=175.0, beta=175.0, base_activation=None),
            1.0 / math.comb(207, 32),
            mx.array([[12.0, -12.0]], dtype=mx.float32),
        ),
        (
            mk.ChebyKANLayer(2, 2, degree=32, kind=2, base_activation=None),
            1e34,
            mx.array([[12.0, -12.0]], dtype=mx.float32),
        ),
        (
            mk.LaguerreKANLayer(2, 2, degree=32, alpha=0.0, damped=True, base_activation=None),
            1e36,
            mx.array([[-50.0, -60.0]], dtype=mx.float32),
        ),
    ]
    for layer, scale, x in cases:
        layer.w_poly = mx.ones_like(layer.w_poly) * scale
        y = layer(x)
        gx = mx.grad(lambda z, m=layer: mx.sum(m(z)))(x)
        mx.eval(y, gx)
        assert np.all(np.isfinite(np.asarray(y)))
        np.testing.assert_allclose(np.asarray(gx), 0.0, atol=0.0)


def test_baked_lut_metal_amx_parity_on_float32_rounded_range():
    """MLX Metal baked_lut_kan must use canonical float32 endpoints matching AMX, CPU, and Direct Metal."""
    from mlx_kans import native

    x_min, x_max = 1e10, 1e10 + 2600.0  # f64 span=2600, f32 span=3072
    lo32 = float(np.float32(x_min))
    lut = mx.array(np.random.default_rng(0).standard_normal((2, 64, 3)).astype(np.float32))
    x_mid = mx.array([[lo32 + 1024.0, lo32 + 2048.0]], dtype=mx.float32)
    x_np = np.asarray(x_mid)

    for interp in ("linear", "cubic"):
        bl_m = mk.BakedLUTKANLayer(lut, x_min=x_min, x_max=x_max, interp=interp, backend="metal")
        bl_a = mk.BakedLUTKANLayer(lut, x_min=x_min, x_max=x_max, interp=interp, backend="amx")
        ym = bl_m(x_mid)
        mx.eval(ym)
        np.testing.assert_allclose(np.asarray(ym), bl_a.forward_amx(x_np), atol=1e-5)

    lut_odl = np.asarray(lut).transpose(2, 0, 1).copy()
    yd = native.metal_lut_forward(x_np, lut_odl, None, x_min=x_min, x_max=x_max)
    yc = native.lut_eval_cpu(x_np, lut_odl, None, x_min=x_min, x_max=x_max)
    np.testing.assert_allclose(yd, yc, atol=1e-5)


def test_relukan_float32_endpoint_validation_and_parity():
    """ReLU-KAN must reject float32-degenerate ranges upfront and match AMX on float32-rounded ranges."""
    with pytest.raises(ValueError, match="not representable in float32"):
        mk.ReLUKANLayer(2, 2, grid_size=5, k=3, grid_range=(1e10, 1e10 + 10.0))

    x_min, x_max = 1e10, 1e10 + 600.0  # f64 span=600, f32 span=1024
    lo32, hi32 = float(np.float32(x_min)), float(np.float32(x_max))
    x_test = mx.array([[lo32, hi32], [lo32 + 512.0, lo32 + 256.0]], dtype=mx.float32)
    x_np = np.asarray(x_test)

    rl = mk.ReLUKANLayer(2, 3, grid_size=5, k=3, grid_range=(x_min, x_max), base_activation=None, backend="gemm")
    ya = rl.forward_amx(x_np)
    for be in ("gemm", "fused"):
        rl.backend = be
        ym = rl(x_test)
        mx.eval(ym)
        np.testing.assert_allclose(np.asarray(ym), ya, atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(mx.sum(rl.eval_edges_batch(x_test), axis=-1)), ya, atol=1e-5
    )


def test_fastkan_rejects_collapsed_sub_ulp_centers():
    """FastKAN / FasterKAN must reject grid_range that collapses centers in layer dtype."""
    with pytest.raises(ValueError, match="strictly increasing centers"):
        mk.FastKANLayer(2, 2, num_grids=4, grid_range=(1e10, 1e10 + 10.0))
    with pytest.raises(ValueError, match="strictly increasing centers"):
        mk.FasterKANLayer(2, 2, num_grids=4, grid_range=(1e10, 1e10 + 10.0))


def test_bake_lut_and_symbolic_no_linspace_ftz_corruption():
    """bake_lut, suggest_symbolic, and symbolic_summary must use float64 linspace to avoid GPU FTZ corruption."""
    for rng_pair, L in (((1e-37, 2e-37), 16), ((-1e-37, 1e-37), 32)):
        layer = mk.FastKANLayer(2, 2, num_grids=4, grid_range=rng_pair, base_activation=None, use_bias=False)
        baked = layer.bake_lut(lut_size=L, x_range=rng_pair, interp="linear")
        pts = np.linspace(rng_pair[0], rng_pair[1], L, dtype=np.float64).astype(np.float32)
        x = mx.array(np.stack([pts, pts], axis=-1))
        y_exact = layer(x)
        y_baked = baked(x)
        mx.eval(y_exact, y_baked)
        np.testing.assert_allclose(np.asarray(y_baked), np.asarray(y_exact), atol=1e-5, rtol=1e-4)

    # suggest_symbolic & symbolic_summary on tiny range should run cleanly with monotonic samples
    model = mk.KAN([2, 2], variant="fast", num_grids=4, grid_range=(1e-37, 2e-37), base_activation=None)
    fits = model.layers[0].suggest_symbolic(0, 0, x_range=(1e-37, 2e-37), n_samples=64)
    assert len(fits) > 0 and np.isfinite(fits[0]["r2"])
    summary = model.symbolic_summary(x_range=(1e-37, 2e-37), n_samples=64, top_k=1)
    assert len(summary) == 1


def test_bspline_extend_grid_preserves_shifted_and_small_domains():
    """extend_grid(x=None) must preserve shifted & small-span float32 domains instead of blowing up to width 2.0."""
    for rng_pair, g_old, g_new in (
        ((100.0, 100.001), 4, 10),
        ((1000.0, 1000.01), 4, 10),
        ((1e-36, 2e-36), 4, 8),
        ((1e-37, 2e-37), 4, 8),
    ):
        layer = mk.BSplineKANLayer(
            2, 2, grid_size=g_old, spline_order=3, grid_range=rng_pair, base_activation=None, use_bias=False
        )
        pts = np.linspace(rng_pair[0], rng_pair[1], 64, dtype=np.float64).astype(np.float32)
        x = mx.array(np.stack([pts, pts], axis=-1))
        y_before = layer(x)
        mx.eval(y_before)
        y_before_np = np.asarray(y_before)

        layer.extend_grid(g_new)
        y_after = layer(x)
        mx.eval(y_after)
        y_after_np = np.asarray(y_after)
        rel_err = float(np.max(np.abs(y_after_np - y_before_np)) / max(1e-6, float(np.max(np.abs(y_before_np)))))
        assert rel_err < 1e-2, f"range={rng_pair}: extend_grid rel_err={rel_err:.4f}"


def test_compile_for_inference_calibration_preserves_small_amplitude_signals():
    """KAN.compile_for_inference must not blow up valid small-amplitude calibration ranges to (-1, 1)."""
    model = mk.KAN([2, 2], variant="fast", num_grids=5, grid_range=(0.0, 1e-5), base_activation=None)
    pts = np.linspace(0.0, 1e-5, 64, dtype=np.float64).astype(np.float32)
    cal = mx.array(np.stack([pts, pts], axis=-1))
    compiled = model.compile_for_inference(lut_size=64, calibration_x=cal, margin=0.0)
    y_exact = model(cal)
    y_comp = compiled(cal)
    mx.eval(y_exact, y_comp)
    np.testing.assert_allclose(np.asarray(y_comp), np.asarray(y_exact), atol=1e-4, rtol=1e-3)











