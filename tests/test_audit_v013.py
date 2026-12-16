"""Regression tests for full audit fixes across C/ObjC, Metal, kernels, layers, and attention."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_kans import (
    KAN,
    BakedLUTKANLayer,
    BSplineKANLayer,
    FastKANLayer,
    GRKANLayer,
    KANAttention,
    KATBlock,
    MultKANLayer,
    WavKANLayer,
    native,
)
from mlx_kans.kernels import (
    fourier_kan,
    poly_kan,
    rbf_kan,
    relu_kan,
)


def test_standalone_metal_nan_propagation():
    """Standalone Metal runtime must preserve NaN (MTLMathModeSafe / fastMathEnabled=NO)."""
    info = native.metal_device_info()
    if not info or not info.get("device_name"):
        pytest.skip("Standalone Metal runtime unavailable")

    # 1. B-spline standalone Metal
    x = np.array([[np.nan, 0.2], [0.1, 0.2]], dtype=np.float32)
    h = 2.0 / 4
    knots = np.linspace(-1.0 - 3 * h, 1.0 + 3 * h, 11, dtype=np.float32)
    grid = np.broadcast_to(knots[None, :], (2, 11)).copy()
    w_spl = np.ones((3, 2, 7), dtype=np.float32) * 0.1
    w_base = np.ones((3, 2), dtype=np.float32) * 0.2
    y_bs = native.metal_bspline_forward(x, grid, w_spl, w_base, None, G=4, k=3, base_act="silu")
    assert np.all(np.isnan(y_bs[0]))
    assert np.all(np.isfinite(y_bs[1]))

    # 2. LUT standalone Metal
    lut = np.ones((3, 2, 16), dtype=np.float32) * 0.5
    y_lut = native.metal_lut_forward(x, lut, None, x_min=-1.0, x_max=1.0)
    assert np.all(np.isnan(y_lut[0]))
    assert np.all(np.isfinite(y_lut[1]))

    # 3. Cheby standalone Metal
    coef = np.ones((3, 2, 4), dtype=np.float32) * 0.1
    y_ch = native.metal_cheby_forward(x, coef, None, kind=1)
    assert np.all(np.isnan(y_ch[0]))
    assert np.all(np.isfinite(y_ch[1]))


def test_fit_symbolic_sqrt_boundary_no_ulp_rejection():
    """sqrt(x) on [0, 1] must not be falsely rejected due to 1-ULP x_norm overshoot."""
    x = np.linspace(0.0, 1.0, 128, dtype=np.float32)
    y = np.sqrt(x).astype(np.float32)
    fits = native.fit_symbolic_1d(x, y, top_k=5)
    names = [f["name"] for f in fits]
    assert "sqrt" in names
    best_sqrt = next(f for f in fits if f["name"] == "sqrt")
    assert best_sqrt["r2"] > 0.999


def test_lut_size_upper_bound_rejected():
    """LUT sizes > 2^24 + 1 must be rejected cleanly to prevent float32 index UB."""
    from mlx_kans.kernels.functional import _validate_f32_lut_range

    with pytest.raises(ValueError, match="LUT size"):
        _validate_f32_lut_range(-1.0, 1.0, (1 << 24) + 2)
    # Boundary 2^24 + 1 is exact in float32 and should pass validation
    _validate_f32_lut_range(-1.0, 1.0, (1 << 24) + 1)


def test_py_bindings_rejects_raw_byte_buffer():
    """PEP 3118 buffers with format=None / 'B' must not be accepted as float32."""
    from mlx_kans import _mlx_kans_c as cmod

    raw = bytearray(16)
    with pytest.raises((TypeError, ValueError)):
        cmod.lut_eval_cpu(
            memoryview(raw),
            np.ones((1, 1, 2), dtype=np.float32),
            None,
            np.zeros((4, 1), dtype=np.float32),
            4,
            1,
            1,
            2,
            -1.0,
            1.0,
        )


@pytest.mark.parametrize("shape", [(0,), (2, 3, 0)])
def test_empty_feature_dim_clean_value_error(shape):
    """Empty feature dim (D_in == 0) must raise a clean ValueError for any ndim."""
    x = mx.zeros(shape, dtype=mx.float32)
    w = mx.zeros((1, 4, 2), dtype=mx.float32)
    with pytest.raises(ValueError, match="Input feature dim must be >= 1"):
        relu_kan(x, w, None, None, k=2)


@pytest.mark.parametrize("backend_pair", [("gemm", "fused")])
def test_relu_base_act_nan_grad_parity(backend_pair):
    """base_act='relu' must propagate NaN gradients identically on gemm and fused backends."""
    x = mx.array([[float("nan"), -1.0, 0.5, 1.0]], dtype=mx.float32)
    w_base = mx.ones((4, 2), dtype=mx.float32)
    centers = mx.linspace(-1.0, 1.0, 4, dtype=mx.float32)
    inv_scale = mx.ones((4,), dtype=mx.float32)
    w_rbf = mx.zeros((4, 4, 2), dtype=mx.float32)

    g_gemm = mx.grad(
        lambda z: mx.sum(rbf_kan(z, centers, inv_scale, w_rbf, w_base, None, base_act="relu", backend=backend_pair[0]))
    )(x)
    g_fused = mx.grad(
        lambda z: mx.sum(rbf_kan(z, centers, inv_scale, w_rbf, w_base, None, base_act="relu", backend=backend_pair[1]))
    )(x)
    mx.eval(g_gemm, g_fused)
    g1, g2 = np.asarray(g_gemm), np.asarray(g_fused)
    assert np.isnan(g1[0, 0]) and np.isnan(g2[0, 0])
    np.testing.assert_allclose(g1[0, 1:], g2[0, 1:], atol=1e-6, rtol=1e-6)

    # Also verify poly_kan and fourier_kan fused vs gemm
    coef = mx.zeros((4, 3, 2), dtype=mx.float32)
    gp1 = mx.grad(lambda z: mx.sum(poly_kan(z, coef, w_base, None, base_act="relu", backend="gemm")))(x)
    gp2 = mx.grad(lambda z: mx.sum(poly_kan(z, coef, w_base, None, base_act="relu", backend="fused")))(x)
    mx.eval(gp1, gp2)
    assert np.isnan(np.asarray(gp1)[0, 0]) and np.isnan(np.asarray(gp2)[0, 0])

    w_fourier = mx.zeros((4, 6, 2), dtype=mx.float32)
    gf1 = mx.grad(lambda z: mx.sum(fourier_kan(z, w_fourier, w_base, None, base_act="relu", backend="gemm")))(x)
    gf2 = mx.grad(lambda z: mx.sum(fourier_kan(z, w_fourier, w_base, None, base_act="relu", backend="fused")))(x)
    mx.eval(gf1, gf2)
    assert np.isnan(np.asarray(gf1)[0, 0]) and np.isnan(np.asarray(gf2)[0, 0])


def test_grkan_empty_batch_wrong_in_features_raises():
    """GRKANLayer must validate in_features even when B == 0."""
    layer = GRKANLayer(8, 4, num_groups=4)
    with pytest.raises(ValueError, match="last dim 8"):
        layer(mx.zeros((0, 16), dtype=mx.float32))


def test_multkan_preserves_numpy_float16_dtype():
    """MultKANLayer must preserve np.float16 input dtype like all other layers."""
    layer = MultKANLayer(4, 2, 1, variant="bspline", dtype=mx.float16)
    x_np = np.ones((3, 4), dtype=np.float16)
    y = layer(x_np)
    mx.eval(y)
    assert y.dtype == mx.float16
    assert y.shape == (3, 3)


def test_bspline_and_kan_set_dtype_preserves_float32_grid():
    """set_dtype(float16/bfloat16) must keep BSplineKANLayer.grid exact in float32."""
    layer = BSplineKANLayer(2, 2, grid_size=20, grid_range=(100.0, 101.0))
    orig_grid = np.asarray(layer.grid).copy()
    layer.set_dtype(mx.float16)
    assert layer.w_spl.dtype == mx.float16
    assert layer.grid.dtype == mx.float32
    np.testing.assert_array_equal(np.asarray(layer.grid), orig_grid)
    assert np.all(np.diff(np.asarray(layer.grid), axis=-1) > 0.0)

    model = KAN([2, 4, 2], variant="bspline", grid_size=20, grid_range=(100.0, 101.0))
    orig_g0 = np.asarray(model.layers[0].grid).copy()
    model.set_dtype(mx.float16)
    assert model.layers[0].w_spl.dtype == mx.float16
    assert model.layers[0].grid.dtype == mx.float32
    np.testing.assert_array_equal(np.asarray(model.layers[0].grid), orig_g0)


def test_regularization_loss_excludes_geometry_and_norm_params():
    """regularization_loss must not penalize scale, mu, norm.weight, centers, or inv_scale."""
    wav = WavKANLayer(4, 3, base_activation=None)
    wav.w_wav = mx.zeros_like(wav.w_wav)
    wav.scale = mx.ones_like(wav.scale) * 2.5
    wav.mu = mx.ones_like(wav.mu) * 3.0
    reg_wav = wav.regularization_loss(l1_weight=1.0, entropy_weight=0.5)
    mx.eval(reg_wav)
    assert float(reg_wav.item()) == 0.0

    fast = FastKANLayer(4, 3, num_grids=6, use_layernorm=True, learn_grid=True, base_activation=None)
    fast.w_rbf = mx.zeros_like(fast.w_rbf)
    reg_fast = fast.regularization_loss(l1_weight=1.0, entropy_weight=0.5)
    mx.eval(reg_fast)
    assert float(reg_fast.item()) == 0.0

    # GRKANLayer rational.a / b and weight must still be regularized
    gr = GRKANLayer(4, 3, num_groups=2)
    reg_gr = gr.regularization_loss(l1_weight=1.0, entropy_weight=0.1)
    mx.eval(reg_gr)
    assert float(reg_gr.item()) > 0.0


def test_amx_metal_dtype_parity_with_wider_norm():
    """AMX and Metal backends must return identical dtypes when self.norm is wider than weights."""
    x = mx.random.normal((4, 4)).astype(mx.float16)

    lut = mx.ones((4, 16, 3), dtype=mx.float16)
    norm_f32 = nn.LayerNorm(4)  # float32
    b_metal = BakedLUTKANLayer(lut, norm=norm_f32, backend="metal")
    b_amx = BakedLUTKANLayer(lut, norm=norm_f32, backend="amx")
    y_m = b_metal(x)
    y_a = b_amx(x)
    mx.eval(y_m, y_a)
    assert y_m.dtype == y_a.dtype == mx.float32

    f_metal = FastKANLayer(4, 3, num_grids=6, use_layernorm=True, dtype=mx.float16, backend="auto")
    f_metal.norm.set_dtype(mx.float32)
    f_amx = FastKANLayer(4, 3, num_grids=6, use_layernorm=True, dtype=mx.float16, backend="amx")
    f_amx.norm.set_dtype(mx.float32)
    ym_f = f_metal(x)
    ya_f = f_amx(x)
    mx.eval(ym_f, ya_f)
    assert ym_f.dtype == ya_f.dtype == mx.float32


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("kan_attention", [False, True])
def test_attention_and_katblock_fp16_bf16_with_f32_additive_mask(dtype, kan_attention):
    """KANAttention and KATBlock in fp16/bf16 must accept float32 additive masks cleanly."""
    mx.random.seed(7)
    B, T, D = 2, 6, 16
    x = mx.random.normal((B, T, D)).astype(dtype)
    mask_f32 = nn.MultiHeadAttention.create_additive_causal_mask(T)
    assert mask_f32.dtype == mx.float32

    blk = KATBlock(D, num_heads=4, num_groups=4, kan_attention=kan_attention, dtype=dtype)
    y = blk(x, mask=mask_f32)
    mx.eval(y)
    assert y.shape == (B, T, D)
    assert y.dtype == dtype
    assert np.all(np.isfinite(np.asarray(y.astype(mx.float32))))

    # Also check gradient flow
    loss_and_grad = nn.value_and_grad(blk, lambda m, inp: mx.mean(m(inp, mask=mask_f32) ** 2))
    loss, grads = loss_and_grad(blk, x)
    mx.eval(loss, grads)
    assert np.isfinite(float(loss.item()))

    if kan_attention:
        attn = KANAttention(D, num_heads=4, num_groups=4, dtype=dtype)
        ya = attn(x, mask=mask_f32)
        mx.eval(ya)
        assert ya.shape == (B, T, D)
        assert ya.dtype == dtype
        assert np.all(np.isfinite(np.asarray(ya.astype(mx.float32))))


def test_empty_batch_base_act_and_eval_edges_metal_debug_safe():
    """Empty batches must not dispatch 0-thread Metal kernels (clean under MTL_DEBUG_LAYER=1)."""
    from mlx_kans.kernels.functional import _apply_base_act_mlx

    empty = mx.zeros((0, 4), dtype=mx.float32)
    for act_id in range(6):
        out = _apply_base_act_mlx(empty, act_id)
        mx.eval(out)
        assert out.shape == (0, 4)

    for variant in ("bspline", "fast", "faster", "relu", "cheby1", "fourier", "wav", "rational"):
        layer = KAN([4, 3], variant=variant).layers[0]
        eb = layer.eval_edges_batch(empty)
        mx.eval(eb)
        assert eb.shape == (0, 3, 4)


def test_noncontiguous_and_lifecycle_save_load_bake(tmp_path):
    """Non-contiguous views and train -> extend_grid -> set_dtype -> save/load -> bake lifecycle."""
    mx.random.seed(99)
    model = KAN([3, 7, 2], variant="bspline", grid_size=4, spline_order=3)
    base = mx.random.uniform(-1.0, 1.0, shape=(32, 7))
    x_nc = base[::-1, ::2][:, :3]  # reversed + strided non-contiguous view
    y_m = model(x_nc)
    y_a = model.forward_amx(x_nc)
    mx.eval(y_m)
    np.testing.assert_allclose(np.asarray(y_m), y_a, atol=2e-4, rtol=2e-4)

    model.update_grid(x_nc)
    model.extend_grid(new_grid_size=8, x=x_nc)
    model.set_dtype(mx.float16)
    out_before = model(x_nc.astype(mx.float16))
    mx.eval(out_before)

    ckpt = str(tmp_path / "kan.safetensors")
    model.save_weights(ckpt)
    model2 = KAN([3, 7, 2], variant="bspline", grid_size=8, spline_order=3, dtype=mx.float16)
    model2.load_weights(ckpt)
    out_after = model2(x_nc.astype(mx.float16))
    mx.eval(out_after)
    np.testing.assert_allclose(
        np.asarray(out_before.astype(mx.float32)),
        np.asarray(out_after.astype(mx.float32)),
        atol=1e-5,
        rtol=1e-5,
    )

    baked = model2.compile_for_inference(lut_size=128, calibration_x=x_nc.astype(mx.float16), dtype=mx.float16)
    out_baked = baked(x_nc.astype(mx.float16))
    mx.eval(out_baked)
    assert out_baked.dtype == mx.float16
    assert np.all(np.isfinite(np.asarray(out_baked.astype(mx.float32))))
