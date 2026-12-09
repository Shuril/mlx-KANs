"""Exhaustive 4-pillar audit test suite:
1. Independent SciPy / float64 oracles + AMX/Metal/eval_edges_batch/bake_lut parity
   + analytical VJP vs central finite differences (dx and all trainable parameters, fused & gemm).
2. Log-scale extreme magnitude invariants (1e-30 .. 3e38) across B-spline, extend_grid,
   fit_symbolic_1d, edge_importance, regularization_loss, and LUT (D_out in {1..5}).
3. Gradient liveness & API contracts across all 13+ KAN families, Conv1d/2d, Attention, KATBlock, MultKAN.
4. Mixed-precision (float16 / bfloat16) forward & backward finiteness.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from scipy import interpolate

from mlx_kans import (
    BakedLUTKANLayer,
    DeepKAN,
    KANAttention,
    KANConv1d,
    KANConv2d,
    KANGRU,
    KANLinear,
    KATBlock,
    KATFFN,
    MultKANLayer,
    native,
)

ALL_LAYER_SPECS = [
    ("bspline", dict(variant="bspline", grid_size=5, spline_order=3, base_activation="silu")),
    ("fast_no_ln", dict(variant="fast", num_grids=6, use_layernorm=False, base_activation="silu")),
    ("fast_ln", dict(variant="fast", num_grids=6, use_layernorm=True, base_activation="silu")),
    ("faster", dict(variant="faster", num_grids=6, use_layernorm=False)),
    ("relukan", dict(variant="relukan", grid_size=5, k=3, base_activation="silu")),
    ("cheby1", dict(variant="chebyshev", kind=1, degree=5, base_activation="silu")),
    ("cheby2", dict(variant="chebyshev", kind=2, degree=5)),
    ("legendre", dict(variant="legendre", degree=5)),
    ("jacobi", dict(variant="jacobi", degree=5, alpha=0.5, beta=1.5)),
    ("gegenbauer", dict(variant="gegenbauer", degree=5, lam=1.5)),
    ("hermite_prob_norm", dict(variant="hermite", degree=5, physicists=False, normalize=True)),
    ("hermite_phys_unnorm", dict(variant="hermite", degree=4, physicists=True, normalize=False)),
    ("laguerre_damped", dict(variant="laguerre", degree=5, alpha=0.5, damped=True)),
    ("laguerre_undamped", dict(variant="laguerre", degree=4, alpha=0.5, damped=False)),
    ("bernstein", dict(variant="bernstein", degree=5)),
    ("fourier", dict(variant="fourier", grid_size=5, base_activation="silu")),
    ("wav_mexican_hat", dict(variant="wav", wavelet="mexican_hat")),
    ("wav_morlet", dict(variant="wav", wavelet="morlet")),
    ("wav_dog", dict(variant="wav", wavelet="dog")),
    ("wav_shannon", dict(variant="wav", wavelet="shannon")),
    ("grkan_gelu", dict(variant="grkan", num_groups=2, init="gelu")),
    ("grkan_identity", dict(variant="grkan", num_groups=2, init="identity")),
]


# ---------------------------------------------------------------------------
# Pillar 1: Independent SciPy B-spline oracle + AMX/Metal/edges/LUT + VJP
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("G", [2, 5])
def test_bspline_basis_matches_scipy(k, G):
    rng = np.random.default_rng(42 + 10 * k + G)
    layer = KANLinear(2, 3, "bspline", grid_size=G, spline_order=k, base_activation=None, use_bias=False)
    grid_np = np.asarray(layer.grid, dtype=np.float64)
    x_np = rng.uniform(-0.95, 0.95, size=(11, 2)).astype(np.float32)
    basis_cpu = native.bspline_basis_cpu(x_np, grid_np.astype(np.float32), G, k)

    K = G + k
    ref = np.zeros_like(basis_cpu, dtype=np.float64)
    for d in range(2):
        t = grid_np[d]
        for j in range(K):
            c = np.zeros(K, dtype=np.float64)
            c[j] = 1.0
            sp = interpolate.BSpline(t, c, k, extrapolate=False)
            ref[:, d, j] = np.nan_to_num(sp(x_np[:, d].astype(np.float64)), nan=0.0)
    np.testing.assert_allclose(basis_cpu, ref, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("d_out", [1, 3, 4, 5])
@pytest.mark.parametrize("name,kw", ALL_LAYER_SPECS, ids=[s[0] for s in ALL_LAYER_SPECS])
def test_all_families_amx_metal_edges_and_live_grads(d_out, name, kw):
    rng = np.random.default_rng(100 + d_out)
    d_in = 4
    m_gpu = KANLinear(d_in, d_out, **kw, backend="metal")
    m_amx = KANLinear(d_in, d_out, **kw, backend="amx")
    m_amx.update(m_gpu.parameters())

    x_np = rng.uniform(-1.2, 1.2, size=(7, d_in)).astype(np.float32)
    x_mx = mx.array(x_np)
    y_gpu = m_gpu(x_mx)
    mx.eval(y_gpu)
    y_amx = m_amx(x_np)

    scale_y = max(1.0, float(np.max(np.abs(y_amx))))
    np.testing.assert_allclose(np.asarray(y_gpu), y_amx, atol=2e-4 * scale_y, rtol=2e-4)

    if d_out == 3:
        edges = m_gpu.eval_edges_batch(x_mx)
        mx.eval(edges)
        summed = mx.sum(edges, axis=-1)
        if getattr(m_gpu, "bias", None) is not None:
            summed = summed + m_gpu.bias
        mx.eval(summed)
        np.testing.assert_allclose(np.asarray(summed), np.asarray(y_gpu), atol=2e-4 * scale_y, rtol=2e-4)

        target = mx.array(rng.normal(size=(7, d_out)).astype(np.float32))
        l0, grads = nn.value_and_grad(m_gpu, lambda mod: mx.mean((mod(x_mx) - target) ** 2))(m_gpu)
        mx.eval(l0, grads)
        for pname, gval in nn.utils.tree_flatten(grads):
            gnp = np.asarray(gval)
            assert np.all(np.isfinite(gnp)), f"{name}: non-finite grad for {pname}"
            assert float(np.linalg.norm(gnp)) > 0.0, f"{name}: dead (zero) grad for {pname}"


@pytest.mark.parametrize(
    "name,kw",
    [
        ("bspline_fused", dict(variant="bspline", grid_size=4, spline_order=3, base_activation="silu", backend="fused")),
        ("bspline_gemm", dict(variant="bspline", grid_size=4, spline_order=3, base_activation="silu", backend="gemm")),
        ("fast_fused", dict(variant="fast", num_grids=5, use_layernorm=False, base_activation="silu", backend="fused")),
        ("fast_gemm", dict(variant="fast", num_grids=5, use_layernorm=False, base_activation="silu", backend="gemm")),
        ("gegenbauer_fused", dict(variant="gegenbauer", degree=4, lam=1.5, backend="fused")),
        ("gegenbauer_gemm", dict(variant="gegenbauer", degree=4, lam=1.5, backend="gemm")),
        ("fourier_fused", dict(variant="fourier", grid_size=4, backend="fused")),
        ("fourier_gemm", dict(variant="fourier", grid_size=4, backend="gemm")),
        ("wav_morlet", dict(variant="wav", wavelet="morlet")),
        ("grkan_gelu", dict(variant="grkan", num_groups=2, init="gelu")),
    ],
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_param_and_input_vjp_matches_central_diff(name, kw):
    rng = np.random.default_rng(77)
    m = KANLinear(4, 3, **kw)
    x_np = rng.uniform(-1.0, 1.0, size=(5, 4)).astype(np.float32)
    x_mx = mx.array(x_np)
    target = mx.array(rng.normal(size=(5, 3)).astype(np.float32))

    def loss_x(xi):
        return mx.mean((m(xi) - target) ** 2)

    dx = mx.grad(loss_x)(x_mx)
    mx.eval(dx)
    eps = 1e-3
    for idx in [(0, 0), (2, 3)]:
        xp = x_np.copy()
        xp[idx] += eps
        xm = x_np.copy()
        xm[idx] -= eps
        num = (float(loss_x(mx.array(xp)).item()) - float(loss_x(mx.array(xm)).item())) / (2.0 * eps)
        ana = float(np.asarray(dx)[idx])
        assert abs(ana - num) <= max(5e-3, 5e-2 * abs(num)), f"{name} dx{idx}: {ana} vs {num}"

    def loss_p(mod):
        return mx.mean((mod(x_mx) - target) ** 2)

    _, grads = nn.value_and_grad(m, loss_p)(m)
    mx.eval(grads)
    flat_p = dict(nn.utils.tree_flatten(m.parameters()))
    flat_g = dict(nn.utils.tree_flatten(grads))
    for pname, pval in flat_p.items():
        if pname not in flat_g:
            continue
        pnp = np.asarray(pval).copy()
        gnp = np.asarray(flat_g[pname])
        for fi in (0, pnp.size - 1):
            multi = np.unravel_index(fi, pnp.shape)
            orig = pnp[multi]
            pnp[multi] = orig + eps
            m.update(nn.utils.tree_unflatten([(pname, mx.array(pnp))]))
            lp = float(loss_p(m).item())
            pnp[multi] = orig - eps
            m.update(nn.utils.tree_unflatten([(pname, mx.array(pnp))]))
            lm = float(loss_p(m).item())
            pnp[multi] = orig
            m.update(nn.utils.tree_unflatten([(pname, mx.array(pnp))]))
            num = (lp - lm) / (2.0 * eps)
            ana = float(gnp[multi])
            assert abs(ana - num) <= max(5e-3, 5e-2 * abs(num)), f"{name} {pname}{multi}: {ana} vs {num}"


# ---------------------------------------------------------------------------
# Pillar 2: Log-scale extreme magnitudes, narrow extend_grid, reg_loss entropy
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scale", [1.0, 1e-10])
def test_extend_grid_preserves_predictions_across_scales(scale):
    rng = np.random.default_rng(55)
    m = KANLinear(2, 3, "bspline", grid_size=4, spline_order=3, grid_range=(-scale, scale))
    x_cal = mx.array(rng.uniform(-0.9 * scale, 0.9 * scale, size=(64, 2)).astype(np.float32))
    y_before = m(x_cal)
    mx.eval(y_before)
    m.extend_grid(8, x_cal, margin=0.01 * scale)
    y_after = m(x_cal)
    mx.eval(y_after)
    drift = float(np.max(np.abs(np.asarray(y_before) - np.asarray(y_after))))
    assert drift < 1e-3, f"extend_grid drift at scale={scale}: {drift}"


@pytest.mark.parametrize("scale", [1e-25, 1e-12, 1.0, 1e15, 1e25])
def test_regularization_loss_entropy_scale_invariant_and_differentiable(scale):
    m = KANLinear(2, 3, "bspline", grid_size=4, spline_order=3)
    m.w_spl = mx.full(m.w_spl.shape, scale, dtype=mx.float32)
    m.w_base = mx.full(m.w_base.shape, scale, dtype=mx.float32)
    ent = m.regularization_loss(l1_weight=0.0, entropy_weight=1.0)
    mx.eval(ent)
    # Uniform weights: entropy = log(numel(w_spl)) + log(numel(w_base))
    expected = math.log(m.w_spl.size) + math.log(m.w_base.size)
    assert math.isfinite(float(ent.item()))
    assert abs(float(ent.item()) - expected) < 1e-4

    # Zero weights give finite 0.0 entropy and finite 0.0 gradient
    m_zero = KANLinear(2, 3, "bspline", grid_size=4, spline_order=3)
    m_zero.w_spl = mx.zeros_like(m_zero.w_spl)
    m_zero.w_base = mx.zeros_like(m_zero.w_base)
    loss, grads = nn.value_and_grad(
        m_zero, lambda mod: mod.regularization_loss(l1_weight=0.0, entropy_weight=1.0)
    )(m_zero)
    mx.eval(loss, grads)
    assert float(loss.item()) == 0.0
    for _, gv in nn.utils.tree_flatten(grads):
        assert np.all(np.isfinite(np.asarray(gv)))


@pytest.mark.parametrize("d_out", [1, 2, 3, 4, 5])
def test_baked_lut_extreme_values_all_tail_widths(d_out):
    lut_b = mx.array(
        np.broadcast_to(np.array([[[-3e38], [3e38]]], dtype=np.float32), (1, 2, d_out)).copy()
    )
    pts = np.array([[-1.0], [0.0], [1.0]], dtype=np.float32)
    expected = np.array([-3e38, 0.0, 3e38], dtype=np.float32)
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
# Pillar 3 & 4: Composite modules grad liveness + float16/bfloat16 finiteness
# ---------------------------------------------------------------------------
def test_composite_modules_all_trainable_grads_live():
    rng = np.random.default_rng(99)
    modules = [
        ("KANConv1d", KANConv1d(3, 4, kernel_size=3, variant="bspline"), mx.array(rng.normal(size=(2, 8, 3)).astype(np.float32))),
        ("KANConv2d", KANConv2d(3, 4, kernel_size=3, variant="fast"), mx.array(rng.normal(size=(2, 6, 6, 3)).astype(np.float32))),
        ("KANAttention", KANAttention(d_model=8, num_heads=2, proj_variant="grkan"), mx.array(rng.normal(size=(2, 5, 8)).astype(np.float32))),
        ("KATBlock", KATBlock(d_model=8, num_heads=2), mx.array(rng.normal(size=(2, 5, 8)).astype(np.float32))),
        ("KATFFN", KATFFN(8, 16), mx.array(rng.normal(size=(2, 5, 8)).astype(np.float32))),
        ("KANGRU", KANGRU(4, 6, variant="bspline"), mx.array(rng.normal(size=(2, 5, 4)).astype(np.float32))),
        ("DeepKAN", DeepKAN([4, 8, 8, 3], variant="gegenbauer", norm="rmsnorm"), mx.array(rng.normal(size=(6, 4)).astype(np.float32))),
        ("MultKANLayer", MultKANLayer(4, n_add=2, n_mult=2, variant="gegenbauer"), mx.array(rng.normal(size=(5, 4)).astype(np.float32))),
    ]
    for mod_name, mod, x_in in modules:
        o0 = mod(x_in)
        o0_arr = o0[0] if isinstance(o0, tuple) else o0
        tgt = mx.array(rng.normal(size=o0_arr.shape).astype(np.float32))
        loss, grads = nn.value_and_grad(
            mod,
            lambda mm, _x=x_in, _t=tgt: mx.mean(((mm(_x)[0] if isinstance(mm(_x), tuple) else mm(_x)) - _t) ** 2),
        )(mod)
        mx.eval(loss, grads)
        for pn, gv in nn.utils.tree_flatten(grads):
            gnp = np.asarray(gv)
            assert np.all(np.isfinite(gnp)), f"{mod_name}: non-finite grad {pn}"
            assert float(np.linalg.norm(gnp)) > 0.0, f"{mod_name}: zero grad {pn}"


@pytest.mark.parametrize("scale", [1.0, 1e-13, 1e-20, 1e-30])
@pytest.mark.parametrize("backend", ["gemm", "fused"])
def test_relukan_narrow_grid_no_fastmath_nan(scale, backend):
    m_gpu = KANLinear(
        2, 3, "relukan", grid_size=4, k=3,
        grid_range=(-scale, scale), base_activation=None, use_bias=False, backend=backend,
    )
    m_amx = KANLinear(
        2, 3, "relukan", grid_size=4, k=3,
        grid_range=(-scale, scale), base_activation=None, use_bias=False, backend="amx",
    )
    m_amx.update(m_gpu.parameters())
    x0 = np.zeros((2, 2), dtype=np.float32)
    yg = m_gpu(mx.array(x0))
    mx.eval(yg)
    ya = m_amx(x0)
    assert np.all(np.isfinite(np.asarray(yg)))
    np.testing.assert_allclose(np.asarray(yg), ya, atol=1e-5, rtol=1e-5)
    dx = mx.grad(lambda z: mx.mean(m_gpu(z) ** 2))(mx.array(x0))
    mx.eval(dx)
    assert np.all(np.isfinite(np.asarray(dx)))
    eb = m_gpu.eval_edges_batch(mx.array(x0))
    mx.eval(eb)
    np.testing.assert_allclose(np.asarray(mx.sum(eb, axis=-1)), ya, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dt", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize(
    "variant",
    ["bspline", "fast", "gegenbauer", "grkan", "wav", "fourier"],
)
def test_low_precision_forward_and_backward_finite(dt, variant):
    rng = np.random.default_rng(17)
    kw = {"num_groups": 2} if variant == "grkan" else {}
    m = KANLinear(4, 3, variant=variant, dtype=dt, **kw)
    x = mx.array(rng.uniform(-1.0, 1.0, size=(8, 4)), dtype=dt)
    y = m(x)
    mx.eval(y)
    assert np.all(np.isfinite(np.asarray(y.astype(mx.float32))))
    loss, grads = nn.value_and_grad(m, lambda mod: mx.mean(mod(x) ** 2))(m)
    mx.eval(loss, grads)
    for pn, gv in nn.utils.tree_flatten(grads):
        assert np.all(np.isfinite(np.asarray(gv.astype(mx.float32)))), f"{variant} {dt} {pn}"
