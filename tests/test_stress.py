"""Stress tests: extreme shapes, non-contiguous inputs, fp16/bf16, +-1e4, concurrency, save/load."""

import concurrent.futures
import os
import tempfile

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn

from mlx_kans import (
    KAN,
    BernsteinKANLayer,
    BSplineKANLayer,
    ChebyKANLayer,
    GRKANLayer,
    HermiteKANLayer,
    KANConv1d,
    KANConv2d,
    KANLinear,
    KATBlock,
    LaguerreKANLayer,
    LegendreKANLayer,
)

ALL_VARIANTS = [
    "bspline", "fast", "faster", "relu", "cheby1", "cheby2",
    "jacobi", "legendre", "gegenbauer", "hermite_prob", "hermite_phys",
    "laguerre", "bernstein", "fourier", "wav", "rational",
]


def test_stress_bspline_k_and_G():
    for k in [1, 2, 3, 4, 5, 7, 10, 15]:
        for G in [1, 5, 32]:
            layer = BSplineKANLayer(5, 7, grid_size=G, spline_order=k)
            x_np = np.random.default_rng(k * 100 + G).uniform(-1.2, 1.2, (9, 5)).astype(np.float32)
            x = mx.array(x_np)
            y_m = layer(x)
            val, grads = nn.value_and_grad(layer, lambda m, inp=x: m(inp).sum())(layer)
            mx.eval(y_m, val, grads)
            assert np.isfinite(np.asarray(y_m)).all()
            y_a = layer.forward_amx(x_np)
            np.testing.assert_allclose(y_a, np.asarray(y_m), rtol=2e-4, atol=2e-4)


def test_stress_shapes_and_noncontiguous_inputs():
    for v in ALL_VARIANTS:
        for b_shape, d_in, d_out in [((1,), 1, 1), ((1,), 37, 53), ((2, 3, 4), 13, 7)]:
            layer = KANLinear(d_in, d_out, variant=v)
            full_np = np.random.default_rng(1).uniform(-0.8, 0.8, size=(*b_shape, d_in * 2)).astype(np.float32)
            x_nc_np = full_np[..., ::2]
            x_nc_mx = mx.array(full_np)[..., ::2]

            y_m = layer(x_nc_mx)
            _, g = nn.value_and_grad(layer, lambda m, inp=x_nc_mx: m(inp).sum())(layer)
            mx.eval(y_m, g)
            assert y_m.shape == (*b_shape, d_out)
            assert np.isfinite(np.asarray(y_m)).all()

            y_a = layer.forward_amx(x_nc_np)
            assert y_a.shape == (*b_shape, d_out)
            np.testing.assert_allclose(y_a, np.asarray(y_m), rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
def test_stress_mixed_precision_all_variants(dtype):
    for v in ALL_VARIANTS:
        layer = KANLinear(8, 12, variant=v, dtype=dtype)
        x = mx.random.uniform(-0.8, 0.8, shape=(8, 8)).astype(dtype)
        y = layer(x)
        val, g = nn.value_and_grad(layer, lambda m, inp=x: m(inp).sum())(layer)
        mx.eval(y, val, g)
        assert y.dtype == dtype
        assert np.isfinite(np.asarray(y.astype(mx.float32))).all()


def test_stress_extreme_values_and_constant_grid():
    x_const = mx.ones((32, 6)) * 3.14159
    layer = BSplineKANLayer(6, 8, grid_size=5, spline_order=3)
    layer.update_grid(x_const)
    layer.extend_grid(10, x=x_const)
    y = layer(x_const)
    mx.eval(y)
    assert np.isfinite(np.asarray(y)).all()

    x_big = mx.array(np.array([[-1e4, 1e4, 0.0, -1e-7, 1e-7, 50.0]], dtype=np.float32))
    bounded = [
        "bspline", "fast", "faster", "relu", "cheby1", "cheby2",
        "jacobi", "legendre", "laguerre", "bernstein", "fourier", "wav", "rational",
    ]
    for v in bounded:
        mod = KANLinear(6, 6, variant=v)
        yb = mod(x_big)
        mx.eval(yb)
        assert np.isfinite(np.asarray(yb)).all(), f"{v} non-finite on extreme input (Metal)"
        ya = mod.forward_amx(np.asarray(x_big))
        assert np.isfinite(ya).all(), f"{v} non-finite on extreme input (AMX)"


def test_stress_high_polynomial_and_custom_rational_degrees():
    x_np = np.random.default_rng(5).uniform(-0.9, 0.9, (8, 6)).astype(np.float32)
    x = mx.array(x_np)
    for cls in [ChebyKANLayer, LegendreKANLayer, BernsteinKANLayer, HermiteKANLayer, LaguerreKANLayer]:
        for deg in [1, 16, 32]:
            layer = cls(6, 4, degree=deg)
            y = layer(x)
            _, g = nn.value_and_grad(layer, lambda m: m(x).sum())(layer)
            mx.eval(y, g)
            ya = layer.forward_amx(x_np)
            assert np.isfinite(np.asarray(y)).all()
            assert np.isfinite(ya).all()

    for m_d, n_d in [(2, 1), (3, 2), (7, 6)]:
        g_layer = GRKANLayer(6, 5, num_groups=3, m_degree=m_d, n_degree=n_d, init="identity")
        y = g_layer(x)
        _, gr = nn.value_and_grad(g_layer, lambda m: m(x).sum())(g_layer)
        mx.eval(y, gr)
        ya = g_layer.forward_amx(x_np)
        np.testing.assert_allclose(ya, np.asarray(y), rtol=1e-4, atol=1e-4)


def test_stress_save_load_weights_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        p1 = os.path.join(td, "kan.safetensors")
        p2 = os.path.join(td, "baked.safetensors")
        m1 = KAN([4, 8, 3], variant="bspline", grid_size=6, spline_order=3)
        x = mx.random.uniform(-2.0, 2.0, (32, 4))
        m1.update_grid(x)
        y1 = m1(x)
        mx.eval(y1)
        m1.save_weights(p1)

        m2 = KAN([4, 8, 3], variant="bspline", grid_size=6, spline_order=3)
        m2.load_weights(p1)
        y2 = m2(x)
        mx.eval(y2)
        np.testing.assert_allclose(np.asarray(y2), np.asarray(y1), rtol=1e-6, atol=1e-6)

        b1 = m1.compile_for_inference(lut_size=128, calibration_x=x)
        yb1 = b1(x)
        mx.eval(yb1)
        b1.save_weights(p2)
        b2 = m2.compile_for_inference(lut_size=128, calibration_x=x)
        b2.load_weights(p2)
        yb2 = b2(x)
        mx.eval(yb2)
        np.testing.assert_allclose(np.asarray(yb2), np.asarray(yb1), rtol=1e-6, atol=1e-6)


def test_stress_multithreaded_amx_concurrency():
    models = [
        KAN([16, 32, 16], variant="bspline", grid_size=8, spline_order=3),
        KAN([16, 32, 16], variant="cheby1", degree=6),
        KAN([16, 32, 16], variant="fast", num_grids=8),
        KAN([16, 32, 16], variant="rational", num_groups=4),
    ]
    x_ref = np.random.default_rng(123).normal(0, 1.0, (12, 16)).astype(np.float32)
    refs = []
    for m in models:
        mx.eval(m.parameters())
        refs.append(m.forward_amx(x_ref))

    def worker(tid):
        m = models[tid % len(models)]
        ref = refs[tid % len(models)]
        for _ in range(100):
            out = m.forward_amx(x_ref)
            np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for f in [ex.submit(worker, i) for i in range(8)]:
            f.result()


def test_stress_complex_modules_conv_kat_mixed():
    c2 = KANConv2d(3, 5, kernel_size=(3, 2), stride=(2, 1), padding=(1, 0), dilation=(2, 1), variant="bspline", grid_size=4)
    x2 = mx.random.normal((2, 11, 9, 3))
    y2 = c2(x2)
    _, g2 = nn.value_and_grad(c2, lambda m: m(x2).sum())(c2)
    mx.eval(y2, g2)
    assert np.isfinite(np.asarray(y2)).all()

    c1 = KANConv1d(4, 6, kernel_size=3, stride=2, padding=2, dilation=2, variant="fourier", grid_size=4)
    x1 = mx.random.normal((2, 15, 4))
    y1 = c1(x1)
    _, g1 = nn.value_and_grad(c1, lambda m: m(x1).sum())(c1)
    mx.eval(y1, g1)
    assert np.isfinite(np.asarray(y1)).all()

    kb = KATBlock(d_model=16, num_heads=4, kan_attention=True, ffn_variant="fast")
    xt = mx.random.normal((2, 7, 16))
    mask = nn.MultiHeadAttention.create_additive_causal_mask(7)
    yt = kb(xt, mask=mask)
    _, gt = nn.value_and_grad(kb, lambda m: m(xt, mask=mask).sum())(kb)
    mx.eval(yt, gt)
    assert yt.shape == (2, 7, 16) and np.isfinite(np.asarray(yt)).all()

    m = KAN([4, 6, 6, 2], variant=["bspline", "cheby1", "fast"], norm="rmsnorm", residual=True)
    xm = mx.random.uniform(-1, 1, (16, 4))
    ym = m(xm)
    _, gm = nn.value_and_grad(m, lambda mod: mod(xm).sum())(m)
    mx.eval(ym, gm)
    l1, l2 = m.layers[0].edge_scores(xm)
    assert l1.shape == (6, 4) and l2.shape == (6, 4)
    sym = m.symbolic_summary(x_range=(-1.0, 1.0), n_samples=50, top_k=1)
    assert len(sym) == 3


def test_stress_no_bias_no_base_and_fused_backends():
    for v in ALL_VARIANTS:
        kw = {"use_bias": False}
        if v not in ("rational", "kat"):
            kw["base_activation"] = None
        for B in (2, 16):
            layer = KANLinear(8, 10, variant=v, **kw)
            x_np = np.random.default_rng(B).uniform(-0.8, 0.8, (B, 8)).astype(np.float32)
            x = mx.array(x_np)
            y = layer(x)
            val, g = nn.value_and_grad(layer, lambda m, inp=x: m(inp).sum())(layer)
            mx.eval(y, val, g)
            ya = layer.forward_amx(x_np)
            np.testing.assert_allclose(ya, np.asarray(y), rtol=2e-4, atol=2e-4)

            baked = layer.bake_lut(lut_size=256, x_range=(-1.2, 1.2), interp="cubic")
            yb = baked(x)
            mx.eval(yb)
            yba = baked.forward_amx(x_np)
            np.testing.assert_allclose(yba, np.asarray(yb), rtol=2e-4, atol=2e-4)

            if v in ("bspline", "fast", "faster", "relu", "cheby1", "fourier"):
                lf = KANLinear(8, 10, variant=v, backend="fused", **kw)
                yf = lf(x)
                vf, gf = nn.value_and_grad(lf, lambda m, inp=x: m(inp).sum())(lf)
                mx.eval(yf, vf, gf)
                assert np.isfinite(np.asarray(yf)).all()


def test_stress_learnable_rbf_and_bspline_grid_edge_cases():
    import mlx.optimizers as optim

    from mlx_kans import FasterKANLayer, FastKANLayer

    for cls in (FastKANLayer, FasterKANLayer):
        for per_in in (False, True):
            for B in (2, 16):
                layer = cls(6, 8, num_grids=6, learn_grid=True, per_input_grid=per_in)
                opt = optim.AdamW(learning_rate=1e-2)
                x = mx.random.normal((B, 6))
                tgt = mx.random.normal((B, 8))
                c_before = np.asarray(layer.centers).copy()
                lg = nn.value_and_grad(layer, lambda m, inp=x, t=tgt: mx.mean((m(inp) - t) ** 2))
                for _ in range(3):
                    loss, g = lg(layer)
                    opt.update(layer, g)
                    mx.eval(loss, layer.parameters(), opt.state)
                assert not np.allclose(np.asarray(layer.centers), c_before)

    for dt in (mx.float32, mx.float16, mx.bfloat16):
        for B in (1, 2, 16):
            layer = BSplineKANLayer(4, 5, grid_size=5, spline_order=3, dtype=dt)
            x = mx.random.uniform(-1.0, 1.0, (B, 4)).astype(dt)
            layer.update_grid(x)
            layer.extend_grid(8, x=x)
            y = layer(x)
            mx.eval(y)
            assert y.dtype == dt and np.isfinite(np.asarray(y.astype(mx.float32))).all()
            assert "grid" not in layer.trainable_parameters()


def test_stress_mx_compile_and_norm_residual_amx():
    import mlx.optimizers as optim

    for v in ("bspline", "fast", "faster", "relu", "cheby1", "fourier", "wav", "rational"):
        m = KAN([6, 8, 4], variant=v)
        opt = optim.AdamW(learning_rate=1e-2)
        x = mx.random.uniform(-0.8, 0.8, (16, 6))
        y = mx.random.normal((16, 4))
        lg = nn.value_and_grad(m, lambda mod, a, b: mx.mean((mod(a) - b) ** 2))
        state = [m.state, opt.state]

        def step(a, b, _lg=lg, _m=m, _opt=opt):
            loss, grads = _lg(_m, a, b)
            _opt.update(_m, grads)
            return loss

        compiled_step = mx.compile(step, inputs=state, outputs=state)
        l0 = float(compiled_step(x, y).item())
        for _ in range(4):
            l1 = float(compiled_step(x, y).item())
        assert np.isfinite(l0) and np.isfinite(l1)

    m_nr = KAN([8, 8, 8], variant="bspline", norm="layernorm", residual=True, dropout=0.1)
    m_nr.eval()
    x_np = np.random.default_rng(7).uniform(-0.9, 0.9, (12, 8)).astype(np.float32)
    x_mx = mx.array(x_np)
    y_gpu = m_nr(x_mx)
    mx.eval(y_gpu)
    y_amx = m_nr.forward_amx(x_np)
    np.testing.assert_allclose(y_amx, np.asarray(y_gpu), rtol=2e-4, atol=2e-4)

    baked_gpu = m_nr.compile_for_inference(lut_size=256, calibration_x=x_mx, interp="cubic", backend="metal")
    baked_amx = m_nr.compile_for_inference(lut_size=256, calibration_x=x_mx, interp="cubic", backend="amx")
    yb_gpu = baked_gpu(x_mx)
    mx.eval(yb_gpu)
    yb_amx = baked_amx.forward_amx(x_np)
    np.testing.assert_allclose(yb_amx, np.asarray(yb_gpu), rtol=2e-4, atol=2e-4)


def test_stress_conv_no_bias_fp16_b1():
    c2 = KANConv2d(3, 5, kernel_size=3, padding=0, variant="fast", use_bias=False, dtype=mx.float16)
    x2 = mx.random.normal((1, 5, 5, 3)).astype(mx.float16)
    y2 = c2(x2)
    _, g2 = nn.value_and_grad(c2, lambda m: m(x2).sum())(c2)
    mx.eval(y2, g2)
    assert y2.shape == (1, 3, 3, 5) and y2.dtype == mx.float16

    c1 = KANConv1d(3, 5, kernel_size=3, padding=0, variant="bspline", use_bias=False, dtype=mx.float16)
    x1 = mx.random.normal((1, 7, 3)).astype(mx.float16)
    y1 = c1(x1)
    _, g1 = nn.value_and_grad(c1, lambda m: m(x1).sum())(c1)
    mx.eval(y1, g1)
    assert y1.shape == (1, 5, 5) and y1.dtype == mx.float16
