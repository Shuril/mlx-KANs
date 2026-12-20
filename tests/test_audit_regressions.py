"""Regression tests covering all bugs fixed and optimizations added during the full audit."""

import threading
import traceback

import mlx.core as mx
import mlx.utils
import numpy as np
import pytest
from mlx import nn

import mlx_kans
from mlx_kans import _mlx_kans_c, kernels, native
from mlx_kans.attention import KANAttention, KATBlock
from mlx_kans.conv import KANConv1d, KANConv2d
from mlx_kans.kernels._loader import choose_tg_2d
from mlx_kans.layers import (
    BakedLUTKANLayer,
    BernsteinKANLayer,
    BSplineKANLayer,
    ChebyKANLayer,
    FasterKANLayer,
    FastKANLayer,
    FourierKANLayer,
    HermiteKANLayer,
    JacobiKANLayer,
    LaguerreKANLayer,
    LegendreKANLayer,
    MultKANLayer,
    RationalActivation,
    RationalKANLayer,
    ReLUKANLayer,
    WavKANLayer,
    _clone_norm,
)
from mlx_kans.models import KAN, BakedKAN
from mlx_kans.recurrent import KANGRU


class TestNumericalStabilityFixes:
    @pytest.mark.parametrize("grid_range", [(-1e10, 1e10), (-1e-10, 1e-10)])
    def test_relukan_extreme_grid_ranges_no_overflow_or_underflow(self, grid_range):
        lo, hi = grid_range
        layer = ReLUKANLayer(4, 3, grid_size=4, k=3, grid_range=grid_range, base_activation="silu")
        x_np = np.linspace(lo * 0.8, hi * 0.8, 12, dtype=np.float32).reshape(3, 4)
        x_mx = mx.array(x_np)

        # Metal forward
        y_metal = layer(x_mx)
        mx.eval(y_metal)
        assert mx.all(mx.isfinite(y_metal)).item()

        # Metal backward
        gx = mx.grad(lambda z: mx.sum(layer(z)))(x_mx)
        mx.eval(gx)
        assert mx.all(mx.isfinite(gx)).item()

        # AMX forward parity
        y_amx = layer.forward_amx(x_np)
        assert np.all(np.isfinite(y_amx))
        rtol = 1e-3
        atol = max(1e-4, 1e-4 * float(np.max(np.abs(np.asarray(y_metal)))))
        assert np.allclose(np.asarray(y_metal), y_amx, rtol=rtol, atol=atol)

        # eval_edge_grid and eval_edges_batch
        t = mx.linspace(lo * 0.5, hi * 0.5, 8, dtype=mx.float32)
        eg = layer.eval_edge_grid(t)
        eb = layer.eval_edges_batch(x_mx)
        mx.eval(eg, eb)
        assert mx.all(mx.isfinite(eg)).item()
        assert mx.all(mx.isfinite(eb)).item()

    def test_adaptive_grid_near_flt_max(self):
        x = np.array([[-3e38, 1e38], [3e38, -2e38], [0.0, 2.5e38]], dtype=np.float32)
        grid = np.asarray(native.compute_adaptive_grid(x, G=4, k=3, grid_eps=0.5))
        assert grid.shape == (2, 11)
        assert np.all(np.isfinite(grid))
        for d in range(2):
            assert np.all(np.diff(grid[d]) > 0), f"Knots not strictly increasing for dim {d}: {grid[d]}"

    def test_wide_range_lut_all_four_backends(self):
        rng = np.random.default_rng(7)
        D_in, L, D_out = 4, 16, 3
        lut_np = rng.normal(size=(D_in, L, D_out)).astype(np.float32)
        lut_do_di_l = np.ascontiguousarray(np.transpose(lut_np, (2, 0, 1)))
        bias_np = rng.normal(size=(D_out,)).astype(np.float32)
        x_np = np.linspace(-2.5e38, 2.5e38, 20, dtype=np.float32).reshape(5, D_in)
        x_min, x_max = -3.0e38, 3.0e38

        for interp in ("linear", "cubic"):
            baked_m = BakedLUTKANLayer(
                mx.array(lut_np), mx.array(bias_np), x_min=x_min, x_max=x_max, interp=interp, backend="metal"
            )
            y_metal = np.asarray(baked_m(mx.array(x_np)))
            y_amx = baked_m.forward_amx(x_np)
            assert np.all(np.isfinite(y_metal)) and np.all(np.isfinite(y_amx))
            assert np.allclose(y_metal, y_amx, atol=1e-4, rtol=1e-4)

            if interp == "linear":
                y_cpu = native.lut_eval_cpu(x_np, lut_do_di_l, bias_np, x_min, x_max)
                y_direct = native.metal_lut_forward(x_np, lut_do_di_l, bias_np, x_min, x_max)
                assert np.all(np.isfinite(y_cpu)) and np.all(np.isfinite(y_direct))
                assert np.allclose(y_metal, y_cpu, atol=1e-4, rtol=1e-4)
                assert np.allclose(y_metal, y_direct, atol=1e-4, rtol=1e-4)

    def test_fit_symbolic_1d_large_shifted_domain(self):
        x = np.linspace(98.0, 102.0, 128, dtype=np.float32)
        y = np.exp(-((x - 100.0) ** 2)).astype(np.float32)
        fits = native.fit_symbolic_1d(x, y, top_k=3)
        best = fits[0]
        assert best["name"] == "gaussian", f"Expected gaussian, got {best}"
        assert best["r2"] > 0.99999, f"Expected R^2 > 0.99999, got {best['r2']}"

    def test_legendre_eval_edge_grid_matches_forward(self):
        layer = LegendreKANLayer(3, 2, degree=4, base_activation="none")
        t = mx.linspace(-0.9, 0.9, 10, dtype=mx.float32)
        eg = layer.eval_edge_grid(t)  # [D_in, L, D_out]
        # Verify by probing each input dimension with zeros on others
        x_all = mx.broadcast_to(t[:, None], (10, 3))
        y_sum = mx.sum(eg, axis=0) + layer.bias[None, :]
        y_fwd = layer(x_all)
        mx.eval(y_sum, y_fwd)
        assert float(mx.max(mx.abs(y_sum - y_fwd)).item()) < 1e-5


class TestAPIAndSafetyFixes:
    def test_c_bindings_reject_overlapping_output_buffers(self):
        # Overlapping input and output slices must raise ValueError instead of corrupting memory
        buf = np.ones((8, 4), dtype=np.float32)
        grid = np.broadcast_to(np.linspace(-1.0, 1.0, 11, dtype=np.float32), (4, 11)).copy()
        w = np.ones((4, 7, 4), dtype=np.float32)
        with pytest.raises(ValueError, match="overlap"):
            _mlx_kans_c.amx_bspline_forward(buf, grid, w, None, None, buf, 8, 4, 4, 4, 3, 0)

        # Sub-slice aliasing (partial overlap)
        big = np.ones(64, dtype=np.float32)
        x_view = big[:16].reshape(4, 4)
        y_view = big[8:24].reshape(4, 4)
        with pytest.raises(ValueError, match="overlap"):
            _mlx_kans_c.amx_bspline_forward(x_view, grid, w, None, None, y_view, 4, 4, 4, 4, 3, 0)

    def test_clone_norm_variants_and_dtype_preservation(self):
        ln_no_affine = nn.LayerNorm(6, affine=False)
        ln_no_bias = nn.LayerNorm(6, affine=True, bias=False)
        rms = nn.RMSNorm(6)

        c1 = _clone_norm(ln_no_affine, dtype=mx.float16)
        c2 = _clone_norm(ln_no_bias, dtype=mx.float16)
        c3 = _clone_norm(rms, dtype=mx.float16)

        assert getattr(c1, "weight", None) is None and getattr(c1, "bias", None) is None
        assert c2.weight.dtype == mx.float16 and getattr(c2, "bias", None) is None
        assert c3.weight.dtype == mx.float16

        x16 = mx.random.normal((3, 6)).astype(mx.float16)
        for c in (c1, c2, c3):
            out = c(x16)
            mx.eval(out)
            assert out.dtype == mx.float16

        # FastKANLayer with use_layernorm=True -> bake_lut(dtype=mx.float16)
        fk = FastKANLayer(6, 4, num_grids=5, use_layernorm=True)
        baked16 = fk.bake_lut(lut_size=32, dtype=mx.float16)
        assert baked16.norm.weight.dtype == mx.float16
        assert baked16.norm.bias.dtype == mx.float16
        y16 = baked16(x16)
        mx.eval(y16)
        assert y16.dtype == mx.float16

        # KAN with norm="layernorm" -> compile_for_inference(dtype=mx.float16)
        m = KAN([6, 6, 4], variant="fast", norm="layernorm")
        compiled16 = m.compile_for_inference(lut_size=32, dtype=mx.float16)
        assert compiled16.norms[1].weight.dtype == mx.float16
        yc16 = compiled16(x16)
        mx.eval(yc16)
        assert yc16.dtype == mx.float16

    def test_kangru_empty_sequence_dtype_parity(self):
        gru = KANGRU(6, 8, variant="fast")
        for dt in (mx.float16, mx.float32):
            out0, h0 = gru(mx.zeros((2, 0, 6), dtype=dt))
            out1, h1 = gru(mx.zeros((2, 1, 6), dtype=dt))
            mx.eval(out0, h0, out1, h1)
            assert out0.dtype == out1.dtype
            assert h0.dtype == h1.dtype
            assert out0.shape == (2, 0, 8)
            assert h0.shape == (2, 8)

    def test_kat_block_forwards_backend_amx(self):
        x = mx.random.normal((2, 6, 16))
        blk_rat = KATBlock(16, num_heads=4, ffn_variant="rational", backend="amx")
        assert blk_rat.ffn.fc1.backend == "amx"
        assert blk_rat.ffn.fc2.backend == "amx"
        y_rat = blk_rat(x)
        mx.eval(y_rat)
        assert y_rat.shape == x.shape and mx.all(mx.isfinite(y_rat)).item()

        blk_bs = KATBlock(16, num_heads=4, ffn_variant="bspline", backend="amx")
        assert blk_bs.ffn.layers[0].backend == "amx"
        assert blk_bs.ffn.layers[1].backend == "amx"
        y_bs = blk_bs(x)
        mx.eval(y_bs)
        assert y_bs.shape == x.shape and mx.all(mx.isfinite(y_bs)).item()

        blk_ka = KATBlock(16, num_heads=4, kan_attention=True, ffn_variant="bspline", backend="amx")
        assert blk_ka.attn.q_proj.backend == "amx"
        y_ka = blk_ka(x)
        mx.eval(y_ka)
        assert y_ka.shape == x.shape and mx.all(mx.isfinite(y_ka)).item()

    def test_attention_3d_batch_mask_and_choose_tg_2d(self):
        attn = KANAttention(16, num_heads=4)
        blk = KATBlock(16, num_heads=4)
        x = mx.random.normal((2, 6, 16))
        mask2d = mx.triu(mx.full((6, 6), -1e9), k=1)
        mask3d = mx.broadcast_to(mask2d[None, :, :], (2, 6, 6))
        ya2 = attn(x, mask=mask2d)
        ya3 = attn(x, mask=mask3d)
        yb2 = blk(x, mask=mask2d)
        yb3 = blk(x, mask=mask3d)
        mx.eval(ya2, ya3, yb2, yb3)
        assert float(mx.max(mx.abs(ya2 - ya3)).item()) < 1e-5
        assert float(mx.max(mx.abs(yb2 - yb3)).item()) < 1e-5

        assert choose_tg_2d(64, 8, max_x=16)[0] == 16
        assert choose_tg_2d(128, 8, max_x=64)[0] == 64

    def test_baked_kan_init_validation(self):
        with pytest.raises(ValueError, match="at least one layer"):
            BakedKAN([], [])
        layer = BSplineKANLayer(4, 3).bake_lut(lut_size=16)
        with pytest.raises(ValueError, match="norms length"):
            BakedKAN([layer], [None, None])

    def test_conv_double_compile_raises_runtime_error(self):
        c1 = KANConv1d(3, 4, kernel_size=3, variant="fast").compile_for_inference(lut_size=16)
        with pytest.raises(RuntimeError, match="already compiled"):
            c1.compile_for_inference()

        c2 = KANConv2d(3, 4, kernel_size=3, variant="fast").compile_for_inference(lut_size=16)
        with pytest.raises(RuntimeError, match="already compiled"):
            c2.compile_for_inference()

    def test_rational_degree_upper_bound_validation(self):
        with pytest.raises(ValueError):
            RationalActivation(m_degree=65, n_degree=4)
        with pytest.raises(ValueError):
            RationalActivation(m_degree=5, n_degree=65)
        with pytest.raises(ValueError):
            kernels.rational_activation(
                mx.zeros((2, 4)),
                mx.zeros((1, 66)),
                mx.zeros((1, 4)),
            )

    def test_native_amx_validates_scalar_args_on_empty_batch(self):
        x0 = np.zeros((0, 4), dtype=np.float32)
        grid = np.broadcast_to(np.linspace(-1.0, 1.0, 11, dtype=np.float32), (4, 11)).copy()
        w = np.ones((4, 7, 3), dtype=np.float32)
        with pytest.raises(ValueError):
            native.amx_bspline_forward(x0, grid, w, None, None, G=4, k=0)
        with pytest.raises(ValueError):
            native.amx_bspline_forward(x0, grid, w, np.ones((4, 3), dtype=np.float32), None, G=4, k=3, base_act="invalid_act")
        with pytest.raises(ValueError):
            native.amx_rbf_forward(
                x0,
                np.linspace(-1, 1, 5, dtype=np.float32),
                np.ones(5, dtype=np.float32),
                np.ones((4, 5, 3), dtype=np.float32),
                None,
                None,
                mode="invalid",
            )
        with pytest.raises(ValueError):
            native.amx_relukan_forward(x0, np.ones((4, 6, 3), dtype=np.float32), None, None, G=4, k=0)
        with pytest.raises(ValueError):
            native.amx_lut_forward(x0, np.ones((4, 8, 3), dtype=np.float32), None, x_min=1.0, x_max=1.0)

    def test_numpy_inputs_to_kan_baked_and_multkan_all_modes(self):
        x_np = np.random.randn(4, 8).astype(np.float32)

        # KAN with backend="metal" accepts np.ndarray without crashing
        m_metal = KAN([8, 8, 8], variant="bspline", norm="layernorm", residual=True, backend="metal")
        ym = m_metal(x_np)
        mx.eval(ym)
        assert isinstance(ym, mx.array) and ym.shape == (4, 8)

        # KAN with backend="amx" + dropout > 0 returns np.ndarray consistently in train & eval
        m_amx = KAN([8, 8, 8], variant="bspline", norm="layernorm", residual=True, dropout=0.2, backend="amx")
        m_amx.train()
        y_train = m_amx(x_np)
        assert isinstance(y_train, np.ndarray) and y_train.shape == (4, 8)
        m_amx.eval()
        y_eval = m_amx(x_np)
        assert isinstance(y_eval, np.ndarray) and y_eval.shape == (4, 8)

        # BakedKAN with backend="metal" accepts np.ndarray
        bk_metal = m_metal.compile_for_inference(lut_size=32, backend="metal")
        yb = bk_metal(x_np)
        mx.eval(yb)
        assert isinstance(yb, mx.array) and yb.shape == (4, 8)

        # MultKANLayer with backend="metal" accepts np.ndarray
        mk = MultKANLayer(8, n_add=3, n_mult=2, variant="fast", backend="metal")
        ymk = mk(x_np)
        mx.eval(ymk)
        assert isinstance(ymk, mx.array) and ymk.shape == (4, 5)


class TestOptimizedKernelsCorrectness:
    @pytest.mark.parametrize("act", ["silu", "gelu", "tanh", "relu", "identity", "none"])
    def test_fused_basis_act_vjp_finite_diff(self, act):
        mx.random.seed(123)
        np.random.seed(123)
        x_np = np.random.uniform(-0.85, 0.85, (4, 3)).astype(np.float32)
        x_np = np.where(np.abs(x_np) < 0.05, 0.2, x_np)
        x = mx.array(x_np)

        layers = [
            ("bspline", BSplineKANLayer(3, 4, grid_size=4, spline_order=3, base_activation=act, backend="metal")),
            ("fast_shared", FastKANLayer(3, 4, num_grids=5, base_activation=act, learn_grid=True, backend="metal")),
            ("relukan", ReLUKANLayer(3, 4, grid_size=4, k=3, base_activation=act, backend="metal")),
            ("fourier", FourierKANLayer(3, 4, grid_size=4, base_activation=act, backend="metal")),
            ("cheby_act", ChebyKANLayer(3, 4, degree=4, base_activation=act, backend="metal")),
            ("jacobi_act", JacobiKANLayer(3, 4, degree=4, alpha=0.5, beta=1.0, base_activation=act, backend="metal")),
            ("laguerre_act", LaguerreKANLayer(3, 4, degree=4, alpha=0.5, base_activation=act, backend="metal")),
        ]
        # Per-input grid FasterKAN
        fk_perin = FasterKANLayer(3, 4, num_grids=5, base_activation=act, learn_grid=True, backend="metal")
        fk_perin.centers = mx.broadcast_to(fk_perin.centers[None, :], (3, 5)) + mx.array(
            np.random.uniform(-0.1, 0.1, (3, 5)).astype(np.float32)
        )
        fk_perin.inv_scale = mx.broadcast_to(fk_perin.inv_scale[None, :], (3, 5)) + mx.array(
            np.random.uniform(-0.05, 0.05, (3, 5)).astype(np.float32)
        )
        layers.append(("faster_perin", fk_perin))

        eps = 1e-3
        for name, layer in layers:
            def loss_fn(model, x_in):
                out = model(x_in)
                w = mx.sin(mx.arange(out.size, dtype=mx.float32).reshape(out.shape) + 0.5)
                return mx.sum(out.astype(mx.float32) * w)

            gx = mx.grad(lambda z, m=layer: loss_fn(m, z))(x)
            mx.eval(gx)
            gx_np = np.asarray(gx, dtype=np.float32)
            assert np.all(np.isfinite(gx_np)), f"{name}/{act} dx non-finite"

            num_gx = np.zeros_like(x_np)
            for k in range(x_np.size):
                xp = x_np.ravel().copy(); xp[k] += eps
                xm = x_np.ravel().copy(); xm[k] -= eps
                lp = float(loss_fn(layer, mx.array(xp.reshape(x_np.shape))).item())
                lm = float(loss_fn(layer, mx.array(xm.reshape(x_np.shape))).item())
                num_gx.ravel()[k] = (lp - lm) / (2.0 * eps)
            assert np.allclose(gx_np, num_gx, rtol=2e-2, atol=2e-3), f"{name}/{act} dx mismatch"

            _, grads = nn.value_and_grad(layer, loss_fn)(layer, x)
            mx.eval(grads)
            flat_params = dict(mlx.utils.tree_flatten(layer.trainable_parameters()))
            flat_grads = dict(mlx.utils.tree_flatten(grads))
            for pname, g in flat_grads.items():
                if g is None:
                    continue
                g_np = np.asarray(g, dtype=np.float32)
                assert np.all(np.isfinite(g_np)), f"{name}/{act} {pname} non-finite"
                p_orig = flat_params[pname]
                p_np = np.asarray(p_orig, dtype=np.float32)
                for k in np.linspace(0, p_np.size - 1, min(p_np.size, 8), dtype=int):
                    pp = p_np.ravel().copy(); pp[k] += eps
                    pm = p_np.ravel().copy(); pm[k] -= eps
                    layer.update(mlx.utils.tree_unflatten([(pname, mx.array(pp.reshape(p_np.shape)))]))
                    lp = float(loss_fn(layer, x).item())
                    layer.update(mlx.utils.tree_unflatten([(pname, mx.array(pm.reshape(p_np.shape)))]))
                    lm = float(loss_fn(layer, x).item())
                    num_v = (lp - lm) / (2.0 * eps)
                    ana_v = float(g_np.ravel()[k])
                    assert abs(ana_v - num_v) < max(2e-3, 2e-2 * abs(num_v)), (
                        f"{name}/{act} {pname}[{k}]: ana={ana_v}, num={num_v}"
                    )
                layer.update(mlx.utils.tree_unflatten([(pname, p_orig)]))

    def test_large_batch_gcd_amx_vs_metal_parity(self):
        rng = np.random.default_rng(99)
        X_np = rng.uniform(-0.9, 0.9, size=(131, 67)).astype(np.float32)
        X_mx = mx.array(X_np)

        variants = [
            ("bspline", BSplineKANLayer(67, 73, grid_size=5, spline_order=3, base_activation="silu", backend="metal")),
            ("fastkan", FastKANLayer(67, 73, num_grids=8, base_activation="silu", backend="metal")),
            ("fasterkan", FasterKANLayer(67, 73, num_grids=8, base_activation="gelu", backend="metal")),
            ("relukan", ReLUKANLayer(67, 73, grid_size=5, k=3, base_activation="tanh", backend="metal")),
            ("cheby", ChebyKANLayer(67, 73, degree=5, base_activation="silu", backend="metal")),
            ("legendre", LegendreKANLayer(67, 73, degree=5, base_activation="none", backend="metal")),
            ("jacobi", JacobiKANLayer(67, 73, degree=5, alpha=0.5, beta=1.2, base_activation="none", backend="metal")),
            ("hermite", HermiteKANLayer(67, 73, degree=5, base_activation="none", backend="metal")),
            ("laguerre", LaguerreKANLayer(67, 73, degree=5, base_activation="none", backend="metal")),
            ("bernstein", BernsteinKANLayer(67, 73, degree=5, base_activation="none", backend="metal")),
            ("fourier", FourierKANLayer(67, 73, grid_size=5, base_activation="silu", backend="metal")),
            ("wav_mh", WavKANLayer(67, 73, wavelet="mexican_hat", base_activation="silu", backend="metal")),
            ("wav_mo", WavKANLayer(67, 73, wavelet="morlet", base_activation="gelu", backend="metal")),
            ("wav_dog", WavKANLayer(67, 73, wavelet="dog", base_activation="tanh", backend="metal")),
            ("wav_sh", WavKANLayer(67, 73, wavelet="shannon", base_activation="none", backend="metal")),
            ("rational", RationalKANLayer(67, 73, m_degree=5, n_degree=4, backend="metal")),
        ]
        for name, layer in variants:
            y_metal = np.asarray(layer(X_mx))
            y_amx = layer.forward_amx(X_np)
            tol = 1e-3 if name == "rational" else 5e-4
            assert float(np.max(np.abs(y_metal - y_amx))) < tol, f"{name} AMX vs Metal mismatch"

        for interp in ("linear", "cubic"):
            baked = variants[0][1].bake_lut(lut_size=64, interp=interp, backend="metal")
            ym = np.asarray(baked(X_mx))
            ya = baked.forward_amx(X_np)
            assert float(np.max(np.abs(ym - ya))) < 5e-4, f"BakedLUT/{interp} mismatch"

    def test_multithreaded_gcd_amx_stress(self):
        rng = np.random.default_rng(77)
        X_np = rng.uniform(-0.9, 0.9, size=(131, 67)).astype(np.float32)
        layers = [
            BSplineKANLayer(67, 73, grid_size=5, backend="amx"),
            FastKANLayer(67, 73, num_grids=8, backend="amx"),
            ReLUKANLayer(67, 73, grid_size=5, backend="amx"),
            ChebyKANLayer(67, 73, degree=5, backend="amx"),
            FourierKANLayer(67, 73, grid_size=5, backend="amx"),
            WavKANLayer(67, 73, wavelet="morlet", backend="amx"),
            RationalKANLayer(67, 73, backend="amx"),
        ]
        layers.append(layers[0].bake_lut(lut_size=64, interp="cubic", backend="amx"))
        refs = [l.forward_amx(X_np) for l in layers]
        errors = []

        def worker(tid: int):
            try:
                for it in range(8):
                    idx = (tid + it) % len(layers)
                    out = layers[idx].forward_amx(X_np)
                    diff = float(np.max(np.abs(out - refs[idx])))
                    if diff > 1e-5:
                        errors.append(f"tid={tid} idx={idx} diff={diff}")
            except Exception:  # noqa: BLE001
                errors.append(traceback.format_exc())

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, f"Concurrent GCD AMX errors: {errors}"


class TestDeepAuditAndOptimizationRegressions:
    def test_wavkan_clamped_scale_zero_gradient_and_tile_boundaries(self):
        rng = np.random.default_rng(2028)
        for wname in ("mexican_hat", "morlet", "dog", "shannon"):
            wk = WavKANLayer(5, 7, wavelet=wname, base_activation="none")
            wk.scale = mx.full((5, 7), 1e-7, dtype=mx.float32)
            x_in = mx.array(rng.uniform(-1e-5, 1e-5, (9, 5)).astype(np.float32))
            g_sc = mx.grad(
                lambda s, inp=x_in, m=wk, w=wname: mx.sum(kernels.wav_kan(inp, m.w_wav, m.mu, s, None, None, wavelet=w))
            )(wk.scale)
            mx.eval(g_sc)
            assert float(mx.max(mx.abs(g_sc)).item()) == 0.0

        # Verify TILE_B=1 (B=3), TILE_B=2 (B=11), TILE_B=4 (B=37) with odd D_out=7
        for B in (1, 3, 8, 11, 32, 37):
            for dout in (1, 3, 5, 7, 16):
                x_np = rng.uniform(-1.2, 1.2, (B, 6)).astype(np.float32)
                x_mx = mx.array(x_np)
                cot = mx.array(rng.normal(0, 1.0, (B, dout)).astype(np.float32))
                for wname in ("mexican_hat", "morlet", "dog", "shannon"):
                    wk = WavKANLayer(6, dout, wavelet=wname, base_activation="silu")
                    ym = wk(x_mx)
                    ya = wk.forward_amx(x_np)
                    mx.eval(ym)
                    assert float(np.max(np.abs(np.asarray(ym) - ya))) < 5e-4
                    gx = mx.grad(lambda z, m=wk, c=cot: mx.sum(m(z) * c))(x_mx)
                    _, grads = nn.value_and_grad(wk, lambda m, z, c=cot: mx.sum(m(z) * c))(wk, x_mx)
                    mx.eval(gx, grads)
                    assert mx.all(mx.isfinite(gx)).item()
                    for _, g in mlx.utils.tree_flatten(grads):
                        assert mx.all(mx.isfinite(g)).item()

    def test_wavkan_tiling_finite_diff_exact_gradients(self):
        rng = np.random.default_rng(314)
        for B in (3, 9, 35):
            x_np = rng.uniform(-0.8, 0.8, (B, 3)).astype(np.float32)
            x = mx.array(x_np)
            cot = mx.array(rng.normal(0, 1.0, (B, 5)).astype(np.float32))
            wk = WavKANLayer(3, 5, wavelet="morlet", base_activation="silu")
            mx.eval(wk.parameters())

            def loss_fn(m, z, c=cot):
                return mx.sum(m(z) * c)

            gx = mx.grad(lambda z, m=wk: loss_fn(m, z))(x)
            _, grads = nn.value_and_grad(wk, loss_fn)(wk, x)
            mx.eval(gx, grads)

            eps = 1e-3
            for idx in (0, x_np.size // 2, x_np.size - 1):
                xp = x_np.ravel().copy(); xp[idx] += eps
                xm = x_np.ravel().copy(); xm[idx] -= eps
                num = (float(loss_fn(wk, mx.array(xp.reshape(x_np.shape))).item()) - float(loss_fn(wk, mx.array(xm.reshape(x_np.shape))).item())) / (2 * eps)
                ana = float(np.asarray(gx).ravel()[idx])
                assert abs(ana - num) < max(2e-3, 2e-2 * abs(num)), f"B={B} dx[{idx}]: ana={ana} num={num}"

            for pname in ("w_wav", "mu", "scale", "w_base", "bias"):
                p_orig = getattr(wk, pname)
                p_np = np.asarray(p_orig, dtype=np.float32)
                g_np = np.asarray(grads[pname], dtype=np.float32)
                for idx in (0, p_np.size - 1):
                    pp = p_np.ravel().copy(); pp[idx] += eps
                    pm = p_np.ravel().copy(); pm[idx] -= eps
                    setattr(wk, pname, mx.array(pp.reshape(p_np.shape)))
                    lp = float(loss_fn(wk, x).item())
                    setattr(wk, pname, mx.array(pm.reshape(p_np.shape)))
                    lm = float(loss_fn(wk, x).item())
                    setattr(wk, pname, p_orig)
                    num = (lp - lm) / (2 * eps)
                    ana = float(g_np.ravel()[idx])
                    assert abs(ana - num) < max(2e-3, 2e-2 * abs(num)), f"B={B} {pname}[{idx}]: ana={ana} num={num}"

    def test_rational_vec4_cross_group_boundaries_fwd_and_bwd(self):
        rng = np.random.default_rng(555)
        for D, G in [(1, 1), (3, 1), (5, 2), (7, 3), (10, 3), (15, 4), (32, 8)]:
            x_np = rng.uniform(-1.0, 1.0, (9, D)).astype(np.float32)
            a_np = rng.normal(0, 0.2, (G, 6)).astype(np.float32)
            b_np = rng.uniform(0.05, 0.25, (G, 4)).astype(np.float32)
            cot_np = rng.normal(0, 1.0, (9, D)).astype(np.float32)

            x, a, b, cot = mx.array(x_np), mx.array(a_np), mx.array(b_np), mx.array(cot_np)
            y = kernels.rational_activation(x, a, b)
            gx, ga, gb = mx.grad(
                lambda x_, a_, b_, c=cot: mx.sum(kernels.rational_activation(x_, a_, b_) * c), argnums=(0, 1, 2)
            )(x, a, b)
            mx.eval(y, gx, ga, gb)

            # Compare forward against AMX with identity weight
            ya = native.amx_rational_forward(x_np, a_np, b_np, np.eye(D, dtype=np.float32), None)
            np.testing.assert_allclose(np.asarray(y), ya, atol=1e-4, rtol=1e-4)

            # Finite-diff dx check on boundary elements
            eps = 1e-3
            for idx in (0, min(3, x_np.size - 1), x_np.size - 1):
                xp = x_np.ravel().copy(); xp[idx] += eps
                xm = x_np.ravel().copy(); xm[idx] -= eps
                lp = float(mx.sum(kernels.rational_activation(mx.array(xp.reshape(x_np.shape)), a, b) * cot).item())
                lm = float(mx.sum(kernels.rational_activation(mx.array(xm.reshape(x_np.shape)), a, b) * cot).item())
                num = (lp - lm) / (2 * eps)
                ana = float(np.asarray(gx).ravel()[idx])
                assert abs(ana - num) < max(2e-3, 2e-2 * abs(num)), f"D={D} G={G} dx[{idx}]: ana={ana} num={num}"

    def test_f32_range_and_poly_param_validation_and_jacobi_overflow_fix(self):
        # Float64 values > -1 that round to -1.0f in float32 must be rejected consistently
        with pytest.raises(ValueError):
            JacobiKANLayer(4, 3, degree=4, alpha=-1.0 + 1e-9, beta=0.0)
        with pytest.raises(ValueError):
            LaguerreKANLayer(4, 3, degree=4, alpha=-1.0 + 1e-9)
        with pytest.raises(ValueError):
            kernels.poly_kan(mx.ones((2, 4)), mx.ones((4, 5, 3)), poly_type="jacobi", alpha=-1.0 + 1e-9, beta=0.0)
        with pytest.raises(ValueError):
            native.amx_poly_forward(np.zeros((0, 4), dtype=np.float32), np.ones((4, 5, 3), dtype=np.float32), None, None, poly_type="jacobi", alpha=-1.0 + 1e-9, beta=0.0)

        # Unrepresentable float32 LUT / ReLU / BSpline ranges must be rejected
        with pytest.raises(ValueError):
            ReLUKANLayer(4, 3, grid_size=100, k=3, grid_range=(0.0, 1e-38))
        with pytest.raises(ValueError):
            BakedLUTKANLayer(mx.ones((4, 256, 3)), x_min=0.0, x_max=1e-38)
        with pytest.raises(ValueError):
            BSplineKANLayer(4, 3, grid_size=5, spline_order=3, grid_range=(-3e38, 3e38))
        with pytest.raises(ValueError):
            native.lut_eval_cpu(np.zeros((2, 4), dtype=np.float32), np.ones((3, 4, 256), dtype=np.float32), None, 0.0, 1e-38)
        with pytest.raises(ValueError):
            native.metal_lut_forward(np.zeros((2, 4), dtype=np.float32), np.ones((3, 4, 256), dtype=np.float32), None, 0.0, 1e-38)
        with pytest.raises(ValueError):
            native.amx_lut_forward(np.zeros((2, 4), dtype=np.float32), np.ones((4, 256, 3), dtype=np.float32), None, 0.0, 1e-38)

        # Factored Jacobi stays finite & matches AMX even at alpha=beta=1e14, degree=2
        jl = JacobiKANLayer(4, 3, degree=2, alpha=1e14, beta=1e14)
        x_np = np.ones((2, 4), dtype=np.float32)
        ym = jl(mx.array(x_np))
        ya = jl.forward_amx(x_np)
        mx.eval(ym)
        assert mx.all(mx.isfinite(ym)).item() and np.all(np.isfinite(ya))
        np.testing.assert_allclose(np.asarray(ym), ya, rtol=1e-4, atol=1e-4)

    def test_eval_edges_int32_empty_and_numpy_inputs_and_fastkan_single_grid(self):
        x_np = np.random.default_rng(9).standard_normal((4, 4)).astype(np.float32)
        xi = mx.array([[1, -1, 0, 2]], dtype=mx.int32)
        xf = xi.astype(mx.float32)
        ti = mx.array([-1, 0, 1], dtype=mx.int32)
        tf = ti.astype(mx.float32)

        for variant in ("bspline", "fast", "faster", "relu", "cheby1", "legendre", "jacobi", "hermite", "laguerre", "bernstein", "fourier", "wav", "rational"):
            layer = mlx_kans.KANLinear(4, 3, variant=variant, backend="metal")
            # np.ndarray accepted cleanly under backend="metal"
            yn = layer(x_np)
            mx.eval(yn)
            assert isinstance(yn, mx.array) and yn.shape == (4, 3)

            # Empty batch eval_edges_batch & empty grid eval_edge_grid
            eb0 = layer.eval_edges_batch(mx.zeros((0, 4), dtype=mx.float32))
            mx.eval(eb0)
            assert eb0.shape == (0, 3, 4)

            # int32 eval_edges_batch & eval_edge_grid match float32 (no integer truncation)
            ebi, ebf = layer.eval_edges_batch(xi), layer.eval_edges_batch(xf)
            egi, egf = layer.eval_edge_grid(ti), layer.eval_edge_grid(tf)
            mx.eval(ebi, ebf, egi, egf)
            assert float(mx.max(mx.abs(ebi - ebf)).item()) < 1e-5
            assert float(mx.max(mx.abs(egi - egf)).item()) < 1e-5

        # FastKAN num_grids=1 places center at midpoint of grid_range
        fk1 = FastKANLayer(4, 3, num_grids=1, grid_range=(-2.0, 4.0))
        mx.eval(fk1.centers)
        assert abs(float(fk1.centers[0].item()) - 1.0) < 1e-6

        # KATBlock rejects invalid rank or d_model
        blk = KATBlock(16, num_heads=4)
        with pytest.raises(ValueError):
            blk(mx.zeros((2, 16)))
        with pytest.raises(ValueError):
            blk(mx.zeros((2, 4, 12)))

        # fit_symbolic_1d small-scale linear data & deterministic tie-breaking on constants
        x_small = np.linspace(-1e-7, 1e-7, 128, dtype=np.float32)
        y_small = (1e7 * x_small + 2.0).astype(np.float32)
        f0 = native.fit_symbolic_1d(x_small, y_small, top_k=3)[0]
        assert f0["name"] == "x" and f0["r2"] > 0.99999
        assert abs(f0["a"] - 1e7) < 1e3 and abs(f0["d"] - 2.0) < 1e-3

        f_const = native.fit_symbolic_1d(np.linspace(-2, 2, 64, dtype=np.float32), np.full(64, 5.0, dtype=np.float32), top_k=3)[0]
        assert f_const["name"] == "x" and abs(f_const["d"] - 5.0) < 1e-5

    def test_jacobi_near_minus_one_no_cancellation_metal_and_amx(self):
        a = float(np.nextafter(np.float32(-1.0), np.float32(0.0)))
        x_np = np.random.default_rng(123).standard_normal((8, 6)).astype(np.float32)
        x = mx.array(x_np)
        layer = mlx_kans.JacobiKANLayer(6, 5, degree=6, alpha=a, beta=a)

        layer.backend = "gemm"
        yg = layer(x)
        layer.backend = "fused"
        yf = layer(x)
        ya = layer.forward_amx(x_np)
        mx.eval(yg, yf)

        assert mx.all(mx.isfinite(yg)).item()
        assert mx.all(mx.isfinite(yf)).item()
        assert np.all(np.isfinite(ya))
        np.testing.assert_allclose(np.asarray(yg), ya, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(np.asarray(yf), ya, rtol=1e-4, atol=1e-4)

        # Verify backward VJP is also finite (no 0/0 cancellation in dpn)
        layer.backend = "gemm"
        val, gx = mx.value_and_grad(lambda inp: layer(inp).sum())(x)
        mx.eval(val, gx)
        assert mx.isfinite(val).item() and mx.all(mx.isfinite(gx)).item()

    def test_baked_lut_layer_accepts_numpy_lut_and_bias(self):
        rng = np.random.default_rng(7)
        lut_np = rng.standard_normal((4, 16, 3)).astype(np.float32)
        bias_np = rng.standard_normal((3,)).astype(np.float32)
        bl = mlx_kans.BakedLUTKANLayer(lut_np, bias=bias_np, x_min=-2.0, x_max=2.0)
        x = mx.array(rng.standard_normal((5, 4)).astype(np.float32))
        y_m = bl(x)
        y_a = bl.forward_amx(x)
        mx.eval(y_m)
        np.testing.assert_allclose(np.asarray(y_m), y_a, rtol=1e-4, atol=1e-4)

    def test_eval_edge_grid_numpy_empty_and_fp16_dtype_preservation(self):
        t_np = np.linspace(-1.0, 1.0, 9, dtype=np.float32)
        t_empty = mx.zeros((0,), dtype=mx.float32)
        for variant in (
            "bspline", "fast", "faster", "relu", "cheby1", "legendre",
            "jacobi", "hermite", "laguerre", "bernstein", "fourier", "wav", "rational",
        ):
            layer = mlx_kans.KANLinear(4, 3, variant=variant)
            eg_np = layer.eval_edge_grid(t_np)
            eg_mx = layer.eval_edge_grid(mx.array(t_np))
            eg_0 = layer.eval_edge_grid(t_empty)
            mx.eval(eg_np, eg_mx, eg_0)
            assert eg_np.shape == (4, 9, 3)
            assert eg_0.shape == (4, 0, 3)
            np.testing.assert_allclose(np.asarray(eg_np), np.asarray(eg_mx), rtol=1e-5, atol=1e-5)

        # ReLUKANLayer preserves float16 in eval_edge_grid and eval_edges_batch
        rk16 = mlx_kans.ReLUKANLayer(4, 3, grid_size=4, k=2, dtype=mx.float16)
        t16 = mx.linspace(-1.0, 1.0, 8, dtype=mx.float16)
        x16 = mx.random.normal((5, 4)).astype(mx.float16)
        e16 = rk16.eval_edge_grid(t16)
        eb16 = rk16.eval_edges_batch(x16)
        mx.eval(e16, eb16)
        assert e16.dtype == mx.float16 and eb16.dtype == mx.float16

    def test_conv_attention_recurrent_accept_numpy_inputs(self):
        rng = np.random.default_rng(11)
        x1d = rng.standard_normal((2, 8, 3)).astype(np.float32)
        x2d = rng.standard_normal((2, 6, 6, 3)).astype(np.float32)
        xseq = rng.standard_normal((2, 5, 16)).astype(np.float32)
        xgru = rng.standard_normal((2, 4, 6)).astype(np.float32)
        h0 = rng.standard_normal((2, 8)).astype(np.float32)

        y1d = KANConv1d(3, 4, kernel_size=3, padding=1)(x1d)
        y2d = KANConv2d(3, 4, kernel_size=3, padding=1)(x2d)
        ya = KANAttention(16, num_heads=4)(xseq)
        yb = KATBlock(16, num_heads=4)(xseq)
        yc = mlx_kans.KANGRUCell(6, 8)(xgru[:, 0, :], h0)
        yg, hg = KANGRU(6, 8)(xgru, h0)
        mx.eval(y1d, y2d, ya, yb, yc, yg, hg)

        assert y1d.shape == (2, 8, 4)
        assert y2d.shape == (2, 6, 6, 4)
        assert ya.shape == (2, 5, 16) and yb.shape == (2, 5, 16)
        assert yc.shape == (2, 8) and yg.shape == (2, 4, 8) and hg.shape == (2, 8)

    def test_neon_vectorized_amx_poly_fourier_and_prefetched_lut_parity(self):
        rng = np.random.default_rng(2026)
        # Non-multiple-of-4 and >16 batch sizes to exercise both NEON/prefetch loops and scalar tails
        x_np = rng.standard_normal((37, 13)).astype(np.float32)
        x_mx = mx.array(x_np)

        layers = [
            mlx_kans.JacobiKANLayer(13, 11, degree=7, alpha=0.7, beta=-0.3),
            mlx_kans.HermiteKANLayer(13, 11, degree=6, physicists=False, normalize=True),
            mlx_kans.HermiteKANLayer(13, 11, degree=5, physicists=True, normalize=True),
            mlx_kans.HermiteKANLayer(13, 11, degree=4, physicists=False, normalize=False),
            mlx_kans.HermiteKANLayer(13, 11, degree=4, physicists=True, normalize=False),
            mlx_kans.BernsteinKANLayer(13, 11, degree=8),
            mlx_kans.FourierKANLayer(13, 11, grid_size=9),
        ]
        for layer in layers:
            ym = layer(x_mx)
            ya = layer.forward_amx(x_np)
            mx.eval(ym)
            np.testing.assert_allclose(np.asarray(ym), ya, rtol=1e-4, atol=1e-4)

        # Prefetched LUT linear & cubic with odd batch (37) + NaN row propagation
        bs = BSplineKANLayer(13, 11, grid_size=6, spline_order=3)
        x_with_nan = x_np.copy()
        x_with_nan[17, 5] = np.nan
        for interp in ("linear", "cubic"):
            lut = bs.bake_lut(lut_size=64, interp=interp)
            ym = lut(mx.array(x_with_nan))
            ya = lut.forward_amx(x_with_nan)
            mx.eval(ym)
            ym_np = np.asarray(ym)
            assert np.all(np.isnan(ym_np[17])) and np.all(np.isnan(ya[17]))
            mask = np.ones(37, dtype=bool)
            mask[17] = False
            np.testing.assert_allclose(ym_np[mask], ya[mask], rtol=1e-4, atol=1e-4)

    def test_grkan_empty_batch_numpy_conversion_no_segfault(self):
        for use_bias in (False, True):
            layer = mlx_kans.GRKANLayer(4, 3, num_groups=2, use_bias=use_bias)
            x0 = mx.zeros((0, 4), dtype=mx.float32)
            y = layer(x0)
            mx.eval(y)
            y_np = np.asarray(y, dtype=np.float32)
            assert y_np.shape == (0, 3)
            y3d = layer(mx.zeros((2, 0, 4), dtype=mx.float32))
            mx.eval(y3d)
            assert np.asarray(y3d, dtype=np.float32).shape == (2, 0, 3)

    def test_lut_float32_collapsed_range_rejected_and_compile_widens_safely(self):
        lut = mx.ones((4, 32, 4), dtype=mx.float32)
        with pytest.raises(ValueError, match="not representable in float32"):
            kernels.baked_lut_kan(mx.zeros((2, 4)), lut, None, x_min=1e10 - 0.25, x_max=1e10 + 0.25)
        with pytest.raises(ValueError, match="not representable in float32"):
            native.amx_lut_forward(
                np.zeros((2, 4), dtype=np.float32),
                np.ones((4, 32, 4), dtype=np.float32),
                None,
                x_min=1e10 - 0.25,
                x_max=1e10 + 0.25,
            )

        m = KAN([4, 4], variant="fast")
        cal_x = mx.full((8, 4), 1e10, dtype=mx.float32)
        bk = m.compile_for_inference(lut_size=64, calibration_x=cal_x)
        assert np.float32(bk.layers[0].x_max) > np.float32(bk.layers[0].x_min)
        y = bk(cal_x)
        mx.eval(y)
        assert mx.all(mx.isfinite(y)).item()

    def test_functional_kernels_reject_zero_feature_dims(self):
        with pytest.raises(ValueError):
            kernels.bspline_basis(mx.zeros((2, 0)), mx.zeros((0, 10)), k=3)
        with pytest.raises(ValueError):
            kernels.bspline_kan(mx.zeros((2, 4)), mx.zeros((4, 11)), mx.zeros((4, 7, 0)), k=3)
        with pytest.raises(ValueError):
            kernels.rbf_kan(mx.zeros((2, 4)), mx.zeros((5,)), mx.ones((5,)), mx.zeros((4, 5, 0)))
        with pytest.raises(ValueError):
            kernels.relu_kan(mx.zeros((2, 4)), mx.zeros((4, 7, 0)))
        with pytest.raises(ValueError):
            kernels.poly_kan(mx.zeros((2, 4)), mx.zeros((4, 4, 0)))
        with pytest.raises(ValueError):
            kernels.fourier_kan(mx.zeros((2, 4)), mx.zeros((4, 6, 0)))
        with pytest.raises(ValueError):
            kernels.wav_kan(mx.zeros((2, 4)), mx.zeros((4, 0)), mx.zeros((4, 0)), mx.ones((4, 0)))
        with pytest.raises(ValueError):
            kernels.baked_lut_kan(mx.zeros((2, 4)), mx.zeros((4, 8, 0)))

    def test_vectorized_f4_kernels_aligned_and_unaligned_all_dtypes(self):
        for dt in (mx.float32, mx.float16, mx.bfloat16):
            for d_out in (8, 11):
                x = mx.random.normal((16, 8)).astype(dt)
                for variant in ("bspline", "fast", "relu", "fourier", "wav", "rational"):
                    layer = mlx_kans.KANLinear(8, d_out, variant=variant, dtype=dt)
                    if variant not in ("wav", "rational"):
                        layer.backend = "gemm"
                        yg = layer(x)
                        layer.backend = "fused"
                        yf = layer(x)
                        mx.eval(yg, yf)
                        tol = 1e-4 if dt == mx.float32 else 3e-2
                        np.testing.assert_allclose(
                            np.asarray(yf.astype(mx.float32)),
                            np.asarray(yg.astype(mx.float32)),
                            atol=tol,
                            rtol=tol,
                        )
                    else:
                        y = layer(x)
                        gx = mx.grad(lambda z, m=layer: mx.sum(m(z).astype(mx.float32)))(x)
                        mx.eval(y, gx)
                        assert y.dtype == dt and gx.dtype == dt
                        assert mx.all(mx.isfinite(y)).item() and mx.all(mx.isfinite(gx)).item()

                # BakedLUT aligned & unaligned, linear & cubic
                bs = BSplineKANLayer(8, d_out, grid_size=5, spline_order=3, dtype=mx.float32)
                for interp in ("linear", "cubic"):
                    lut = bs.bake_lut(lut_size=64, x_range=(-2.0, 2.0), interp=interp, dtype=dt)
                    ym = lut(x)
                    ya = lut.forward_amx(np.asarray(x.astype(mx.float32)))
                    mx.eval(ym)
                    tol = 1e-4 if dt == mx.float32 else 3e-2
                    np.testing.assert_allclose(
                        np.asarray(ym.astype(mx.float32)), ya, atol=tol, rtol=tol
                    )

    def test_amx_neon_laguerre_and_gcd_rational_parity(self):
        rng = np.random.default_rng(2026)
        # NEON + vForce Laguerre (damped & undamped, including extreme & NaN values)
        x_lag = rng.uniform(-5.0, 5.0, size=(37, 13)).astype(np.float32)
        x_lag[0, 0] = 200.0   # > 174 damp cutoff
        x_lag[1, 1] = -60.0   # < -40 softplus zero
        x_lag[2, 2] = 25.0    # > 20 linear softplus
        for damped in (True, False):
            layer = LaguerreKANLayer(13, 11, degree=5, alpha=0.5, damped=damped)
            ym = layer(mx.array(x_lag))
            ya = layer.forward_amx(x_lag)
            mx.eval(ym)
            np.testing.assert_allclose(np.asarray(ym), ya, rtol=1e-4, atol=1e-4)

        # GCD parallel Rational AMX (B=128, D_in=192 -> n_in=24576 >= 16384)
        x_rat = rng.normal(size=(128, 192)).astype(np.float32)
        gr = RationalKANLayer(192, 64, num_groups=8)
        ym = gr(mx.array(x_rat))
        ya = gr.forward_amx(x_rat)
        mx.eval(ym)
        np.testing.assert_allclose(np.asarray(ym), ya, rtol=1e-4, atol=1e-4)

    def test_silu_pos_inf_grad_parity_fused_vs_gemm(self):
        x = mx.array([[float("inf"), float("-inf")], [50.0, -50.0], [0.3, -0.7]], dtype=mx.float32)
        for cls in (FastKANLayer, FasterKANLayer, ReLUKANLayer, ChebyKANLayer, FourierKANLayer):
            lg = cls(2, 3, base_activation="silu", backend="gemm")
            lf = cls(2, 3, base_activation="silu", backend="fused")
            for attr in ("w_rbf", "w_relu", "w_poly", "w_fourier", "w_base", "bias", "centers", "inv_scale"):
                if hasattr(lg, attr):
                    setattr(lf, attr, getattr(lg, attr))
            gg = mx.grad(lambda a, m=lg: mx.sum(m(a)))(x)
            gf = mx.grad(lambda a, m=lf: mx.sum(m(a)))(x)
            mx.eval(gg, gf)
            gg_np, gf_np = np.asarray(gg), np.asarray(gf)
            if cls is FourierKANLayer:
                # sin/cos(+-inf) is NaN; finite rows [50, -50] and [0.3, -0.7] must be finite and match
                assert np.all(np.isfinite(gg_np[1:])) and np.all(np.isfinite(gf_np[1:]))
                np.testing.assert_allclose(gg_np, gf_np, atol=1e-4, rtol=1e-4, equal_nan=True)
            else:
                assert np.all(np.isfinite(gg_np)) and np.all(np.isfinite(gf_np))
                np.testing.assert_allclose(gg_np, gf_np, atol=1e-4, rtol=1e-4)

    def test_attention_and_katblock_accept_numpy_masks(self):
        x = mx.random.normal((2, 5, 8))
        mask2d_np = np.triu(np.full((5, 5), -1e9, dtype=np.float32), k=1)
        mask3d_np = np.broadcast_to(mask2d_np[None, :, :], (2, 5, 5)).copy()
        mask2d_mx = mx.array(mask2d_np)

        attn = KANAttention(8, num_heads=2)
        ya_ref = attn(x, mask=mask2d_mx)
        ya_np2 = attn(x, mask=mask2d_np)
        ya_np3 = attn(x, mask=mask3d_np)
        mx.eval(ya_ref, ya_np2, ya_np3)
        np.testing.assert_allclose(np.asarray(ya_ref), np.asarray(ya_np2), atol=1e-5)
        np.testing.assert_allclose(np.asarray(ya_ref), np.asarray(ya_np3), atol=1e-5)

        for ka in (False, True):
            blk = KATBlock(8, num_heads=2, kan_attention=ka)
            yb_ref = blk(x, mask=mask2d_mx)
            yb_np2 = blk(x, mask=mask2d_np)
            yb_np3 = blk(x, mask=mask3d_np)
            mx.eval(yb_ref, yb_np2, yb_np3)
            np.testing.assert_allclose(np.asarray(yb_ref), np.asarray(yb_np2), atol=1e-5)
            np.testing.assert_allclose(np.asarray(yb_ref), np.asarray(yb_np3), atol=1e-5)

    def test_norm_int32_inputs_and_compile_for_inference_validation(self):
        x_int = mx.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=mx.int32)
        x_flt = x_int.astype(mx.float32)

        for backend in ("metal", "amx"):
            fk = FastKANLayer(4, 3, use_layernorm=True, backend=backend)
            yi = fk(x_int)
            yf = fk(x_flt)
            mx.eval(yi, yf)
            np.testing.assert_allclose(np.asarray(yi), np.asarray(yf), atol=1e-5)

            bk = fk.bake_lut(lut_size=32, backend="amx" if backend == "amx" else "metal")
            ybi = bk(x_int)
            ybf = bk(x_flt)
            mx.eval(ybi, ybf)
            np.testing.assert_allclose(np.asarray(ybi), np.asarray(ybf), atol=1e-5)

        # Upfront lut_size validation and int32 calibration_x with norms
        m = KAN([4, 4, 3], variant="fast", norm="layernorm", use_layernorm=True)
        for bad_l in (0, 1, -2):
            with pytest.raises(ValueError, match="lut_size"):
                m.compile_for_inference(lut_size=bad_l, calibration_x=x_flt)
        baked = m.compile_for_inference(lut_size=32, calibration_x=x_int)
        yb = baked(x_int)
        mx.eval(yb)
        assert yb.shape == (2, 3) and mx.all(mx.isfinite(yb)).item()

    def test_adaptive_grid_small_G_large_k_near_flt_max(self):
        # Regression caught by adversarial C fuzzer: G=1, k=5 with -FLT_MAX used to overflow boundary knots to +-inf
        x_ext = np.array(
            [[-40600.9], [-np.inf], [-np.finfo(np.float32).max], [1.17549e-38], [1.4013e-45], [-0.0]],
            dtype=np.float32,
        )
        for G, k in ((1, 5), (1, 15), (2, 15)):
            g = native.compute_adaptive_grid(x_ext, G=G, k=k, grid_eps=0.0, margin=1e-38)
            mx.eval(g)
            g_np = np.asarray(g)
            assert g_np.shape == (1, G + 2 * k + 1)
            assert np.all(np.isfinite(g_np)), f"Non-finite knots for G={G}, k={k}: {g_np}"
            assert np.all(np.diff(g_np[0]) > 0), f"Non-increasing knots for G={G}, k={k}: {g_np}"





