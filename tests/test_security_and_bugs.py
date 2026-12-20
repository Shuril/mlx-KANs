"""Security, memory-safety, numerical boundary, and bug regression tests."""

from __future__ import annotations

import gc
import threading

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn

import mlx_kans
from mlx_kans import _mlx_kans_c, kernels, native
from mlx_kans.kernels._loader import _read_metal_text


class TestCBindingSafety:
    def test_negative_and_overflow_dims_rejected(self):
        buf = np.zeros((16,), dtype=np.float32)
        with pytest.raises((ValueError, OverflowError)):
            _mlx_kans_c.bspline_basis_cpu(buf, buf, buf, -1, 4, 4, 3)
        with pytest.raises((ValueError, OverflowError)):
            _mlx_kans_c.bspline_basis_cpu(buf, buf, buf, 1, 1, 2_147_483_647, 3)
        with pytest.raises((ValueError, OverflowError)):
            _mlx_kans_c.amx_bspline_forward(buf, buf, buf, None, None, buf, -4, 4, 4, 4, 3, 0)
        with pytest.raises((ValueError, OverflowError)):
            _mlx_kans_c.amx_rbf_forward(buf, buf, buf, buf, None, None, buf, 1, -2, 4, 4, 0, 0, 0)
        with pytest.raises((ValueError, OverflowError)):
            _mlx_kans_c.amx_relukan_forward(buf, buf, None, None, buf, 1, 4, 4, 2_147_483_647, 3, -1.0, 1.0, 0)
        with pytest.raises((ValueError, OverflowError)):
            _mlx_kans_c.amx_fourier_forward(buf, buf, None, None, buf, 1, 4, 4, 2_000_000_000, 0)
        with pytest.raises((ValueError, OverflowError)):
            _mlx_kans_c.amx_lut_forward(buf, buf, None, buf, 1, 4, 4, 1, -1.0, 1.0, 0)
        with pytest.raises((ValueError, OverflowError)):
            _mlx_kans_c.amx_rational_forward(buf, buf, buf, buf, None, buf, 1, 4, 4, 8, 5, 4)

    def test_fit_symbolic_rejects_wrong_dtype_and_nan(self):
        x_f64 = np.linspace(-1, 1, 32, dtype=np.float64)
        y_f64 = x_f64 ** 2
        with pytest.raises(TypeError):
            _mlx_kans_c.fit_symbolic_1d(x_f64, y_f64, 3)

        x_i32 = np.arange(32, dtype=np.int32)
        with pytest.raises(TypeError):
            _mlx_kans_c.fit_symbolic_1d(x_i32, x_i32, 3)

        x_f32 = np.linspace(-1, 1, 32, dtype=np.float32)
        y_short = np.zeros(16, dtype=np.float32)
        with pytest.raises(ValueError):
            _mlx_kans_c.fit_symbolic_1d(x_f32, y_short, 3)

        y_nan = x_f32.copy()
        y_nan[5] = np.nan
        with pytest.raises(ValueError):
            _mlx_kans_c.fit_symbolic_1d(x_f32, y_nan, 3)

    def test_nan_and_inf_safe_in_c_lut_adaptive_grid_and_relukan(self):
        # NaN in LUT input must not cause OOB read or crash
        lut_cpu = np.ones((4, 3, 16), dtype=np.float32)
        x_nan = np.array([[np.nan, 0.0, 1e9], [-1e9, np.inf, -np.inf]], dtype=np.float32)
        y_cpu = native.lut_eval_cpu(x_nan, lut_cpu, None, -1.0, 1.0)
        assert np.all(np.isnan(y_cpu[0]))
        assert np.all(np.isfinite(y_cpu[1]))

        lut_amx = np.ones((3, 16, 4), dtype=np.float32)
        for interp in ("linear", "cubic"):
            y_amx = native.amx_lut_forward(x_nan, lut_amx, None, -1.0, 1.0, interp=interp)
            assert np.all(np.isnan(y_amx[0]))
            assert np.all(np.isfinite(y_amx[1]))

        # NaN in x_min/x_max must be rejected
        with pytest.raises(ValueError):
            native.lut_eval_cpu(np.zeros((2, 3), dtype=np.float32), lut_cpu, None, float("nan"), 1.0)
        with pytest.raises(ValueError):
            native.amx_lut_forward(np.zeros((2, 3), dtype=np.float32), lut_amx, None, -1.0, float("nan"))

        # Adaptive grid with NaN/Inf samples must still produce a finite strictly increasing grid
        x_dirty = np.array([[np.nan, np.inf], [-np.inf, 1.0], [0.5, 2.0], [-0.5, np.nan]], dtype=np.float32)
        grid = native.compute_adaptive_grid(x_dirty, G=5, k=3)
        mx.eval(grid)
        g_np = np.asarray(grid)
        assert np.all(np.isfinite(g_np))
        assert np.all(np.diff(g_np, axis=1) > 0)

        # All-NaN adaptive grid falls back cleanly to finite grid
        x_all_nan = np.full((8, 2), np.nan, dtype=np.float32)
        grid2 = native.compute_adaptive_grid(x_all_nan, G=4, k=3)
        mx.eval(grid2)
        assert np.all(np.isfinite(np.asarray(grid2)))

        # ReLU-KAN AMX: NaN propagates (row 0), +/-Inf outside support is finite (row 1)
        w_relu = np.ones((3, 8, 4), dtype=np.float32)
        y_rk = native.amx_relukan_forward(x_nan, w_relu, None, None, G=5, k=3, x_min=-1.0, x_max=1.0, base_act=None)
        assert np.all(np.isnan(y_rk[0]))
        assert np.all(np.isfinite(y_rk[1]))

    def test_wavelet_huge_inputs_no_nan(self):
        # Extreme x / tiny scale causes t > 1e19 -> must not produce Inf * 0 = NaN
        for wname in ("mexican_hat", "morlet", "dog"):
            layer = mlx_kans.WavKANLayer(4, 3, wavelet=wname, base_activation="none")
            layer.scale = mx.full((4, 3), 1e-5, dtype=mx.float32)
            x = mx.array([[1e16, -1e16, 0.0, 1.0]], dtype=mx.float32)
            y_metal = layer(x)
            mx.eval(y_metal)
            assert np.all(np.isfinite(np.asarray(y_metal)))
            y_amx = layer.forward_amx(x)
            assert np.all(np.isfinite(y_amx))

    def test_metal_lut_and_relukan_nan_and_inf_safe(self):
        lut = mx.ones((3, 16, 4), dtype=mx.float32)
        x = mx.array([[float("nan"), 0.0, 1e9], [-1e9, float("inf"), float("-inf")]], dtype=mx.float32)
        for interp in ("linear", "cubic"):
            y = kernels.baked_lut_kan(x, lut, None, -1.0, 1.0, interp=interp)
            mx.eval(y)
            y_np = np.asarray(y)
            assert np.all(np.isnan(y_np[0]))
            assert np.all(np.isfinite(y_np[1]))

        # Direct ObjC Metal LUT
        y_direct = native.metal_lut_forward(
            np.asarray(x), np.ones((4, 3, 16), dtype=np.float32), None, -1.0, 1.0
        )
        assert np.all(np.isnan(y_direct[0]))
        assert np.all(np.isfinite(y_direct[1]))

        # Metal ReLU-KAN: NaN propagates (row 0), +/-Inf outside support is finite (row 1)
        w_relu = mx.ones((3, 8, 4), dtype=mx.float32)
        for backend in ("metal", "fused"):
            y_rk = kernels.relu_kan(x, w_relu, None, None, -1.0, 1.0, k=3, base_act=None, backend=backend)
            mx.eval(y_rk)
            y_rk_np = np.asarray(y_rk)
            assert np.all(np.isnan(y_rk_np[0]))
            assert np.all(np.isfinite(y_rk_np[1]))

    def test_amx_thread_exit_and_concurrent_safety(self):
        layer = mlx_kans.BSplineKANLayer(16, 8, grid_size=5, spline_order=3)
        x = np.random.randn(8, 16).astype(np.float32)
        ref = layer.forward_amx(x)
        errors = []

        def worker():
            try:
                for _ in range(5):
                    out = layer.forward_amx(x)
                    assert np.allclose(out, ref, atol=1e-5)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors


class TestPythonBugsAndValidation:
    def test_fastkan_layernorm_forward_amx_matches_metal(self):
        layer = mlx_kans.FastKANLayer(8, 6, num_grids=6, use_layernorm=True)
        x = mx.random.normal((5, 8)) * 10.0 + 5.0
        y_metal = layer(x)
        mx.eval(y_metal)
        y_amx = layer.forward_amx(x)
        np.testing.assert_allclose(y_amx, np.asarray(y_metal), atol=1e-4, rtol=1e-4)

        # Also works when backend="amx" receives a NumPy array directly
        layer_amx = mlx_kans.FastKANLayer(8, 6, num_grids=6, use_layernorm=True, backend="amx")
        layer_amx.update(layer.parameters())
        y_np = layer_amx(np.asarray(x))
        assert isinstance(y_np, np.ndarray)
        np.testing.assert_allclose(y_np, np.asarray(y_metal), atol=1e-4, rtol=1e-4)

    def test_amx_cache_does_not_return_stale_weights_after_update(self):
        layer = mlx_kans.ChebyKANLayer(6, 4, degree=3)
        x = np.random.randn(4, 6).astype(np.float32)
        y1 = layer.forward_amx(x).copy()

        # Replace weights repeatedly and force GC to stress Python id() reuse
        for scale in (0.0, 2.5, -1.75):
            layer.w_poly = mx.full(layer.w_poly.shape, scale, dtype=mx.float32)
            gc.collect()
            y_amx = layer.forward_amx(x)
            y_metal = layer(mx.array(x))
            mx.eval(y_metal)
            np.testing.assert_allclose(y_amx, np.asarray(y_metal), atol=1e-4, rtol=1e-4)
        assert not np.allclose(y1, y_amx)

    def test_compile_for_inference_clones_norms_and_calibrates_fastkan_layernorm(self):
        model = mlx_kans.KAN([6, 8, 4], variant="fast", norm="layernorm", use_layernorm=True)
        cal_x = mx.random.normal((32, 6)) * 20.0 + 10.0
        baked = model.compile_for_inference(lut_size=128, calibration_x=cal_x)
        y_orig = model(cal_x)
        y_baked = baked(cal_x)
        mx.eval(y_orig, y_baked)
        max_err = float(mx.max(mx.abs(y_orig - y_baked)).item())
        assert max_err < 0.05

        # Mutating original model norm must not mutate compiled BakedKAN norm
        y_baked_before = np.asarray(baked(cal_x)).copy()
        model.norms[1].weight = mx.zeros_like(model.norms[1].weight)
        y_baked_after = np.asarray(baked(cal_x))
        np.testing.assert_allclose(y_baked_before, y_baked_after, atol=1e-6)

    def test_regularization_loss_includes_nested_submodules(self):
        gr = mlx_kans.GRKANLayer(8, 4, num_groups=2)
        gr.weight = mx.zeros_like(gr.weight)
        # rational.a/b are activation shape parameters, not edge weights
        loss = gr.regularization_loss(l1_weight=1.0)
        mx.eval(loss)
        assert float(loss.item()) == 0.0

        mk = mlx_kans.MultKANLayer(4, n_add=2, n_mult=2, variant="fast")
        loss_mk = mk.regularization_loss(l1_weight=1.0)
        mx.eval(loss_mk)
        assert float(loss_mk.item()) > 0.0

    def test_path_traversal_blocked_in_shader_loader(self):
        with pytest.raises(ValueError):
            _read_metal_text("../__init__.py")
        with pytest.raises(ValueError):
            _read_metal_text("/etc/passwd")

    def test_empty_batch_handled_cleanly(self):
        x0 = mx.zeros((0, 4), dtype=mx.float32)
        for variant in ("bspline", "fast", "faster", "relu", "cheby1", "fourier", "wav", "rational"):
            layer = mlx_kans.KANLinear(4, 3, variant=variant)
            y = layer(x0)
            mx.eval(y)
            assert y.shape == (0, 3)
            y_amx = layer.forward_amx(x0)
            assert y_amx.shape == (0, 3)

        # Empty sequence length for KANGRU
        gru = mlx_kans.KANGRU(4, 6, variant="fast")
        out, h = gru(mx.zeros((2, 0, 4), dtype=mx.float32))
        mx.eval(out, h)
        assert out.shape == (2, 0, 6)
        assert h.shape == (2, 6)

    def test_input_validation_errors(self):
        with pytest.raises(ValueError):
            mlx_kans.BSplineKANLayer(0, 4)
        with pytest.raises(ValueError):
            mlx_kans.ChebyKANLayer(4, 4, kind=3)
        with pytest.raises(ValueError):
            mlx_kans.BSplineKANLayer(4, 4, base_activation="invalid")
        with pytest.raises(ValueError):
            mlx_kans.BSplineKANLayer(4, 4, backend="cuda")
        with pytest.raises(ValueError):
            mlx_kans.KANConv2d(3, 4, kernel_size=3, stride=0)
        with pytest.raises(ValueError):
            mlx_kans.KANConv2d(3, 4, kernel_size=3, padding=-1)
        with pytest.raises(ValueError):
            mlx_kans.KANConv1d(3, 4, kernel_size=0)
        with pytest.raises(ValueError):
            mlx_kans.KANAttention(16, num_heads=0)
        with pytest.raises(ValueError):
            mlx_kans.KAN([4, 0, 2])
        with pytest.raises(ValueError):
            mlx_kans.MultKANLayer(4, n_add=0, n_mult=0)
        with pytest.raises(ValueError):
            mlx_kans.MultKANLayer(4, n_add=1, n_mult=1, mult_arity=1)
        with pytest.raises(ValueError):
            mlx_kans.BakedLUTKANLayer(mx.zeros((4, 1, 2)), x_min=-1.0, x_max=1.0)
        with pytest.raises(ValueError):
            mlx_kans.BakedLUTKANLayer(mx.zeros((4, 8, 2)), x_min=2.0, x_max=1.0)
        with pytest.raises(ValueError):
            mlx_kans.BakedLUTKANLayer(mx.zeros((4, 8, 2)), interp="quadratic")

        # Feature dim mismatch caught before Metal dispatch
        layer = mlx_kans.BSplineKANLayer(4, 3)
        with pytest.raises(ValueError):
            layer(mx.zeros((2, 5)))
        with pytest.raises(ValueError):
            layer.update_grid(mx.zeros((8, 5)))
        with pytest.raises(IndexError):
            layer.suggest_symbolic(4, 0)
        with pytest.raises(IndexError):
            layer.suggest_symbolic(0, 3)
        with pytest.raises(ValueError):
            mlx_kans.RationalActivation(init="nonexistent")
        with pytest.raises(ValueError):
            mlx_kans.JacobiKANLayer(4, 3, alpha=float("nan"))
        with pytest.raises(ValueError):
            mlx_kans.JacobiKANLayer(4, 3, beta=float("inf"))
        with pytest.raises(ValueError):
            mlx_kans.LaguerreKANLayer(4, 3, alpha=float("nan"))
        with pytest.raises(ValueError):
            mlx_kans.BSplineKANLayer(4, 3, grid_range=(float("-inf"), float("inf")))
        with pytest.raises(ValueError):
            mlx_kans.FastKANLayer(4, 3, grid_range=(float("-inf"), float("inf")))
        with pytest.raises(ValueError):
            mlx_kans.ReLUKANLayer(4, 3, grid_range=(float("-inf"), float("inf")))
        with pytest.raises(ValueError):
            mlx_kans.BakedLUTKANLayer(mx.zeros((4, 8, 3)), x_min=float("-inf"), x_max=float("inf"))
        with pytest.raises(ValueError):
            mlx_kans.KAN([4, 3], dropout=float("nan"))

        # Interior NaN knot in fit_bspline_coeffs must be rejected cleanly
        grid_bad = np.linspace(-2.0, 2.0, 12, dtype=np.float32)[None, :].repeat(2, axis=0)
        grid_bad[0, 5] = np.nan
        with pytest.raises(ValueError):
            native.fit_bspline_coeffs(
                np.zeros((4, 2), dtype=np.float32),
                np.zeros((4, 2, 3), dtype=np.float32),
                grid_bad,
                G_new=5,
                k=3,
            )

    def test_rational_init_accuracy(self):
        x = mx.linspace(-3.0, 3.0, 201)
        for name, ref_fn, max_tol in [
            ("identity", lambda t: t, 1e-6),
            ("gelu", nn.gelu, 5e-3),
            ("silu", nn.silu, 1e-3),
            ("swish", nn.silu, 1e-3),
            ("relu", nn.relu, 0.06),
        ]:
            act = mlx_kans.RationalActivation(num_groups=1, init=name)
            y = act(x[:, None])[:, 0]
            ref = ref_fn(x)
            mx.eval(y, ref)
            assert float(mx.max(mx.abs(y - ref)).item()) < max_tol

    def test_eval_edges_batch_exact_sum_and_constant_edge_scores(self):
        rng = np.random.default_rng(101)
        x = mx.array(rng.uniform(-1.5, 1.5, size=(12, 4)).astype(np.float32))
        for variant in ("bspline", "fast", "faster", "relu", "cheby1", "fourier", "wav", "rational"):
            layer = mlx_kans.KANLinear(4, 5, variant=variant)
            if layer.bias is not None:
                layer.bias = mx.array(rng.normal(0, 0.2, size=(5,)).astype(np.float32))
            y = layer(x)
            eb = layer.eval_edges_batch(x)  # [B, D_out, D_in]
            mx.eval(y, eb)
            recon = mx.sum(eb, axis=2) + (layer.bias[None, :] if layer.bias is not None else 0.0)
            mx.eval(recon)
            np.testing.assert_allclose(np.asarray(recon), np.asarray(y), atol=2e-4, rtol=2e-4)

        # Constant ChebyKAN T_0 edge must report true L1/L2 = 5.0 (not 0.0)
        ck = mlx_kans.ChebyKANLayer(3, 2, degree=3, base_activation=None, use_bias=False)
        w = np.zeros((3, 4, 2), dtype=np.float32)
        w[1, 0, 0] = 5.0
        ck.w_poly = mx.array(w)
        l1, l2 = ck.edge_scores(mx.random.normal((16, 3)))
        assert abs(l1[0, 1] - 5.0) < 1e-3
        assert abs(l2[0, 1] - 5.0) < 1e-3

        # FastKANLayer with use_layernorm=True + float64 numpy into BakedLUT.forward_amx
        fk_ln = mlx_kans.FastKANLayer(4, 3, num_grids=6, use_layernorm=True)
        y_ln = fk_ln(x)
        eb_ln = fk_ln.eval_edges_batch(x)
        mx.eval(y_ln, eb_ln)
        recon_ln = mx.sum(eb_ln, axis=2) + fk_ln.bias[None, :]
        mx.eval(recon_ln)
        np.testing.assert_allclose(np.asarray(recon_ln), np.asarray(y_ln), atol=2e-4, rtol=2e-4)

        baked_ln = fk_ln.bake_lut(lut_size=64)
        y_f64 = baked_ln.forward_amx(np.asarray(x, dtype=np.float64))
        assert y_f64.dtype == np.float32 and np.all(np.isfinite(y_f64))

    def test_mixed_dtype_fused_and_gemm_dtype_parity(self):
        x16 = mx.random.normal((6, 5)).astype(mx.float16)
        for variant in ("bspline", "fast", "faster", "relu", "cheby1", "fourier"):
            layer = mlx_kans.KANLinear(5, 7, variant=variant, dtype=mx.float32)
            layer.backend = "gemm"
            yg = layer(x16)
            layer.backend = "fused"
            yf = layer(x16)
            mx.eval(yg, yf)
            assert yg.dtype == yf.dtype == mx.float32
            np.testing.assert_allclose(np.asarray(yf), np.asarray(yg), atol=2e-3, rtol=2e-3)

    def test_nan_propagation_parity_metal_and_amx(self):
        x_nan = np.array([[np.nan, 0.5, -0.5, 0.2]], dtype=np.float32)
        for cls in (mlx_kans.FastKANLayer, mlx_kans.FasterKANLayer):
            layer = cls(4, 4, num_grids=8, base_activation="none")
            for bk in ("gemm", "fused"):
                layer.backend = bk
                ym = layer(mx.array(x_nan))
                mx.eval(ym)
                assert np.all(np.isnan(np.asarray(ym)))
            assert np.all(np.isnan(layer.forward_amx(x_nan)))

        for act in ("silu", "gelu", "tanh", "relu", "identity"):
            bs = mlx_kans.BSplineKANLayer(4, 4, grid_size=4, base_activation=act)
            for bk in ("gemm", "fused"):
                bs.backend = bk
                ym = bs(mx.array(x_nan))
                mx.eval(ym)
                assert np.all(np.isnan(np.asarray(ym)))
            assert np.all(np.isnan(bs.forward_amx(x_nan)))

    def test_clamped_bspline_knots_partition_of_unity(self):
        for k in (1, 2, 3, 4):
            G = 4
            interior = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
            t = np.concatenate([np.zeros(k, dtype=np.float32), interior, np.ones(k, dtype=np.float32)])
            grid = np.broadcast_to(t[None, :], (2, t.shape[0])).copy()
            x = np.array([[0.0, 1.0], [0.1, 0.9], [0.5, 0.5]], dtype=np.float32)
            bm = kernels.bspline_basis(mx.array(x), mx.array(grid), k=k)
            mx.eval(bm)
            bc = native.bspline_basis_cpu(x, grid, G=G, k=k)
            np.testing.assert_allclose(np.asarray(bm), bc, atol=1e-5)
            np.testing.assert_allclose(np.sum(np.asarray(bm), axis=-1), np.ones((3, 2)), atol=1e-5)
            # Clamped endpoints interpolate strictly: N_0(0)=1, N_{K-1}(1)=1
            assert abs(float(bm[0, 0, 0].item()) - 1.0) < 1e-5
            assert abs(float(bm[0, 1, -1].item()) - 1.0) < 1e-5

    def test_gelu_neg_inf_no_nan_all_backends(self):
        x_ninf = np.array([[-np.inf, 0.0, 0.0, 0.0]], dtype=np.float32)
        bs = mlx_kans.BSplineKANLayer(4, 3, grid_size=4, spline_order=3, base_activation="gelu")
        bs.w_base = mx.ones((4, 3), dtype=mx.float32)
        bs.w_spl = mx.zeros_like(bs.w_spl)
        for bk in ("gemm", "fused"):
            bs.backend = bk
            y = bs(mx.array(x_ninf))
            mx.eval(y)
            assert np.isfinite(np.asarray(y)).all(), f"bspline gelu {bk} produced non-finite on -inf"
            g = mx.grad(lambda inp: bs(inp).sum())(mx.array(x_ninf))
            mx.eval(g)
            assert np.isfinite(np.asarray(g)).all(), f"bspline gelu {bk} grad non-finite on -inf"
        ya = bs.forward_amx(x_ninf)
        assert np.isfinite(ya).all()
        ws_odk = np.transpose(np.asarray(bs.w_spl), (2, 0, 1))
        wb_od = np.transpose(np.asarray(bs.w_base), (1, 0))
        yd = native.metal_bspline_forward(x_ninf, bs.grid, ws_odk, wb_od, bs.bias, G=4, k=3, base_act="gelu")
        assert np.isfinite(yd).all()

    def test_wavkan_nan_scale_and_shannon_inf_handling(self):
        # NaN scale must propagate NaN in both Metal, AMX, and eval_edge_grid
        wk = mlx_kans.WavKANLayer(4, 3, wavelet="mexican_hat", base_activation="none")
        wk.scale = mx.array(np.full((4, 3), np.nan, dtype=np.float32))
        x_ok = mx.ones((2, 4), dtype=mx.float32)
        ym = wk(x_ok)
        eg = wk.eval_edge_grid(mx.linspace(-1.0, 1.0, 8))
        mx.eval(ym, eg)
        assert np.isnan(np.asarray(ym)).all()
        assert np.isnan(np.asarray(eg)).all()
        assert np.isnan(wk.forward_amx(x_ok)).all()

        # Shannon wavelet with inf t (huge x / tiny scale or +-inf x) must return finite 0, not NaN
        wk_sh = mlx_kans.WavKANLayer(4, 3, wavelet="shannon", base_activation="none")
        wk_sh.scale = mx.full((4, 3), 1e-5, dtype=mx.float32)
        x_inf = mx.array([[1e35, -1e35, float("inf"), float("-inf")]], dtype=mx.float32)
        ys_m = wk_sh(x_inf)
        gs_m = mx.grad(lambda a: wk_sh(a).sum())(x_inf)
        eb_sh = wk_sh.eval_edges_batch(x_inf)
        mx.eval(ys_m, gs_m, eb_sh)
        assert np.isfinite(np.asarray(ys_m)).all()
        assert np.isfinite(np.asarray(gs_m)).all()
        assert np.isfinite(np.asarray(eb_sh)).all()
        assert np.isfinite(wk_sh.forward_amx(x_inf)).all()

    def test_high_deg_orthonormal_hermite_and_damped_laguerre_no_overflow(self):
        x_h = mx.array([[10.0, -10.0, 5.0, -5.0]], dtype=mx.float32)
        for phys in (False, True):
            layer = mlx_kans.HermiteKANLayer(4, 3, degree=32, physicists=phys, normalize=True)
            for bk in ("gemm", "fused"):
                layer.backend = bk
                ym = layer(x_h)
                gm = mx.grad(lambda a, m=layer: m(a).sum())(x_h)
                mx.eval(ym, gm)
                assert np.isfinite(np.asarray(ym)).all()
                assert np.isfinite(np.asarray(gm)).all()
            ya = layer.forward_amx(x_h)
            assert np.isfinite(ya).all()
            np.testing.assert_allclose(ya, np.asarray(ym), rtol=1e-3, atol=1e-3)

        x_l = mx.array([[10.0, 50.0, 150.0, 300.0]], dtype=mx.float32)
        lag = mlx_kans.LaguerreKANLayer(4, 3, degree=32, damped=True)
        for bk in ("gemm", "fused"):
            lag.backend = bk
            ym = lag(x_l)
            gm = mx.grad(lambda a: lag(a).sum())(x_l)
            mx.eval(ym, gm)
            assert np.isfinite(np.asarray(ym)).all()
            assert np.isfinite(np.asarray(gm)).all()
        ya = lag.forward_amx(x_l)
        assert np.isfinite(ya).all()
        np.testing.assert_allclose(ya, np.asarray(ym), rtol=1e-3, atol=1e-3)

    def test_adaptive_grid_large_offset_and_constant_eps0(self):
        # Huge constant input must still produce strictly increasing float32 knots
        x_huge = np.full((32, 2), 1e8, dtype=np.float32)
        g_huge = native.compute_adaptive_grid(x_huge, G=5, k=3, grid_eps=0.0, margin=0.01)
        mx.eval(g_huge)
        g_np = np.asarray(g_huge)
        assert np.all(np.isfinite(g_np))
        assert np.all(np.diff(g_np, axis=1) > 0)

        # Constant input with grid_eps=0.0 must produce evenly spaced non-collapsed intervals
        x_const = np.full((32, 2), 3.0, dtype=np.float32)
        g_const = native.compute_adaptive_grid(x_const, G=5, k=3, grid_eps=0.0, margin=0.01)
        mx.eval(g_const)
        gc_np = np.asarray(g_const)
        diffs = np.diff(gc_np[0, 3 : 3 + 6])
        np.testing.assert_allclose(diffs, np.full(5, 0.004, dtype=np.float32), rtol=1e-3, atol=1e-5)

        # Constant input with margin=0.0 and grid_eps=0.0 expands to non-degenerate [mid-1, mid+1]
        g_const0 = native.compute_adaptive_grid(x_const, G=5, k=3, grid_eps=0.0, margin=0.0)
        mx.eval(g_const0)
        gc0_np = np.asarray(g_const0)
        assert float(gc0_np[0, 5 + 3] - gc0_np[0, 3]) > 1.0

    def test_fit_bspline_rejects_nan_y_and_nonmonotonic_grid(self):
        x2 = np.linspace(-1.0, 1.0, 32, dtype=np.float32).reshape(16, 2)
        grid = native.compute_adaptive_grid(x2, G=4, k=3)
        y_nan = np.zeros((16, 2, 3), dtype=np.float32)
        y_nan[0, 0, 0] = np.nan
        with pytest.raises(ValueError):
            native.fit_bspline_coeffs(x2, y_nan, grid, G_new=4, k=3)

        grid_desc = np.linspace(2.0, -2.0, 12, dtype=np.float32)[None, :].repeat(2, axis=0)
        with pytest.raises(ValueError):
            native.fit_bspline_coeffs(x2, np.ones((16, 2, 3), dtype=np.float32), grid_desc, G_new=5, k=3)

    def test_fit_symbolic_validation_and_large_offset(self):
        x = np.linspace(-1.5, 1.5, 200, dtype=np.float32)
        y = (1e5 + 0.5 * x * x).astype(np.float32)
        fits = native.fit_symbolic_1d(x, y, top_k=3)
        assert fits[0]["r2"] > 0.9999
        assert any(f["name"] == "x^2" and f["r2"] > 0.9999 for f in fits)

        with pytest.raises(ValueError):
            native.fit_symbolic_1d(x, y, top_k=0)
        layer = mlx_kans.BSplineKANLayer(3, 2)
        with pytest.raises(ValueError):
            layer.suggest_symbolic(0, 0, top_k=0)

    def test_empty_batch_amx_and_int32_mixed_dtype_parity(self):
        x0_16 = mx.zeros((0, 6), dtype=mx.float16)
        x_16 = mx.random.uniform(-0.8, 0.8, (4, 6)).astype(mx.float16)
        x_i32 = mx.array(np.random.default_rng(7).integers(-1, 2, size=(8, 6)).astype(np.int32))
        x_f32 = x_i32.astype(mx.float32)
        for variant in ("bspline", "fast", "faster", "relu", "cheby1", "fourier", "wav", "rational"):
            layer = mlx_kans.KANLinear(6, 5, variant=variant, dtype=mx.float32)
            # B=0 mixed dtype matches non-empty dtype
            y0 = layer(x0_16)
            mx.eval(y0)
            assert y0.dtype == mx.float32 and y0.shape == (0, 5)
            # int32 input promoted cleanly to float32 (not truncated to int32)
            yi = layer(x_i32)
            yf = layer(x_f32)
            mx.eval(yi, yf)
            assert yi.dtype == mx.float32
            np.testing.assert_allclose(np.asarray(yi), np.asarray(yf), rtol=1e-5, atol=1e-5)
            # AMX backend mixed dtype matches Metal dtype
            layer.backend = "amx"
            ya = layer(x_16)
            mx.eval(ya)
            assert ya.dtype == mx.float32

    def test_wavkan_vjp_mixed_dtype_no_fp16_truncation(self):
        x = mx.random.normal((4, 3)).astype(mx.float16)
        ww = mx.random.normal((3, 5)).astype(mx.float16)
        mu = mx.zeros((3, 5), dtype=mx.float32)
        sc = mx.ones((3, 5), dtype=mx.float32)
        wb = mx.random.normal((3, 5)).astype(mx.float32)
        b = mx.zeros((5,), dtype=mx.float32)
        v_big = mx.full((4, 5), 1e6, dtype=mx.float32)
        grads = mx.grad(
            lambda x_, ww_, mu_, sc_, wb_, b_: mx.sum(kernels.wav_kan(x_, ww_, mu_, sc_, wb_, b_) * v_big),
            argnums=(0, 1, 2, 3, 4, 5),
        )(x, ww, mu, sc, wb, b)
        mx.eval(*grads)
        assert grads[2].dtype == mx.float32 and np.isfinite(np.asarray(grads[2])).all()
        assert grads[3].dtype == mx.float32 and np.isfinite(np.asarray(grads[3])).all()

    def test_amx_inplace_weight_mutation_not_stale(self):
        layer = mlx_kans.ChebyKANLayer(4, 3, degree=3)
        x = np.random.default_rng(1).normal(0, 1.0, (4, 4)).astype(np.float32)
        _ = layer.forward_amx(x)
        layer.w_poly[0, 0, 0] = 100.0
        mx.eval(layer.w_poly)
        y_metal = layer(mx.array(x))
        mx.eval(y_metal)
        y_amx = layer.forward_amx(x)
        np.testing.assert_allclose(y_amx, np.asarray(y_metal), atol=1e-4, rtol=1e-4)

    def test_baked_layers_and_models_fully_frozen(self):
        from mlx.utils import tree_flatten

        fk = mlx_kans.FastKANLayer(6, 4, use_layernorm=True)
        baked_layer = fk.bake_lut(lut_size=32)
        assert len(tree_flatten(baked_layer.trainable_parameters())) == 0

        model = mlx_kans.KAN([6, 6, 4], variant="fast", norm="layernorm", use_layernorm=True)
        baked_model = model.compile_for_inference(lut_size=32)
        assert len(tree_flatten(baked_model.trainable_parameters())) == 0

    def test_multkan_kan_and_bakedkan_amx_numpy_inputs(self):
        x_np = np.random.default_rng(2).normal(0, 1.0, (5, 4)).astype(np.float32)

        mk = mlx_kans.MultKANLayer(4, n_add=2, n_mult=2, variant="bspline", backend="amx")
        ymk = mk(x_np)
        assert isinstance(ymk, np.ndarray) and ymk.shape == (5, 4)

        m = mlx_kans.KAN([4, 6, 3], variant="fast", norm="layernorm", backend="amx")
        ym = m(x_np)
        assert isinstance(ym, np.ndarray) and ym.shape == (5, 3)

        baked = m.compile_for_inference(lut_size=32, backend="amx")
        yb = baked(x_np)
        assert isinstance(yb, np.ndarray) and yb.shape == (5, 3)

    def test_base_class_eval_edge_grid_nonzero_origin_and_3d_eval_edges_batch(self):
        class DummyAdditiveKAN(mlx_kans.KANLayerBase):
            def __init__(self):
                super().__init__(3, 2)
                self.bias = mx.array([1.0, -1.0], dtype=mx.float32)

            def __call__(self, x):
                s = mx.sum(mx.cos(x) + 2.0, axis=-1, keepdims=True)
                return mx.broadcast_to(s, (*x.shape[:-1], 2)) + self.bias

        dc = DummyAdditiveKAN()
        baked = dc.bake_lut(lut_size=128, x_range=(-2.0, 2.0), interp="cubic")
        x = mx.random.uniform(-1.5, 1.5, (6, 3))
        y_ref = dc(x)
        y_bak = baked(x)
        mx.eval(y_ref, y_bak)
        np.testing.assert_allclose(np.asarray(y_bak), np.asarray(y_ref), atol=1e-2, rtol=1e-2)

        # 3D eval_edges_batch across all layer subclasses
        x3 = mx.random.uniform(-1.0, 1.0, (2, 3, 4))
        for variant in ("bspline", "fast", "faster", "relu", "cheby1", "fourier", "wav", "rational"):
            layer = mlx_kans.KANLinear(4, 5, variant=variant)
            eb = layer.eval_edges_batch(x3)
            mx.eval(eb)
            assert eb.shape == (2, 3, 5, 4)

    def test_compile_for_inference_empty_and_nan_calibration(self):
        m = mlx_kans.KAN([4, 4, 2], variant="fast")
        with pytest.raises(ValueError):
            m.compile_for_inference(calibration_x=mx.zeros((0, 4)))

        x_nan = mx.array([[float("nan"), 0.0, 1.0, -1.0], [0.5, -0.5, 0.2, 0.3]], dtype=mx.float32)
        baked = m.compile_for_inference(calibration_x=x_nan)
        y = baked(mx.zeros((2, 4)))
        mx.eval(y)
        assert np.isfinite(np.asarray(y)).all()

    def test_mixed_precision_norm_dtype_preservation_and_katblock_dropout(self):
        fk = mlx_kans.FastKANLayer(8, 6, use_layernorm=True, dtype=mx.float16)
        y_fk = fk(mx.random.normal((4, 8)).astype(mx.float16))
        mx.eval(y_fk)
        assert y_fk.dtype == mx.float16

        m = mlx_kans.KAN([4, 6, 3], variant="fast", norm="layernorm", dtype=mx.float16)
        y_m = m(mx.random.normal((4, 4)).astype(mx.float16))
        mx.eval(y_m)
        assert y_m.dtype == mx.float16

        kb = mlx_kans.KATBlock(d_model=16, num_heads=4, d_ff=32, ffn_variant="fast", dropout=0.25, dtype=mx.float16)
        assert any(isinstance(sub, nn.Dropout) for sub in kb.modules())
        x16 = mx.random.normal((2, 6, 16)).astype(mx.float16)
        mask = nn.MultiHeadAttention.create_additive_causal_mask(6).astype(mx.float16)
        y_kb = kb(x16, mask=mask)
        mx.eval(y_kb)
        assert y_kb.dtype == mx.float16

        with pytest.raises(ValueError):
            mlx_kans.KATBlock(d_model=16, num_heads=4, d_ff=0, ffn_variant="fast")

    def test_conv_and_recurrent_and_attention_validation(self):
        with pytest.raises(ValueError):
            mlx_kans.KANConv2d(3, 4, kernel_size=True)
        with pytest.raises(ValueError):
            mlx_kans.KANConv2d(3, 4, kernel_size=(3, 3, 3))
        with pytest.raises(ValueError):
            mlx_kans.KANConv1d(3, 4, kernel_size=False)

        c2 = mlx_kans.KANConv2d(3, 4, kernel_size=1, padding=1)
        with pytest.raises(ValueError):
            c2(mx.zeros((1, 0, 4, 3)))

        cell = mlx_kans.KANGRUCell(4, 6)
        y1d = cell(mx.random.normal((4,)))
        mx.eval(y1d)
        assert y1d.shape == (6,)
        with pytest.raises(ValueError):
            cell(mx.zeros((2, 5)))

        gru = mlx_kans.KANGRU(4, 6)
        with pytest.raises(ValueError):
            gru(mx.zeros((2, 5, 4)), h0=mx.zeros((3, 6)))

        attn = mlx_kans.KANAttention(16, num_heads=4)
        with pytest.raises(ValueError):
            attn(mx.zeros((2, 16)))
        y_empty = attn(mx.zeros((2, 0, 16)))
        mx.eval(y_empty)
        assert y_empty.shape == (2, 0, 16)

    def test_multichunk_and_uniform_group_vjps_and_bspline_higher_k(self):
        rng = np.random.default_rng(77)
        # Rational uniform_group=True SIMD reduction VJP (D=64, G=2, B=100)
        B, D, G = 100, 64, 2
        x = mx.array(rng.choice([-1.0, 1.0], (B, D)).astype(np.float32) * rng.uniform(0.3, 1.2, (B, D)).astype(np.float32))
        a = mx.array(rng.normal(0, 0.2, (G, 6)).astype(np.float32))
        b = mx.array(rng.uniform(0.1, 0.3, (G, 4)).astype(np.float32))
        v = mx.array(rng.normal(0, 1.0, (B, D)).astype(np.float32))

        def ref_rat(x_, a_, b_):
            xg = x_.reshape(B, G, D // G)
            P = a_[:, 5:6]
            for i in range(4, -1, -1):
                P = P * xg + a_[:, i : i + 1]
            S = b_[:, 3:4]
            for j in range(2, -1, -1):
                S = S * xg + b_[:, j : j + 1]
            S = S * xg
            return (P / (1.0 + mx.abs(S))).reshape(B, D)

        gm = mx.grad(lambda x_, a_, b_: mx.sum(kernels.rational_activation(x_, a_, b_) * v), argnums=(0, 1, 2))(x, a, b)
        gr = mx.grad(lambda x_, a_, b_: mx.sum(ref_rat(x_, a_, b_) * v), argnums=(0, 1, 2))(x, a, b)
        mx.eval(*gm, *gr)
        for m_g, r_g in zip(gm, gr):
            np.testing.assert_allclose(np.asarray(m_g), np.asarray(r_g), rtol=2e-3, atol=2e-3)

        # BSpline multi-chunk (B=100) and higher k=4,5 with D_out=40 (multi-SIMD loop)
        for k in (3, 4, 5):
            Din, Dout, Gs = 5, 40, 4
            K = Gs + k
            xb = mx.array(rng.uniform(-0.85, 0.85, (100, Din)).astype(np.float32))
            h = 2.0 / Gs
            knots = np.linspace(-1.0 - k * h, 1.0 + k * h, Gs + 2 * k + 1, dtype=np.float32)
            grid = mx.array(np.broadcast_to(knots[None, :], (Din, knots.size)).copy())
            ws = mx.array(rng.normal(0, 0.2, (Din, K, Dout)).astype(np.float32))
            wb = mx.array(rng.normal(0, 0.2, (Din, Dout)).astype(np.float32))
            bi = mx.array(rng.normal(0, 0.1, (Dout,)).astype(np.float32))
            vb = mx.array(rng.normal(0, 1.0, (100, Dout)).astype(np.float32))
            gf = mx.grad(
                lambda x_, w_, wb_, b_, g=grid, deg=k, v=vb: mx.sum(kernels.bspline_kan(x_, g, w_, wb_, b_, k=deg, backend="fused") * v),
                argnums=(0, 1, 2, 3),
            )(xb, ws, wb, bi)
            gg = mx.grad(
                lambda x_, w_, wb_, b_, g=grid, deg=k, v=vb: mx.sum(kernels.bspline_kan(x_, g, w_, wb_, b_, k=deg, backend="gemm") * v),
                argnums=(0, 1, 2, 3),
            )(xb, ws, wb, bi)
            mx.eval(*gf, *gg)
            for a_g, r_g in zip(gf, gg):
                np.testing.assert_allclose(np.asarray(a_g), np.asarray(r_g), rtol=2e-3, atol=2e-3)

    def test_silu_neg_inf_parity_across_backends(self):
        x = mx.array([[-float("inf"), -50.0, 0.0, 50.0, float("inf")]], dtype=mx.float32)
        for cls, kw in [
            (mlx_kans.BSplineKANLayer, {"grid_size": 4, "spline_order": 3}),
            (mlx_kans.FastKANLayer, {"num_grids": 5}),
            (mlx_kans.ReLUKANLayer, {"grid_size": 4, "k": 3}),
            (mlx_kans.ChebyKANLayer, {"degree": 4}),
        ]:
            layer = cls(5, 4, base_activation="silu", use_bias=True, **kw)
            layer.backend = "gemm"
            y_gemm = layer(x)
            layer.backend = "fused"
            y_fused = layer(x)
            layer.backend = "amx"
            y_amx = layer(x)
            mx.eval(y_gemm, y_fused, y_amx)
            a, b, c = np.asarray(y_gemm), np.asarray(y_fused), np.asarray(y_amx)
            assert not np.any(np.isnan(a)), f"{cls.__name__} gemm produced NaN on -inf"
            assert np.array_equal(np.isinf(a), np.isinf(b))
            assert np.array_equal(np.isinf(a), np.isinf(c))

    def test_vec4_fused_kernels_odd_dout_parity(self):
        rng = np.random.default_rng(123)
        for dout in (1, 2, 3, 5, 7):
            x = mx.array(rng.standard_normal((3, 6)).astype(np.float32))
            for layer in [
                mlx_kans.FastKANLayer(6, dout, num_grids=6, base_activation="silu"),
                mlx_kans.FasterKANLayer(6, dout, num_grids=6, base_activation="gelu"),
                mlx_kans.ReLUKANLayer(6, dout, grid_size=5, k=3, base_activation="tanh"),
                mlx_kans.ChebyKANLayer(6, dout, degree=5, base_activation="relu"),
                mlx_kans.FourierKANLayer(6, dout, grid_size=5, base_activation="silu"),
            ]:
                layer.backend = "gemm"
                yg = layer(x)
                layer.backend = "fused"
                yf = layer(x)
                mx.eval(yg, yf)
                np.testing.assert_allclose(np.asarray(yg), np.asarray(yf), atol=3e-4, rtol=3e-4)

            base = mlx_kans.BSplineKANLayer(6, dout, grid_size=5, spline_order=3)
            for interp in ("linear", "cubic"):
                lut = base.bake_lut(lut_size=64, interp=interp)
                y_gpu = lut(x)
                lut.backend = "amx"
                y_amx = lut(x)
                mx.eval(y_gpu, y_amx)
                np.testing.assert_allclose(np.asarray(y_gpu), np.asarray(y_amx), atol=2e-4, rtol=2e-4)

    def test_sparse_amx_small_batch_and_tiled_wavkan_amx(self):
        rng = np.random.default_rng(456)
        for B in (1, 2):
            for dout in (1, 3, 5, 13):
                x = mx.array(rng.uniform(-1.3, 1.3, (B, 6)).astype(np.float32))
                for k in (1, 2, 3, 5):
                    bs = mlx_kans.BSplineKANLayer(6, dout, grid_size=6, spline_order=k, base_activation="silu")
                    bs.backend = "gemm"; yg = bs(x)
                    bs.backend = "amx"; ya = bs(x)
                    mx.eval(yg, ya)
                    np.testing.assert_allclose(np.asarray(yg), np.asarray(ya), atol=2e-4, rtol=2e-4)

                    rk = mlx_kans.ReLUKANLayer(6, dout, grid_size=6, k=k, base_activation="gelu")
                    rk.backend = "gemm"; yg = rk(x)
                    rk.backend = "amx"; ya = rk(x)
                    mx.eval(yg, ya)
                    np.testing.assert_allclose(np.asarray(yg), np.asarray(ya), atol=2e-4, rtol=2e-4)

        # Multi-tile WavKAN AMX (Din=48, Dout=65 > 2048 elements/tile + odd Dout) across all 4 wavelets
        x_big = mx.array(rng.standard_normal((4, 48)).astype(np.float32))
        for wav in ("mexican_hat", "morlet", "dog", "shannon"):
            wl = mlx_kans.WavKANLayer(48, 65, wavelet=wav, base_activation="silu", use_bias=True)
            y_gpu = wl(x_big)
            wl.backend = "amx"
            y_amx = wl(x_big)
            mx.eval(y_gpu, y_amx)
            np.testing.assert_allclose(np.asarray(y_gpu), np.asarray(y_amx), atol=5e-4, rtol=5e-4)

    def test_wavkan_vjp_wbase_gemm_gradient_parity(self):
        rng = np.random.default_rng(789)
        x = mx.array(rng.standard_normal((4, 5)).astype(np.float32))
        for wav in ("mexican_hat", "morlet", "dog", "shannon"):
            for act in ("silu", "gelu", "tanh", "relu", "identity"):
                wl = mlx_kans.WavKANLayer(5, 6, wavelet=wav, base_activation=act, use_bias=True)
                v = mx.array(rng.standard_normal((4, 6)).astype(np.float32))
                g = nn.value_and_grad(wl, lambda m, c=v: mx.sum(m(x) * c))(wl)[1]
                mx.eval(g)
                # Verify analytical w_base grad == act(x).T @ v
                act_fn = {
                    "silu": nn.silu,
                    "gelu": nn.gelu_approx,
                    "tanh": mx.tanh,
                    "relu": nn.relu,
                    "identity": lambda t: t,
                }[act]
                ref_gwb = mx.matmul(act_fn(x).T, v)
                mx.eval(ref_gwb)
                np.testing.assert_allclose(np.asarray(g["w_base"]), np.asarray(ref_gwb), atol=2e-4, rtol=2e-4)




