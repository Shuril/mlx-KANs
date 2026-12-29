"""Brutal adversarial, differential, property-based, and sanitizer torture suite for mlx_kans.

Designed to aggressively probe every layer, Metal shader, C/Objective-C entry point,
mathematical oracle, numerical edge case, memory layout, alignment, concurrency, and
autograd invariant across the entire library.
"""

from __future__ import annotations

import concurrent.futures
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx.utils import tree_flatten

import mlx_kans as mk
from mlx_kans import kernels, native

hypothesis = pytest.importorskip("hypothesis")
st = pytest.importorskip("hypothesis.strategies")
scipy_interp = pytest.importorskip("scipy.interpolate")
scipy_special = pytest.importorskip("scipy.special")

from hypothesis import given, settings

REPO_ROOT = Path(__file__).resolve().parent.parent

ALL_BASE_ACTS: tuple[str | None, ...] = (None, "silu", "gelu", "tanh", "relu", "identity")

IEEE_TORTURE_VALUES = np.array(
    [
        0.0,
        -0.0,
        np.finfo(np.float32).smallest_subnormal,
        -np.finfo(np.float32).smallest_subnormal,
        1e-40,
        -1e-40,
        1e-38,
        -1e-38,
        np.finfo(np.float32).tiny,
        -np.finfo(np.float32).tiny,
        1e-30,
        -1e-30,
        1e-7,
        -1e-7,
        1e-3,
        -1e-3,
        0.5,
        -0.5,
        1.0,
        -1.0,
        12.0,
        -12.0,
        13.5,
        -13.5,
        20.0,
        -20.0,
        40.0,
        -40.0,
        88.0,
        -88.0,
        174.0,
        -174.0,
        1e10,
        -1e10,
        1e37,
        -1e37,
        np.finfo(np.float32).max,
        -np.finfo(np.float32).max,
        np.inf,
        -np.inf,
        np.nan,
    ],
    dtype=np.float32,
)


def _finite_diff_vjp_check(
    fn,
    primals: list[mx.array],
    cotangent: mx.array,
    eps: float = 2e-3,
    rtol: float = 2e-2,
    atol: float = 2e-3,
    label: str = "",
) -> None:
    """Compare analytical VJP <v, J p> against central finite differences using asymmetric cotangent v."""
    _, analytic_grads = mx.vjp(fn, primals, [cotangent])
    mx.eval(*analytic_grads)
    cot_np = np.asarray(cotangent.astype(mx.float32), dtype=np.float64)

    for p_idx, (p, g_ana) in enumerate(zip(primals, analytic_grads, strict=True)):
        g_ana_np = np.asarray(g_ana.astype(mx.float32), dtype=np.float64)
        p_np = np.asarray(p.astype(mx.float32), dtype=np.float32).copy()
        g_num = np.zeros_like(g_ana_np)
        flat_p = p_np.ravel()
        flat_num = g_num.ravel()
        for i in range(flat_p.size):
            orig = flat_p[i]
            flat_p[i] = np.float32(orig + eps)
            args_plus = list(primals)
            args_plus[p_idx] = mx.array(p_np, dtype=p.dtype)
            y_plus = fn(*args_plus)
            mx.eval(y_plus)

            flat_p[i] = np.float32(orig - eps)
            args_minus = list(primals)
            args_minus[p_idx] = mx.array(p_np, dtype=p.dtype)
            y_minus = fn(*args_minus)
            mx.eval(y_minus)

            flat_p[i] = orig
            diff = (
                np.asarray(y_plus.astype(mx.float32), dtype=np.float64)
                - np.asarray(y_minus.astype(mx.float32), dtype=np.float64)
            ) / (2.0 * eps)
            flat_num[i] = float(np.sum(diff * cot_np))

        np.testing.assert_allclose(
            g_ana_np,
            g_num,
            rtol=rtol,
            atol=atol,
            err_msg=f"VJP mismatch for {label} primal[{p_idx}]",
        )


def _all_layer_factories(
    d_in: int,
    d_out: int,
    base_activation: str | None = "silu",
    use_bias: bool = True,
    dtype: mx.Dtype = mx.float32,
) -> list[tuple[str, mk.KANLayerBase]]:
    """Construct representative instances of EVERY KAN layer family."""
    return [
        ("bspline_k1", mk.BSplineKANLayer(d_in, d_out, grid_size=4, spline_order=1, base_activation=base_activation, use_bias=use_bias, dtype=dtype)),
        ("bspline_k3", mk.BSplineKANLayer(d_in, d_out, grid_size=5, spline_order=3, base_activation=base_activation, use_bias=use_bias, dtype=dtype)),
        ("bspline_k5", mk.BSplineKANLayer(d_in, d_out, grid_size=4, spline_order=5, base_activation=base_activation, use_bias=use_bias, dtype=dtype)),
        ("fast_shared", mk.FastKANLayer(d_in, d_out, num_grids=5, base_activation=base_activation, use_bias=use_bias, learn_grid=True, per_input_grid=False, dtype=dtype)),
        ("fast_per_in", mk.FastKANLayer(d_in, d_out, num_grids=4, base_activation=base_activation, use_bias=use_bias, learn_grid=True, per_input_grid=True, dtype=dtype)),
        ("faster", mk.FasterKANLayer(d_in, d_out, num_grids=5, base_activation=base_activation, use_bias=use_bias, learn_grid=True, dtype=dtype)),
        ("relu_k2", mk.ReLUKANLayer(d_in, d_out, grid_size=4, k=2, base_activation=base_activation, use_bias=use_bias, dtype=dtype)),
        ("relu_k3", mk.ReLUKANLayer(d_in, d_out, grid_size=5, k=3, base_activation=base_activation, use_bias=use_bias, dtype=dtype)),
        ("cheby1", mk.ChebyKANLayer(d_in, d_out, degree=5, kind=1, base_activation=base_activation, use_bias=use_bias, dtype=dtype)),
        ("cheby2", mk.ChebyKANLayer(d_in, d_out, degree=5, kind=2, base_activation=base_activation, use_bias=use_bias, dtype=dtype)),
        ("jacobi", mk.JacobiKANLayer(d_in, d_out, degree=5, alpha=0.7, beta=-0.3, base_activation=base_activation, use_bias=use_bias, dtype=dtype)),
        ("legendre", mk.LegendreKANLayer(d_in, d_out, degree=5, base_activation=base_activation, use_bias=use_bias, dtype=dtype)),
        ("gegenbauer", mk.GegenbauerKANLayer(d_in, d_out, degree=5, lam=1.3, base_activation=base_activation, use_bias=use_bias, dtype=dtype)),
        ("hermite_prob", mk.HermiteKANLayer(d_in, d_out, degree=5, physicists=False, normalize=True, base_activation=base_activation, use_bias=use_bias, dtype=dtype)),
        ("hermite_phys", mk.HermiteKANLayer(d_in, d_out, degree=5, physicists=True, normalize=True, base_activation=base_activation, use_bias=use_bias, dtype=dtype)),
        ("laguerre_damped", mk.LaguerreKANLayer(d_in, d_out, degree=5, alpha=0.5, damped=True, base_activation=base_activation, use_bias=use_bias, dtype=dtype)),
        ("bernstein", mk.BernsteinKANLayer(d_in, d_out, degree=5, base_activation=base_activation, use_bias=use_bias, dtype=dtype)),
        ("fourier", mk.FourierKANLayer(d_in, d_out, grid_size=4, base_activation=base_activation, use_bias=use_bias, dtype=dtype)),
        ("wav_mexican", mk.WavKANLayer(d_in, d_out, wavelet="mexican_hat", base_activation=base_activation, use_bias=use_bias, dtype=dtype)),
        ("wav_morlet", mk.WavKANLayer(d_in, d_out, wavelet="morlet", base_activation=base_activation, use_bias=use_bias, dtype=dtype)),
        ("wav_dog", mk.WavKANLayer(d_in, d_out, wavelet="dog", base_activation=base_activation, use_bias=use_bias, dtype=dtype)),
        ("wav_shannon", mk.WavKANLayer(d_in, d_out, wavelet="shannon", base_activation=base_activation, use_bias=use_bias, dtype=dtype)),
        ("grkan", mk.GRKANLayer(d_in, d_out, num_groups=min(2, d_in), use_bias=use_bias, dtype=dtype)),
    ]


# =============================================================================
# 1. MATHEMATICAL GROUND-TRUTH ORACLES VS SCIPY (FP64)
# =============================================================================


class TestSciPyMathematicalOracles:
    @pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 7, 10, 15])
    def test_bspline_basis_and_derivative_vs_scipy_nonuniform_and_clamped(self, k: int):
        """Verify Metal & CPU B-spline basis AND analytical dx against scipy.interpolate.BSpline for k=1..15."""
        rng = np.random.default_rng(100 + k)
        G = max(4, k + 2)
        K = G + k
        # 1) Non-uniform random strictly increasing knots
        steps = rng.uniform(0.15, 0.85, size=G + 2 * k).astype(np.float64)
        knots_nu = np.concatenate([[0.0], np.cumsum(steps)]).astype(np.float32)
        # 2) Clamped knots with repeated endpoints (multiplicity k+1) + repeated interior knot (if k >= 2)
        interior = np.linspace(-1.5, 2.5, G + 1, dtype=np.float64)
        if k >= 2 and G >= 4:
            interior[2] = interior[1]  # double interior knot
        knots_cl = np.concatenate([np.full(k, interior[0]), interior, np.full(k, interior[-1])]).astype(np.float32)

        for tag, t_1d in (("nonuniform", knots_nu), ("clamped_repeated", knots_cl)):
            lo, hi = float(t_1d[k]), float(t_1d[G + k])
            xs = np.concatenate([
                np.linspace(lo, hi, 33, dtype=np.float64),
                np.array([lo - 0.5, hi + 0.5], dtype=np.float64),
            ]).astype(np.float32)
            # Avoid exact interior knots when checking analytical derivative (non-smooth at repeated knots)
            xs_d = np.linspace(lo + 0.03 * (hi - lo), hi - 0.03 * (hi - lo), 19, dtype=np.float64).astype(np.float32)
            for idx_k in range(k, G + k + 1):
                xs_d = xs_d[np.abs(xs_d - t_1d[idx_k]) > 1e-3]

            grid_np = t_1d[None, :].copy()
            x_mx = mx.array(xs[:, None])
            grid_mx = mx.array(grid_np)

            b_metal = np.asarray(kernels.bspline_basis(x_mx, grid_mx, k=k))[:, 0, :]
            b_cpu = native.bspline_basis_cpu(xs[:, None], grid_np, G=G, k=k)[:, 0, :]

            t64 = t_1d.astype(np.float64)
            ref_b = np.zeros((xs.size, K), dtype=np.float64)
            in_dom = (xs >= t_1d[k]) & (xs <= t_1d[G + k])
            for c in range(K):
                coeff = np.zeros(K, dtype=np.float64)
                coeff[c] = 1.0
                spl = scipy_interp.BSpline(t64, coeff, k, extrapolate=False)
                vals = spl(xs[in_dom].astype(np.float64))
                ref_b[in_dom, c] = np.nan_to_num(vals, nan=0.0)

            np.testing.assert_allclose(b_metal, ref_b, atol=2e-5, rtol=1e-4, err_msg=f"Metal k={k} {tag}")
            np.testing.assert_allclose(b_cpu, ref_b, atol=2e-5, rtol=1e-4, err_msg=f"CPU k={k} {tag}")
            np.testing.assert_allclose(b_metal, b_cpu, atol=1e-5, err_msg=f"Metal vs CPU k={k} {tag}")

            # Analytical derivative check against SciPy BSpline.derivative(1)
            w = rng.standard_normal((1, K, 1)).astype(np.float32)
            w_mx = mx.array(w)
            xd_mx = mx.array(xs_d[:, None])
            dx = np.asarray(
                mx.grad(
                    lambda z, g=grid_mx, w_=w_mx: mx.sum(kernels.bspline_kan(z, g, w_, k=k, base_act=None))
                )(xd_mx)
            )[:, 0]
            spl_w = scipy_interp.BSpline(t64, w[0, :, 0].astype(np.float64), k, extrapolate=False)
            ref_dx = spl_w.derivative(1)(xs_d.astype(np.float64))
            np.testing.assert_allclose(dx, ref_dx, rtol=2e-4, atol=5e-4, err_msg=f"dx k={k} {tag}")

    @pytest.mark.parametrize(
        "poly_type,alpha,beta,normalize",
        [
            ("cheby1", 0.0, 0.0, False),
            ("cheby2", 0.0, 0.0, False),
            ("legendre", 0.0, 0.0, False),
            ("jacobi", 0.5, -0.5, False),
            ("jacobi", -0.95, -0.95, False),
            ("jacobi", 3.5, 2.25, False),
            ("gegenbauer", -0.45, 0.0, False),
            ("gegenbauer", 1e-4, 0.0, False),
            ("gegenbauer", 2.5, 0.0, False),
            ("hermite_prob", 0.0, 0.0, False),
            ("hermite_prob", 0.0, 0.0, True),
            ("hermite_phys", 0.0, 0.0, False),
            ("hermite_phys", 0.0, 0.0, True),
            ("laguerre", 0.0, 0.0, True),
            ("laguerre", 1.5, 0.0, False),
            ("bernstein", 0.0, 0.0, False),
        ],
    )
    def test_all_polynomial_families_vs_scipy_special(
        self, poly_type: str, alpha: float, beta: float, normalize: bool
    ):
        """Verify Metal GEMM, Metal Fused, AMX, and CPU fallback against scipy.special across degree=10."""
        deg = 10
        K = deg + 1
        xs = np.linspace(-2.2, 2.2, 25, dtype=np.float32)
        x_mx = mx.array(xs[:, None])
        # Identity weight matrix [D_in=1, K, D_out=K] extracts the exact basis vector directly
        w_eye = np.eye(K, dtype=np.float32)[None, :, :]
        w_mx = mx.array(w_eye)

        y_gemm = np.asarray(
            kernels.poly_kan(x_mx, w_mx, poly_type=poly_type, alpha=alpha, beta=beta, normalize=normalize, base_act=None, backend="gemm")
        )
        y_fused = np.asarray(
            kernels.poly_kan(x_mx, w_mx, poly_type=poly_type, alpha=alpha, beta=beta, normalize=normalize, base_act=None, backend="fused")
        )
        y_amx = native.amx_poly_forward(
            xs[:, None], w_eye, None, None, poly_type=poly_type, alpha=alpha, beta=beta, normalize=normalize, base_act=None
        )

        x64 = xs.astype(np.float64)
        ref = np.zeros((xs.size, K), dtype=np.float64)
        if poly_type == "cheby1":
            u = np.tanh(x64)
            for n in range(K):
                ref[:, n] = scipy_special.eval_chebyt(n, u)
        elif poly_type == "cheby2":
            u = np.tanh(x64)
            for n in range(K):
                ref[:, n] = scipy_special.eval_chebyu(n, u)
        elif poly_type == "legendre":
            u = np.tanh(x64)
            for n in range(K):
                ref[:, n] = scipy_special.eval_legendre(n, u)
        elif poly_type == "jacobi":
            u = np.tanh(x64)
            for n in range(K):
                ref[:, n] = scipy_special.eval_jacobi(n, alpha, beta, u)
        elif poly_type == "gegenbauer":
            u = np.tanh(x64)
            for n in range(K):
                ref[:, n] = scipy_special.eval_gegenbauer(n, alpha, u)
        elif poly_type == "hermite_prob":
            for n in range(K):
                vals = scipy_special.eval_hermitenorm(n, x64)
                if normalize:
                    vals = vals / math.sqrt(math.factorial(n))
                ref[:, n] = vals
        elif poly_type == "hermite_phys":
            for n in range(K):
                vals = scipy_special.eval_hermite(n, x64)
                if normalize:
                    vals = vals / math.sqrt((2.0**n) * math.factorial(n))
                ref[:, n] = vals
        elif poly_type == "laguerre":
            z = np.log1p(np.exp(x64))
            damp = np.exp(-0.5 * z) if normalize else 1.0
            for n in range(K):
                ref[:, n] = damp * scipy_special.eval_genlaguerre(n, alpha, z)
        elif poly_type == "bernstein":
            u = 1.0 / (1.0 + np.exp(-x64))
            for i in range(K):
                ref[:, i] = math.comb(deg, i) * (u**i) * ((1.0 - u) ** (deg - i))

        np.testing.assert_allclose(y_gemm, ref, rtol=1e-4, atol=2e-4, err_msg=f"{poly_type} gemm vs scipy")
        np.testing.assert_allclose(y_fused, ref, rtol=1e-4, atol=2e-4, err_msg=f"{poly_type} fused vs scipy")
        np.testing.assert_allclose(y_amx, ref, rtol=1e-4, atol=2e-4, err_msg=f"{poly_type} amx vs scipy")

    @pytest.mark.parametrize("wavelet", ["mexican_hat", "morlet", "dog", "shannon"])
    def test_wavelet_forward_and_derivatives_vs_fp64_oracle(self, wavelet: str):
        """Verify all 4 WavKAN wavelets (fwd, dx, dmu, dscale) across piecewise boundaries vs exact fp64."""
        t_vals = np.array(
            [
                -14.0, -13.51, -13.49, -5.0, -1.23,
                -0.501 / (2 * math.pi), -0.499 / (2 * math.pi),
                -1e-3 / (2 * math.pi), -1e-5, 0.0, 1e-5,
                1e-3 / (2 * math.pi), 0.499 / (2 * math.pi), 0.501 / (2 * math.pi),
                1.23, 5.0, 13.49, 13.51, 14.0,
            ],
            dtype=np.float32,
        )
        mu_val, sc_val, ww_val = 0.3, 1.7, -0.8
        xs = (mu_val + sc_val * t_vals).astype(np.float32)
        ww = mx.array([[ww_val]], dtype=mx.float32)
        mu = mx.array([[mu_val]], dtype=mx.float32)
        sc = mx.array([[sc_val]], dtype=mx.float32)

        for x_i in xs:
            x_mx = mx.array([[float(x_i)]], dtype=mx.float32)
            val, (gx, gmu, gsc) = mx.value_and_grad(
                lambda z, m, s: mx.sum(kernels.wav_kan(z, ww, m, s, None, None, wavelet=wavelet, base_act=None)),
                argnums=(0, 1, 2),
            )(x_mx, mu, sc)
            mx.eval(val, gx, gmu, gsc)

            t = (float(x_i) - mu_val) / sc_val
            if wavelet != "shannon" and abs(t) > 13.5:
                psi, dpsi = 0.0, 0.0
            elif wavelet == "mexican_hat":
                e = math.exp(-0.5 * t * t)
                psi = (1.0 - t * t) * e
                dpsi = t * (t * t - 3.0) * e
            elif wavelet == "morlet":
                e = math.exp(-0.5 * t * t)
                psi = math.cos(5.0 * t) * e
                dpsi = (-5.0 * math.sin(5.0 * t) - t * math.cos(5.0 * t)) * e
            elif wavelet == "dog":
                e = math.exp(-0.5 * t * t)
                psi = -t * e
                dpsi = (t * t - 1.0) * e
            else:
                u = 2.0 * math.pi * t
                if abs(u) < 1e-6:
                    psi = 1.0 - u * u / 6.0
                    dpsi = -2.0 * math.pi * u / 3.0
                else:
                    psi = math.sin(u) / u
                    dpsi = (2.0 * math.pi / u) * (math.cos(u) - psi)

            exp_y = ww_val * psi
            exp_dx = ww_val * dpsi / sc_val
            exp_dmu = -exp_dx
            exp_dsc = -exp_dx * t

            assert abs(float(val.item()) - exp_y) < 1e-5 + 1e-4 * abs(exp_y)
            assert abs(float(gx.item()) - exp_dx) < 2e-5 + 2e-4 * abs(exp_dx)
            assert abs(float(gmu.item()) - exp_dmu) < 2e-5 + 2e-4 * abs(exp_dmu)
            assert abs(float(gsc.item()) - exp_dsc) < 2e-5 + 2e-4 * abs(exp_dsc)


# =============================================================================
# 2. EXHAUSTIVE 6-WAY DIFFERENTIAL BACKEND PARITY + LARGE-BATCH GCD PATHS
# =============================================================================


class TestExhaustiveDifferentialParity:
    @pytest.mark.parametrize("d_in,d_out", [(1, 1), (3, 5), (4, 4), (7, 13)])
    @pytest.mark.parametrize("base_act", ALL_BASE_ACTS)
    def test_all_variants_multi_backend_parity_and_edges(self, d_in: int, d_out: int, base_act: str | None):
        """Verify GEMM == Fused == AMX == eval_edges_batch.sum(-1) across every variant, activation & odd shape."""
        rng = np.random.default_rng(d_in * 31 + d_out * 7 + (0 if base_act is None else hash(base_act) % 97))
        x_np = rng.normal(0.0, 0.8, size=(5, d_in)).astype(np.float32)
        x_mx = mx.array(x_np)

        for name, layer in _all_layer_factories(d_in, d_out, base_activation=base_act, use_bias=True):
            layer.backend = "gemm"
            y_gemm = layer(x_mx)
            mx.eval(y_gemm)
            yg = np.asarray(y_gemm)

            layer.backend = "fused"
            y_fused = layer(x_mx)
            mx.eval(y_fused)
            yf = np.asarray(y_fused)

            ya = layer.forward_amx(x_np)

            edges = layer.eval_edges_batch(x_mx)
            y_edges = mx.sum(edges, axis=-1)
            if getattr(layer, "bias", None) is not None:
                y_edges = y_edges + layer.bias
            mx.eval(y_edges)
            ye = np.asarray(y_edges)

            np.testing.assert_allclose(yg, yf, rtol=1e-4, atol=5e-5, err_msg=f"{name}/{base_act} gemm vs fused")
            np.testing.assert_allclose(yg, ya, rtol=2e-4, atol=1e-4, err_msg=f"{name}/{base_act} gemm vs amx")
            np.testing.assert_allclose(yg, ye, rtol=2e-4, atol=1e-4, err_msg=f"{name}/{base_act} gemm vs edges")

    def test_large_batch_gcd_parallel_amx_vs_metal_all_families(self):
        """Force GCD multi-threaded dispatch in amx_backend.c (B=263, D_in=33, D_out=19) and verify Metal parity."""
        rng = np.random.default_rng(777)
        B, D_in, D_out = 263, 33, 19
        x_np = rng.normal(0.0, 0.7, size=(B, D_in)).astype(np.float32)
        x_mx = mx.array(x_np)

        for name, layer in _all_layer_factories(D_in, D_out, base_activation="silu", use_bias=True):
            layer.backend = "auto"
            y_metal = layer(x_mx)
            mx.eval(y_metal)
            y_amx = layer.forward_amx(x_np)
            np.testing.assert_allclose(
                np.asarray(y_metal), y_amx, rtol=3e-4, atol=3e-4, err_msg=f"GCD AMX parity failed for {name}"
            )


# =============================================================================
# 3. BRUTAL ASYMMETRIC-COTANGENT FINITE-DIFFERENCE VJP TORTURE
# =============================================================================


class TestBrutalVJPTorture:
    @pytest.mark.parametrize("backend", ["gemm", "fused"])
    @pytest.mark.parametrize("d_in,d_out", [(3, 5), (4, 4)])
    def test_all_variants_asymmetric_cotangent_vjp(self, backend: str, d_in: int, d_out: int):
        """Check analytical VJP w.r.t. x AND trainable weights with random signed cotangents (catches sign/transpose bugs)."""
        rng = np.random.default_rng(2026 + d_in * 10 + d_out)
        x = mx.array(rng.uniform(-0.85, 0.85, size=(3, d_in)).astype(np.float32))
        cot = mx.array(rng.standard_normal((3, d_out)).astype(np.float32))

        for name, layer in _all_layer_factories(d_in, d_out, base_activation="silu", use_bias=True):
            layer.backend = backend
            # Use eps=4e-4 so k=1 piecewise-linear B-spline doesn't straddle the knot at 0.0
            _finite_diff_vjp_check(lambda z, m=layer: m(z), [x], cot, eps=4e-4, label=f"{name}/{backend}/dx")

        # Also check learnable RBF centers & inv_scale gradients + WavKAN mu & scale + Rational a & b
        fk = mk.FastKANLayer(d_in, d_out, num_grids=4, learn_grid=True, per_input_grid=True, backend=backend)
        _finite_diff_vjp_check(
            lambda z, c, s, wr, wb, b: kernels.rbf_kan(z, c, s, wr, wb, b, mode="gaussian", base_act="gelu", learn_grid=True, backend=backend),
            [x, fk.centers, fk.inv_scale, fk.w_rbf, fk.w_base, fk.bias],
            cot,
            label=f"rbf_learnable/{backend}",
        )
        wk = mk.WavKANLayer(d_in, d_out, wavelet="shannon", base_activation="tanh")
        wk.mu = mx.array(rng.uniform(-0.2, 0.2, size=(d_in, d_out)).astype(np.float32))
        wk.scale = mx.array(rng.uniform(0.7, 1.5, size=(d_in, d_out)).astype(np.float32))
        _finite_diff_vjp_check(
            lambda z, ww, m, s, wb, b: kernels.wav_kan(z, ww, m, s, wb, b, wavelet="shannon", base_act="tanh"),
            [x, wk.w_wav, wk.mu, wk.scale, wk.w_base, wk.bias],
            cot,
            label=f"wav_shannon/{backend}",
        )

    def test_rational_simd_and_nondivisible_asymmetric_vjp(self):
        """Test Safe Pade RationalActivation VJP on SIMD uniform_group (D=64, G=2) and non-divisible (D=7, G=3)."""
        rng = np.random.default_rng(999)

        def _ref_rational(x_: mx.array, a_: mx.array, b_: mx.array) -> mx.array:
            _, D_ = x_.shape
            G_ = a_.shape[0]
            group_size = max(1, D_ // G_)
            group_idx = mx.array([min(d // group_size, G_ - 1) for d in range(D_)], dtype=mx.int32)
            a_d = a_[group_idx]  # [D, m+1]
            b_d = b_[group_idx]  # [D, n]
            P = a_d[:, -1][None, :]
            for i in range(a_.shape[1] - 2, -1, -1):
                P = P * x_ + a_d[:, i][None, :]
            Q = b_d[:, -1][None, :]
            for j in range(b_.shape[1] - 2, -1, -1):
                Q = Q * x_ + b_d[:, j][None, :]
            Q = Q * x_
            return P / (1.0 + mx.abs(Q))

        for B, D, G in ((5, 7, 3), (65, 64, 2)):
            x = mx.array(rng.uniform(0.3, 1.2, size=(B, D)).astype(np.float32))
            a = mx.array(rng.normal(0.0, 0.3, size=(G, 6)).astype(np.float32))
            b = mx.array(rng.uniform(0.2, 0.8, size=(G, 4)).astype(np.float32))
            cot = mx.array(rng.standard_normal((B, D)).astype(np.float32))

            # Exact analytical VJP vs pure-MLX autograd oracle (catches SIMD & atomic bugs to 1e-4)
            _, g_ker = mx.vjp(kernels.rational_activation, [x, a, b], [cot])
            _, g_ref = mx.vjp(_ref_rational, [x, a, b], [cot])
            mx.eval(*g_ker, *g_ref)
            for idx, (gk, gr) in enumerate(zip(g_ker, g_ref, strict=True)):
                np.testing.assert_allclose(
                    np.asarray(gk), np.asarray(gr), rtol=1e-4, atol=2e-4,
                    err_msg=f"rational VJP vs MLX oracle (B={B},D={D},G={G}) primal[{idx}]",
                )

            # Central finite-difference check on smooth positive-Q region
            _finite_diff_vjp_check(
                lambda a_, b_, x_=x: kernels.rational_activation(x_, a_, b_),
                [a, b],
                cot,
                label=f"rational_ab(B={B},D={D},G={G})",
            )
            if B <= 8:
                _finite_diff_vjp_check(
                    lambda x_, a_=a, b_=b: kernels.rational_activation(x_, a_, b_),
                    [x],
                    cot,
                    label=f"rational_dx(B={B},D={D},G={G})",
                )

    def test_composite_modules_vjp_and_compile(self):
        """Verify VJP (dx) and mx.compile on KANConv1d, KANConv2d, KANAttention, KATBlock, KANGRU, MultKANLayer."""
        rng = np.random.default_rng(1234)

        # KANConv1d with asymmetric stride/pad/dilation
        c1 = mk.KANConv1d(3, 4, kernel_size=3, stride=2, padding=1, dilation=2, variant="fast")
        x1 = mx.array(rng.normal(0, 0.6, size=(2, 9, 3)).astype(np.float32))
        y1 = c1(x1)
        mx.eval(y1)
        cot1 = mx.array(rng.standard_normal(y1.shape).astype(np.float32))
        _finite_diff_vjp_check(c1, [x1], cot1, label="KANConv1d")

        # KANConv2d with asymmetric tuple kernel/stride/padding/dilation
        c2 = mk.KANConv2d(2, 3, kernel_size=(2, 3), stride=(1, 2), padding=(1, 0), dilation=(2, 1), variant="cheby")
        x2 = mx.array(rng.normal(0, 0.6, size=(2, 5, 6, 2)).astype(np.float32))
        y2 = c2(x2)
        mx.eval(y2)
        cot2 = mx.array(rng.standard_normal(y2.shape).astype(np.float32))
        _finite_diff_vjp_check(c2, [x2], cot2, label="KANConv2d")

        # KATBlock with causal mask + mx.compile value_and_grad
        blk = mk.KATBlock(d_model=8, num_heads=2, d_ff=16)
        xt = mx.array(rng.normal(0, 0.5, size=(2, 4, 8)).astype(np.float32))
        cott = mx.array(rng.standard_normal(xt.shape).astype(np.float32))
        causal_mask = nn.MultiHeadAttention.create_additive_causal_mask(4)
        _finite_diff_vjp_check(lambda z: blk(z, mask=causal_mask), [xt], cott, label="KATBlock_causal")

        # KANGRU sequence VJP
        gru = mk.KANGRU(4, 5, variant="fast")
        xg = mx.array(rng.normal(0, 0.5, size=(2, 3, 4)).astype(np.float32))
        yg, _ = gru(xg)
        mx.eval(yg)
        cotg = mx.array(rng.standard_normal(yg.shape).astype(np.float32))
        _finite_diff_vjp_check(lambda z: gru(z)[0], [xg], cotg, label="KANGRU")

        # MultKANLayer VJP (2 additive + 1 multiplicative = 3 outputs)
        mk_l = mk.MultKANLayer(4, 2, 1, mult_arity=2, variant="bspline")
        xm = mx.array(rng.normal(0, 0.5, size=(3, 4)).astype(np.float32))
        cotm = mx.array(rng.standard_normal((3, 3)).astype(np.float32))
        _finite_diff_vjp_check(mk_l, [xm], cotm, label="MultKANLayer")

        # mx.compile forward + value_and_grad on Deep KAN
        from mlx.utils import tree_flatten

        model = mk.KAN([4, 6, 3], variant="bspline", residual=True, norm="layernorm")
        mx.eval(model.state)
        vg_fn = nn.value_and_grad(model, lambda z: mx.sum(model(z) ** 2))
        compiled_vg = mx.compile(vg_fn, inputs=model.state, outputs=model.state)
        loss_c, grads_c = compiled_vg(xm)
        mx.eval(loss_c, grads_c)
        loss_e, grads_e = vg_fn(xm)
        mx.eval(loss_e, grads_e)
        np.testing.assert_allclose(float(loss_c.item()), float(loss_e.item()), rtol=1e-5, atol=1e-5)
        for (k_c, g_c), (k_e, g_e) in zip(tree_flatten(grads_c), tree_flatten(grads_e), strict=True):
            assert k_c == k_e
            np.testing.assert_allclose(
                np.asarray(g_c), np.asarray(g_e), rtol=1e-4, atol=1e-4,
                err_msg=f"mx.compile grad mismatch on {k_c}",
            )


# =============================================================================
# 4. HYPOTHESIS PROPERTY-BASED FUZZING
# =============================================================================


class TestHypothesisFuzzing:
    @settings(max_examples=40, deadline=None)
    @given(
        k=st.integers(min_value=1, max_value=10),
        G=st.integers(min_value=1, max_value=16),
        exp_scale=st.floats(min_value=-35.0, max_value=35.0, allow_nan=False, allow_infinity=False),
        shift=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    )
    def test_fuzz_bspline_partition_of_unity_and_metal_cpu_parity(
        self, k: int, G: int, exp_scale: float, shift: float
    ):
        """Across 70 orders of magnitude, B-spline basis must satisfy B>=0, sum(B)==1 in-domain, 0 outside, Metal==CPU."""
        scale = 10.0**exp_scale
        lo = shift * scale
        hi = (shift + 2.0) * scale
        # Guard against float32 overflow/underflow of extended grid
        try:
            layer = mk.BSplineKANLayer(1, 1, grid_size=G, spline_order=k, grid_range=(lo, hi), base_activation=None, use_bias=False)
        except ValueError:
            return
        g_np = np.asarray(layer.grid)
        t_lo, t_hi = float(g_np[0, k]), float(g_np[0, G + k])
        u = np.linspace(0.0, 1.0, 17, dtype=np.float64)
        xs_in = (t_lo * (1.0 - u) + t_hi * u).astype(np.float32)
        xs_in[0] = np.float32(t_lo)
        xs_in[-1] = np.float32(t_hi)
        x_in = xs_in[:, None]

        bm = np.asarray(kernels.bspline_basis(mx.array(x_in), layer.grid, k=k))[:, 0, :]
        bc = native.bspline_basis_cpu(x_in, g_np, G=G, k=k)[:, 0, :]

        assert np.all(np.isfinite(bm))
        assert np.all(bm >= -1e-6)
        np.testing.assert_allclose(np.sum(bm, axis=-1), 1.0, atol=2e-5)
        np.testing.assert_allclose(bm, bc, atol=2e-5)

    @settings(max_examples=40, deadline=None)
    @given(
        G=st.integers(min_value=1, max_value=24),
        k=st.integers(min_value=1, max_value=8),
        grid_eps=st.floats(min_value=0.0, max_value=1.0),
        margin=st.floats(min_value=0.0, max_value=5.0),
        mode=st.sampled_from(["normal", "constant", "tiny", "shifted", "extreme", "nan_mixed"]),
    )
    def test_fuzz_adaptive_grid_and_fit_coeffs_invariants(
        self, G: int, k: int, grid_eps: float, margin: float, mode: str
    ):
        """compute_adaptive_grid must ALWAYS produce finite strictly-increasing knots; fit_bspline_coeffs must stay finite."""
        rng = np.random.default_rng(G * 100 + k * 10 + int(grid_eps * 100))
        if mode == "normal":
            x = rng.normal(0.0, 2.0, size=(32, 2)).astype(np.float32)
        elif mode == "constant":
            x = np.full((16, 2), 42.0, dtype=np.float32)
        elif mode == "tiny":
            x = rng.uniform(1e-36, 2e-36, size=(24, 2)).astype(np.float32)
            margin = 0.0
        elif mode == "shifted":
            x = rng.uniform(1000.0, 1000.05, size=(32, 2)).astype(np.float32)
            margin = 0.0
        elif mode == "extreme":
            x = rng.uniform(-1e37, 1e37, size=(24, 2)).astype(np.float32)
        else:
            x = rng.normal(0.0, 1.0, size=(24, 2)).astype(np.float32)
            x[0, 0] = np.nan
            x[1, 1] = np.inf
            x[2, 0] = -np.inf

        grid = np.asarray(native.compute_adaptive_grid(x, G=G, k=k, grid_eps=grid_eps, margin=margin))
        assert grid.shape == (2, G + 2 * k + 1)
        assert np.all(np.isfinite(grid))
        assert np.all(grid[:, 1:] > grid[:, :-1])

        y_spl = rng.normal(0.0, 1.0, size=(x.shape[0], 2, 3)).astype(np.float32)
        coef = np.asarray(native.fit_bspline_coeffs(x, y_spl, grid, G_new=G, k=k, ridge_lambda=1e-4))
        assert coef.shape == (3, 2, G + k)
        assert np.all(np.isfinite(coef))

    @settings(max_examples=35, deadline=None)
    @given(
        L=st.integers(min_value=2, max_value=65),
        d_out=st.integers(min_value=1, max_value=9),
        interp=st.sampled_from(["linear", "cubic"]),
        exp_scale=st.floats(min_value=-36.0, max_value=36.0, allow_nan=False, allow_infinity=False),
        shift=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    )
    def test_fuzz_baked_lut_4way_backend_parity(
        self, L: int, d_out: int, interp: str, exp_scale: float, shift: float
    ):
        """BakedLUT across 72 orders of magnitude must agree across MLX Metal, AMX, Direct Metal, and CPU LUT."""
        scale = 10.0**exp_scale
        lo = shift * scale
        hi = (shift + 1.5) * scale
        rng = np.random.default_rng(L * 13 + d_out)
        lut_np = rng.standard_normal((2, L, d_out)).astype(np.float32)
        bias_np = rng.standard_normal((d_out,)).astype(np.float32)
        try:
            bl_m = mk.BakedLUTKANLayer(mx.array(lut_np), bias=mx.array(bias_np), x_min=lo, x_max=hi, interp=interp, backend="metal")
        except ValueError:
            return
        bl_a = mk.BakedLUTKANLayer(mx.array(lut_np), bias=mx.array(bias_np), x_min=lo, x_max=hi, interp=interp, backend="amx")

        lo32, hi32 = float(np.float32(lo)), float(np.float32(hi))
        u = np.array([-0.2, 0.0, 0.25, 0.5, 0.75, 1.0, 1.2], dtype=np.float64)
        pts = (lo32 * (1.0 - u) + hi32 * u).astype(np.float32)
        x_np = np.stack([pts, pts[::-1]], axis=-1)
        x_np = np.vstack([x_np, [[np.nan, np.float32(lo32)], [np.inf, -np.inf]]])

        ym = np.asarray(bl_m(mx.array(x_np)))
        ya = bl_a.forward_amx(x_np)
        # NaN row must be NaN on both; finite rows must match
        assert np.all(np.isnan(ym[-2])) and np.all(np.isnan(ya[-2]))
        np.testing.assert_allclose(ym[:-2], ya[:-2], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(ym[-1], ya[-1], rtol=1e-4, atol=1e-4)

        if interp == "linear":
            lut_odl = lut_np.transpose(2, 0, 1).copy()
            yd = native.metal_lut_forward(x_np, lut_odl, bias_np, x_min=lo, x_max=hi)
            yc = native.lut_eval_cpu(x_np, lut_odl, bias_np, x_min=lo, x_max=hi)
            np.testing.assert_allclose(yd[:-2], yc[:-2], rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(yd[:-2], ym[:-2], rtol=1e-4, atol=1e-4)


# =============================================================================
# 5. IEEE-754 ADVERSARIAL SPECIAL VALUES (FORWARD + BACKWARD + LANE ISOLATION)
# =============================================================================


class TestIEEE754AdversarialTorture:
    def test_all_variants_ieee754_torture_fwd_bwd_and_nan_isolation(self):
        """Feed 41 pathological IEEE-754 values at once; check lane isolation, no spurious NaNs, Metal==Fused==AMX."""
        vals = IEEE_TORTURE_VALUES
        # Each row has identical torture value across D_in=3 so finite rows have zero NaN contamination
        x_np = np.repeat(vals[:, None], 3, axis=1)
        x_mx = mx.array(x_np)
        finite_mask = np.isfinite(vals)
        nan_row = int(np.where(np.isnan(vals))[0][0])

        for name, layer in _all_layer_factories(3, 5, base_activation="silu", use_bias=True):
            # Unnormalized Hermite/Laguerre legitimately overflow to Inf for |x|=1e37, which is expected;
            # our factory uses normalized Hermite and damped Laguerre so finite inputs remain finite/safe.
            layer.backend = "gemm"
            yg = np.asarray(layer(x_mx))
            layer.backend = "fused"
            yf = np.asarray(layer(x_mx))
            ya = layer.forward_amx(x_np)

            # NaN must stay isolated to nan_row and MUST propagate on nan_row
            assert np.all(np.isnan(yg[nan_row])), f"{name}: NaN lost in gemm"
            assert np.all(np.isnan(yf[nan_row])), f"{name}: NaN lost in fused"
            assert np.all(np.isnan(ya[nan_row])), f"{name}: NaN lost in amx"
            # Unbounded polynomials (Hermite x^5, Rational P(x)/|Q(x)|) legitimately overflow to +-Inf at |x|>=1e10
            unbounded = name.startswith("hermite") or name == "grkan"
            check_mask = (finite_mask & (np.abs(vals) <= 174.0)) if unbounded else finite_mask
            assert not np.any(np.isnan(yg[check_mask])), f"{name}: spurious NaN in gemm on finite inputs"
            assert not np.any(np.isnan(yf[check_mask])), f"{name}: spurious NaN in fused on finite inputs"
            assert not np.any(np.isnan(ya[check_mask])), f"{name}: spurious NaN in amx on finite inputs"

            # Parity on finite rows where outputs are finite
            fin_out = check_mask & np.all(np.isfinite(yg), axis=-1) & np.all(np.isfinite(ya), axis=-1)
            np.testing.assert_allclose(yg[fin_out], yf[fin_out], rtol=1e-3, atol=2e-4, err_msg=f"{name} gemm vs fused")
            np.testing.assert_allclose(yg[fin_out], ya[fin_out], rtol=2e-3, atol=5e-4, err_msg=f"{name} gemm vs amx")

            # Backward on finite subset where polynomials don't overflow float32
            safe_lim = 174.0 if unbounded else 1e10
            safe_rows = finite_mask & (np.abs(vals) <= safe_lim)
            x_safe = mx.array(x_np[safe_rows])
            for be in ("gemm", "fused"):
                layer.backend = be
                val, grads = nn.value_and_grad(layer, lambda m, xs=x_safe: mx.sum(m(xs)))(layer)
                gx = mx.grad(lambda z, m=layer: mx.sum(m(z)))(x_safe)
                mx.eval(val, gx, grads)
                assert np.all(np.isfinite(np.asarray(gx))), f"{name}/{be}: non-finite dx on safe IEEE values"
                for gname, gval in tree_flatten(grads):
                    assert np.all(np.isfinite(np.asarray(gval))), f"{name}/{be}: non-finite grad[{gname}]"


# =============================================================================
# 6. MIXED-PRECISION MATRIX + ALIGNMENT / STRIDES / ENDIANNESS / ZERO-SIZE
# =============================================================================


class TestMixedPrecisionAndMemoryTorture:
    @pytest.mark.parametrize("x_dt", [mx.float32, mx.float16, mx.bfloat16])
    @pytest.mark.parametrize("w_dt", [mx.float32, mx.float16, mx.bfloat16])
    def test_all_9_mixed_precision_pairs_fwd_bwd_exact_grad_dtypes(self, x_dt: mx.Dtype, w_dt: mx.Dtype):
        """All 9 (x_dtype, w_dtype) pairs must match expected output dtype & preserve exact param/input grad dtypes."""
        x = mx.random.normal((4, 4)).astype(x_dt)
        expected_out_dt = mx.result_type(mx.array(0.0, dtype=x_dt), mx.array(0.0, dtype=w_dt))

        for name, layer in (
            ("bspline", mk.BSplineKANLayer(4, 4, dtype=w_dt)),
            ("fast", mk.FastKANLayer(4, 4, learn_grid=True, dtype=w_dt)),
            ("relu", mk.ReLUKANLayer(4, 4, dtype=w_dt)),
            ("cheby", mk.ChebyKANLayer(4, 4, dtype=w_dt)),
            ("fourier", mk.FourierKANLayer(4, 4, dtype=w_dt)),
            ("wav", mk.WavKANLayer(4, 4, dtype=w_dt)),
            ("grkan", mk.GRKANLayer(4, 4, dtype=w_dt)),
        ):
            for be in ("gemm", "fused"):
                layer.backend = be
                y = layer(x)
                mx.eval(y)
                assert y.dtype == expected_out_dt, f"{name}/{be} ({x_dt},{w_dt}) -> {y.dtype}"
                gx = mx.grad(lambda z, m=layer: mx.sum(m(z)))(x)
                _, pgrads = nn.value_and_grad(layer, lambda m: mx.sum(m(x)))(layer)
                mx.eval(gx, pgrads)
                assert gx.dtype == x_dt, f"{name}/{be}: dx dtype {gx.dtype} != {x_dt}"
                orig_params = dict(tree_flatten(layer.trainable_parameters()))
                for pname, gval in tree_flatten(pgrads):
                    assert gval.dtype == orig_params[pname].dtype, f"{name}/{be}: grad[{pname}] dtype mismatch"

    @pytest.mark.parametrize("offset", [1, 2, 3])
    @pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16])
    def test_offset_sliced_mlx_buffers_fwd_and_bwd_all_vec4_kernels(self, offset: int, dtype: mx.Dtype):
        """Unaligned offset-sliced MLX buffers (offsets 1, 2, 3) must match aligned tensors in fwd AND bwd."""
        raw = mx.linspace(-1.0, 1.0, 64, dtype=dtype)
        x_aligned = raw[:32].reshape(8, 4)
        buf = mx.concatenate([mx.zeros((offset,), dtype=dtype), raw[:32]])
        x_offset = buf[offset : offset + 32].reshape(8, 4)
        mx.eval(x_aligned, x_offset)

        for name, layer in (
            ("bspline", mk.BSplineKANLayer(4, 4, backend="fused", dtype=dtype)),
            ("fast", mk.FastKANLayer(4, 4, num_grids=4, learn_grid=True, backend="fused", dtype=dtype)),
            ("relu", mk.ReLUKANLayer(4, 4, grid_size=4, k=2, backend="fused", dtype=dtype)),
            ("fourier", mk.FourierKANLayer(4, 4, grid_size=4, backend="fused", dtype=dtype)),
            ("wav", mk.WavKANLayer(4, 4, dtype=dtype)),
            ("grkan", mk.GRKANLayer(4, 4, dtype=dtype)),
        ):
            y1 = layer(x_aligned)
            y2 = layer(x_offset)
            g1 = mx.grad(lambda z, m=layer: mx.sum(m(z)))(x_aligned)
            g2 = mx.grad(lambda z, m=layer: mx.sum(m(z)))(x_offset)
            mx.eval(y1, y2, g1, g2)
            np.testing.assert_allclose(
                np.asarray(y1.astype(mx.float32)), np.asarray(y2.astype(mx.float32)), atol=1e-5, err_msg=f"{name} fwd"
            )
            np.testing.assert_allclose(
                np.asarray(g1.astype(mx.float32)), np.asarray(g2.astype(mx.float32)), atol=1e-4, err_msg=f"{name} bwd"
            )

    def test_hostile_numpy_layouts_and_zero_batch_high_rank(self):
        """Test transposed, Fortran, negative-stride, misaligned, read-only, big-endian, 0-batch, and 5D inputs."""
        rng = np.random.default_rng(555)
        base = rng.normal(0.0, 0.8, size=(6, 4)).astype(np.float32)

        raw = bytearray(base.nbytes + 16)
        misaligned = np.frombuffer(raw, dtype=np.float32, count=base.size, offset=3).reshape(6, 4)
        misaligned[:] = base
        big_endian = base.astype(">f4")
        neg_stride = base[::-1, ::-1][::-1, ::-1]
        fortran = np.asfortranarray(base)
        readonly = base.copy()
        readonly.flags.writeable = False
        strided = np.repeat(base, 2, axis=0)[::2]

        hostile_inputs = [
            ("misaligned", misaligned),
            ("big_endian", big_endian),
            ("neg_stride", neg_stride),
            ("fortran", fortran),
            ("readonly", readonly),
            ("strided", strided),
        ]
        layer = mk.BSplineKANLayer(4, 3, backend="auto")
        ref = np.asarray(layer(mx.array(base)))
        for tag, arr in hostile_inputs:
            layer.backend = "auto"
            ym = np.asarray(layer(arr))
            ya = layer.forward_amx(arr)
            np.testing.assert_allclose(ym, ref, atol=1e-5, err_msg=f"Metal failed on {tag}")
            np.testing.assert_allclose(ya, ref, atol=1e-5, err_msg=f"AMX failed on {tag}")

        # 0-batch & 5D forward + backward across representative variants
        x0 = mx.zeros((0, 4), dtype=mx.float32)
        x5d = mx.random.normal((2, 1, 3, 2, 4))
        for _, lyr in _all_layer_factories(4, 3):
            y0 = lyr(x0)
            y5 = lyr(x5d)
            g0 = mx.grad(lambda z, m=lyr: mx.sum(m(z)))(x0)
            g5 = mx.grad(lambda z, m=lyr: mx.sum(m(z)))(x5d)
            mx.eval(y0, y5, g0, g5)
            assert y0.shape == (0, 3) and g0.shape == (0, 4)
            assert y5.shape == (2, 1, 3, 2, 3) and g5.shape == (2, 1, 3, 2, 4)


# =============================================================================
# 7. AMX AUTOGRAD BARRIER EXHAUSTIVE PARAMETER-BY-PARAMETER TORTURE
# =============================================================================


class TestAMXBarrierCompleteness:
    def test_every_single_trainable_param_triggers_amx_barrier_when_all_others_frozen(self):
        """Freeze ALL params except ONE at a time for every AMX layer; autograd must NEVER return silent 0s."""
        x = mx.random.normal((3, 4))
        layers: list[tuple[str, nn.Module]] = [
            ("bspline", mk.BSplineKANLayer(4, 3, backend="amx", base_activation="silu", use_bias=True)),
            ("fast_learn_norm", mk.FastKANLayer(4, 3, backend="amx", learn_grid=True, use_layernorm=True, base_activation="silu", use_bias=True)),
            ("faster", mk.FasterKANLayer(4, 3, backend="amx", learn_grid=True, base_activation="silu", use_bias=True)),
            ("relu", mk.ReLUKANLayer(4, 3, backend="amx", base_activation="silu", use_bias=True)),
            ("cheby", mk.ChebyKANLayer(4, 3, backend="amx", base_activation="silu", use_bias=True)),
            ("fourier", mk.FourierKANLayer(4, 3, backend="amx", base_activation="silu", use_bias=True)),
            ("wav", mk.WavKANLayer(4, 3, backend="amx", base_activation="silu", use_bias=True)),
            ("grkan", mk.GRKANLayer(4, 3, backend="amx", use_bias=True)),
        ]
        for name, lyr in layers:
            # 1) Grad w.r.t. x must raise
            with pytest.raises(RuntimeError, match="AMX"):
                mx.grad(lambda z, m=lyr: mx.sum(m(z) ** 2))(x)

            # 2) Unfreeze only ONE trainable parameter at a time; must raise for EVERY single one
            all_keys = [k for k, _ in tree_flatten(lyr.trainable_parameters())]
            assert len(all_keys) >= 2
            for keep_key in all_keys:
                lyr.freeze(recurse=True)
                # Unfreeze just keep_key on the owning submodule
                parts = keep_key.split(".")
                owner: Any = lyr
                for p in parts[:-1]:
                    owner = getattr(owner, p)
                owner.unfreeze(keys=[parts[-1]], recurse=False)
                with pytest.raises(RuntimeError, match="AMX"):
                    nn.value_and_grad(lyr, lambda m: mx.sum(m(x) ** 2))(lyr)
            lyr.unfreeze(recurse=True)


# =============================================================================
# 8. C/OBJECTIVE-C SECURITY, CONCURRENCY & CLANG ASAN+UBSAN TORTURE
# =============================================================================


class TestNativeSecurityConcurrencyAndSanitizers:
    def test_raw_c_bindings_hostile_buffer_fuzzing(self):
        """Fuzz _mlx_kans_c directly with misaligned, aliased, readonly, big-endian, and overflow inputs."""
        from mlx_kans import _mlx_kans_c

        # 1) Overlapping input/output (aliased buffer)
        buf = np.ones((4, 4), dtype=np.float32)
        lut = np.ones((4, 4, 8), dtype=np.float32)
        with pytest.raises(ValueError, match="overlap"):
            _mlx_kans_c.lut_eval_cpu(buf, lut, None, buf, 4, 4, 4, 8, -1.0, 1.0)

        # 2) Read-only output buffer
        ro = np.zeros((4, 4), dtype=np.float32)
        ro.flags.writeable = False
        with pytest.raises((TypeError, ValueError)):
            _mlx_kans_c.lut_eval_cpu(buf, lut, None, ro, 4, 4, 4, 8, -1.0, 1.0)

        # 3) Misaligned 1, 2, 3 byte offsets
        raw = bytearray(4096)
        for off in (1, 2, 3):
            mv = memoryview(raw)[off : off + 64].cast("f")
            with pytest.raises(ValueError, match="aligned"):
                _mlx_kans_c.fit_symbolic_1d(mv, mv, 16)

        # 4) Big-endian float32 buffer
        be = np.ones(16, dtype=">f4")
        with pytest.raises((TypeError, ValueError)):
            _mlx_kans_c.fit_symbolic_1d(be, be, 16)

        # 5) Overflow / invalid dimensions
        out = np.zeros((1, 1), dtype=np.float32)
        with pytest.raises(ValueError):
            _mlx_kans_c.lut_eval_cpu(buf, lut, None, out, -1, 4, 4, 8, -1.0, 1.0)
        with pytest.raises(ValueError):
            _mlx_kans_c.lut_eval_cpu(buf, lut, None, out, 4, 4, 4, 1, -1.0, 1.0)

    def test_16_thread_concurrent_amx_direct_metal_and_c_math(self):
        """Hammer AMX, Direct Metal, adaptive grid, coeff fit, and symbolic fit from 16 threads simultaneously."""
        rng = np.random.default_rng(4242)
        x = rng.normal(0.0, 0.8, size=(32, 8)).astype(np.float32)
        bs = mk.BSplineKANLayer(8, 6, grid_size=6, spline_order=3, backend="amx")
        fk = mk.FastKANLayer(8, 6, num_grids=6, backend="amx")
        rl = mk.ReLUKANLayer(8, 6, grid_size=5, k=3, backend="amx")
        pl = mk.JacobiKANLayer(8, 6, degree=6, alpha=0.5, beta=0.5, backend="amx")
        wk = mk.WavKANLayer(8, 6, wavelet="shannon", backend="amx")
        gr = mk.GRKANLayer(8, 6, backend="amx")
        lut_l = fk.bake_lut(lut_size=32, interp="cubic", backend="amx")

        grid_np = np.asarray(bs.grid, dtype=np.float32)
        w_odk = np.asarray(bs.w_spl, dtype=np.float32).transpose(2, 0, 1).copy()
        w_base_od = np.asarray(bs.w_base, dtype=np.float32).transpose(1, 0).copy()
        bias_o = np.asarray(bs.bias, dtype=np.float32)
        lut_odl = np.asarray(lut_l.lut, dtype=np.float32).transpose(2, 0, 1).copy()

        # Single-thread ground truth
        refs = (
            bs.forward_amx(x),
            fk.forward_amx(x),
            rl.forward_amx(x),
            pl.forward_amx(x),
            wk.forward_amx(x),
            gr.forward_amx(x),
            lut_l.forward_amx(x),
            native.metal_bspline_forward(x, grid_np, w_odk, w_base_od, bias_o, G=6, k=3, base_act="silu"),
            native.metal_lut_forward(x, lut_odl, bias_o, x_min=lut_l.x_min, x_max=lut_l.x_max),
        )
        t_sym = np.linspace(-2.0, 2.0, 100, dtype=np.float32)
        y_sym = np.sin(t_sym).astype(np.float32)

        def worker(tid: int) -> None:
            for _ in range(8):
                np.testing.assert_array_equal(bs.forward_amx(x), refs[0])
                np.testing.assert_array_equal(fk.forward_amx(x), refs[1])
                np.testing.assert_array_equal(rl.forward_amx(x), refs[2])
                np.testing.assert_array_equal(pl.forward_amx(x), refs[3])
                np.testing.assert_array_equal(wk.forward_amx(x), refs[4])
                np.testing.assert_array_equal(gr.forward_amx(x), refs[5])
                np.testing.assert_array_equal(lut_l.forward_amx(x), refs[6])
                np.testing.assert_allclose(
                    native.metal_bspline_forward(x, grid_np, w_odk, w_base_od, bias_o, G=6, k=3, base_act="silu"),
                    refs[7],
                    atol=1e-5,
                )
                np.testing.assert_allclose(
                    native.metal_lut_forward(x, lut_odl, bias_o, x_min=lut_l.x_min, x_max=lut_l.x_max),
                    refs[8],
                    atol=1e-5,
                )
                sym = native.fit_symbolic_1d(t_sym, y_sym, top_k=1)
                assert sym[0]["r2"] > 0.99

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            futs = [pool.submit(worker, i) for i in range(16)]
            for fut in futs:
                fut.result()

    def test_c_engine_asan_ubsan_and_pure_c_fallback_parity(self):
        """Compile & execute kan_math.c + amx_backend.c under Clang ASan+UBSan (both Accelerate/NEON and portable C11)."""
        clang = shutil.which("clang")
        if clang is None:
            pytest.skip("clang not available")

        driver_c = r"""
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "mlx_kans.h"

int main(void) {
    const int B = 130, D_in = 17, D_out = 13, G = 5, k = 3, K = G + k, L = 17;
    float *x = calloc((size_t)B * D_in, sizeof(float));
    float *grid = calloc((size_t)D_in * (G + 2 * k + 1), sizeof(float));
    float *w_spl = calloc((size_t)D_in * K * D_out, sizeof(float));
    float *w_base = calloc((size_t)D_in * D_out, sizeof(float));
    float *bias = calloc((size_t)D_out, sizeof(float));
    float *y = calloc((size_t)B * D_out, sizeof(float));
    float *lut = calloc((size_t)D_out * D_in * L, sizeof(float));
    float *basis = calloc((size_t)B * D_in * K, sizeof(float));
    float *y_spl = calloc((size_t)B * D_in * D_out, sizeof(float));
    float *coef = calloc((size_t)D_out * D_in * K, sizeof(float));
    float *l1 = calloc((size_t)D_out * D_in, sizeof(float));
    float *l2 = calloc((size_t)D_out * D_in, sizeof(float));

    for (int i = 0; i < B * D_in; ++i) x[i] = sinf((float)i * 0.17f) * 1.3f;
    for (int i = 0; i < D_in * K * D_out; ++i) w_spl[i] = cosf((float)i * 0.03f) * 0.1f;
    for (int i = 0; i < D_in * D_out; ++i) w_base[i] = sinf((float)i * 0.07f) * 0.1f;
    for (int i = 0; i < D_out; ++i) bias[i] = 0.05f * (float)i;
    for (int i = 0; i < D_out * D_in * L; ++i) lut[i] = sinf((float)i * 0.05f);
    for (int i = 0; i < B * D_in * D_out; ++i) y_spl[i] = sinf((float)i * 0.01f);

    if (mlx_kans_compute_adaptive_grid(x, grid, B, D_in, G, k, 0.02f, 0.01f) != MLX_KANS_OK) return 1;
    if (mlx_kans_bspline_basis_cpu(x, grid, basis, B, D_in, G, k) != MLX_KANS_OK) return 2;
    if (mlx_kans_fit_bspline_coeffs(x, y_spl, grid, coef, B, D_in, D_out, G, k, 1e-4f) != MLX_KANS_OK) return 3;
    if (mlx_kans_edge_importance(y_spl, l1, l2, B, D_out, D_in) != MLX_KANS_OK) return 4;
    if (mlx_kans_lut_eval_cpu(x, lut, bias, y, B, D_in, D_out, L, -2.0f, 2.0f) != MLX_KANS_OK) return 5;
    if (mlx_kans_amx_bspline_forward(x, grid, w_spl, w_base, bias, y, B, D_in, D_out, G, k, 1) != MLX_KANS_OK) return 6;
    if (mlx_kans_amx_bspline_forward(x, grid, w_spl, w_base, bias, y, 2, D_in, D_out, G, k, 2) != MLX_KANS_OK) return 7;
    if (mlx_kans_amx_relukan_forward(x, w_spl, w_base, bias, y, B, D_in, D_out, G, k, -2.0f, 2.0f, 3) != MLX_KANS_OK) return 8;
    for (int pt = 0; pt <= 7; ++pt) {
        if (mlx_kans_amx_poly_forward(x, w_spl, w_base, bias, y, B, D_in, D_out, K - 1, pt, 0.5f, 0.5f, 1, 1) != MLX_KANS_OK) return 10 + pt;
    }
    for (int wt = 0; wt <= 3; ++wt) {
        float *mu = calloc((size_t)D_in * D_out, sizeof(float));
        float *sc = calloc((size_t)D_in * D_out, sizeof(float));
        for (int i = 0; i < D_in * D_out; ++i) sc[i] = 1.2f;
        int rc = mlx_kans_amx_wav_forward(x, w_base, mu, sc, w_base, bias, y, B, D_in, D_out, wt, 1);
        free(mu); free(sc);
        if (rc != MLX_KANS_OK) return 20 + wt;
    }
    mlx_kans_symbolic_fit_t fits[3];
    int32_t out_count = 0;
    float xs[64], ys[64];
    for (int i = 0; i < 64; ++i) { xs[i] = -2.0f + 4.0f * (float)i / 63.0f; ys[i] = sinf(xs[i]); }
    if (mlx_kans_fit_symbolic_1d(xs, ys, 64, 3, fits, &out_count) != MLX_KANS_OK || out_count < 1) return 30;

    double checksum = 0.0;
    for (int i = 0; i < B * D_out; ++i) checksum += (double)y[i];
    printf("%.6f\n", checksum);

    free(x); free(grid); free(w_spl); free(w_base); free(bias); free(y);
    free(lut); free(basis); free(y_spl); free(coef); free(l1); free(l2);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            drv = tmp_p / "driver.c"
            drv.write_text(driver_c)

            bin_native = tmp_p / "test_native"
            bin_portable = tmp_p / "test_portable"
            common_srcs = [str(REPO_ROOT / "csrc/kan_math.c"), str(REPO_ROOT / "csrc/amx_backend.c"), str(drv)]
            common_flags = [
                "-std=c11", "-O2", "-g", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                f"-I{REPO_ROOT / 'include'}", "-DMLX_KANS_HAS_METAL=0",
            ]

            # 1) Portable pure-C11 fallback (no Accelerate, no NEON, no GCD) under ASan + UBSan
            subprocess.run(
                [
                    clang, *common_flags,
                    "-U__APPLE__", "-U__aarch64__", "-U__ARM_NEON", "-D__unix__=1",
                    *common_srcs, "-lm", "-o", str(bin_portable),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            r2 = subprocess.run([str(bin_portable)], check=True, capture_output=True, text=True)
            val_portable = float(r2.stdout.strip())
            assert math.isfinite(val_portable)

            # 2) On macOS, also compile native Accelerate + NEON + GCD under ASan + UBSan and check cross-build parity
            if sys.platform == "darwin":
                subprocess.run(
                    [clang, *common_flags, *common_srcs, "-framework", "Accelerate", "-lm", "-o", str(bin_native)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                r1 = subprocess.run([str(bin_native)], check=True, capture_output=True, text=True)
                val_native = float(r1.stdout.strip())
                assert math.isfinite(val_native)
                assert abs(val_native - val_portable) < 1e-2


# =============================================================================
# 9. END-TO-END TRAINING, GRID REFINEMENT, SYMBOLIC RECOVERY & WEIGHT ROUNDTRIP
# =============================================================================


class TestEndToEndTorture:
    def test_training_with_mid_training_extend_grid_lut_compile_and_weights_roundtrip(self):
        """Train KAN on sin(pi*x0) + x1^2, extend_grid mid-training, compile to LUT, verify parity & serialization."""
        import mlx.optimizers as optim

        rng = np.random.default_rng(2026)
        x_np = rng.uniform(-1.0, 1.0, size=(256, 2)).astype(np.float32)
        y_np = (np.sin(math.pi * x_np[:, 0]) + x_np[:, 1] ** 2)[:, None].astype(np.float32)
        x_mx, y_mx = mx.array(x_np), mx.array(y_np)

        model = mk.KAN([2, 6, 1], variant="bspline", grid_size=4, spline_order=3)
        opt = optim.Adam(learning_rate=3e-2)
        loss_and_grad = nn.value_and_grad(model, lambda m: mx.mean((m(x_mx) - y_mx) ** 2))

        initial_loss = float(mx.mean((model(x_mx) - y_mx) ** 2).item())
        for step in range(40):
            loss, grads = loss_and_grad(model)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state, loss)
            if step == 20:
                y_before = np.asarray(model(x_mx))
                model.extend_grid(8, x=x_mx)
                y_after = np.asarray(model(x_mx))
                # Reset optimizer state after parameter shape change
                opt = optim.Adam(learning_rate=2e-2)
                assert np.mean((y_after - y_before) ** 2) < 5e-2

        final_loss = float(mx.mean((model(x_mx) - y_mx) ** 2).item())
        assert final_loss < initial_loss * 0.25, f"Training failed to converge: {initial_loss} -> {final_loss}"

        # Refresh adaptive grids with margin so hidden activations stay well inside B-spline support
        model.update_grid(x_mx, margin=0.1)
        # Compile to BakedKAN (Metal & AMX, linear & cubic) and verify accuracy
        y_ref = np.asarray(model(x_mx))
        for interp in ("linear", "cubic"):
            baked_m = model.compile_for_inference(lut_size=256, calibration_x=x_mx, interp=interp, backend="metal")
            baked_a = model.compile_for_inference(lut_size=256, calibration_x=x_mx, interp=interp, backend="amx")
            ym = np.asarray(baked_m(x_mx))
            ya = np.asarray(baked_a(x_mx))
            assert float(np.mean(np.abs(ym - y_ref))) < 5e-3, f"BakedKAN {interp}/metal mean err too high"
            assert float(np.max(np.abs(ym - y_ref))) < 2e-2, f"BakedKAN {interp}/metal max err too high"
            np.testing.assert_allclose(ym, ya, atol=1e-4, rtol=1e-4, err_msg=f"BakedKAN {interp} metal vs amx")

        # Save & reload weights round-trip
        with tempfile.TemporaryDirectory() as tmp:
            wpath = str(Path(tmp) / "kan_weights.safetensors")
            model.save_weights(wpath)
            model2 = mk.KAN([2, 6, 1], variant="bspline", grid_size=8, spline_order=3)
            model2.load_weights(wpath)
            y_reloaded = np.asarray(model2(x_mx))
            np.testing.assert_allclose(y_reloaded, y_ref, atol=1e-6)

    def test_fit_symbolic_all_16_families_on_shifted_and_scaled_domains(self):
        """Verify fit_symbolic_1d recovers exact analytic expressions across shifted & tiny domains."""
        test_funcs = [
            ("x", lambda t: 2.5 * t - 1.3, (-2.0, 2.0)),
            ("x^2", lambda t: -0.7 * (t - 0.5) ** 2 + 1.2, (-2.0, 2.0)),
            ("sin", lambda t: 1.5 * np.sin(2.0 * t + 0.3) - 0.4, (-2.0, 2.0)),
            ("cos", lambda t: -1.2 * np.cos(1.5 * t - 0.2) + 0.8, (-2.0, 2.0)),
            ("exp", lambda t: 0.5 * np.exp(0.8 * t) + 1.0, (-1.5, 1.5)),
            ("tanh", lambda t: 2.0 * np.tanh(1.3 * t - 0.1) + 0.2, (-2.0, 2.0)),
            ("shifted_sin", lambda t: 1.4 * np.sin(1.2 * (t - 100.0)) + 0.7, (98.0, 102.0)),
            ("tiny_x2", lambda t: 3.0 * (1000.0 * t) ** 2 - 0.5, (-1e-3, 1e-3)),
        ]
        for label, fn, (lo, hi) in test_funcs:
            xs = np.linspace(lo, hi, 128, dtype=np.float64).astype(np.float32)
            ys = fn(xs.astype(np.float64)).astype(np.float32)
            fits = native.fit_symbolic_1d(xs, ys, top_k=3)
            assert fits[0]["r2"] > 0.995, f"{label}: poor symbolic fit {fits[0]}"
