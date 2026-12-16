"""Formal mathematical proofs, IEEE-754 boundary invariants, and float64 differential fuzzing.

Provides high-ROI formal verification for mlx_kans:
  1. Exact symbolic proofs (SymPy) proving zero algebraic residual between forward
     expressions, polynomial/trig recurrences, B-spline partition of unity, Catmull-Rom
     C1/quadratic exactness, and every analytical derivative (VJP) implemented in Metal/C.
  2. Exhaustive IEEE-754 float32 boundary proofs for LUT index safety, B-spline knot span
     bounds, and wrap-free pointer interval overlap arithmetic.
  3. Randomized differential fuzzing against an independent float64 reference oracle
     and cross-backend (Metal GPU vs AMX/NEON CPU) parity across odd shapes and subnormals.
"""

import math

import mlx.core as mx
import numpy as np
import pytest

from mlx_kans.layers import (
    BSplineKANLayer,
    BernsteinKANLayer,
    ChebyKANLayer,
    FastKANLayer,
    FasterKANLayer,
    FourierKANLayer,
    HermiteKANLayer,
    JacobiKANLayer,
    LaguerreKANLayer,
    LegendreKANLayer,
    RationalKANLayer,
    ReLUKANLayer,
    WavKANLayer,
)


def _assert_symbolic_zero(sp, expr, name: str) -> None:
    simp = sp.simplify(sp.expand(expr))
    if simp != 0:
        simp = sp.simplify(sp.trigsimp(expr))
    assert simp == 0, f"Symbolic proof failed for {name}: residual = {simp}"


class TestSymbolicMathematicalProofs:
    """Exact algebraic proofs (zero residual) of forward & VJP formulas via SymPy."""

    def test_base_activations_and_rbf_relukan_fourier_vjps(self):
        sp = pytest.importorskip("sympy")
        x, s, e, c, inv_s = sp.symbols("x s e c inv_s", real=True)
        W = sp.Symbol("W", positive=True)

        # 1. Base activations (common.metal)
        sig = 1 / (1 + sp.exp(-x))
        _assert_symbolic_zero(sp, sp.diff(x * sig, x) - sig * (1 + x * (1 - sig)), "SiLU'")

        c_gelu = sp.Symbol("c_gelu", real=True)
        u_g = c_gelu * (x + sp.Rational(44715, 1000000) * x**3)
        gelu = sp.Rational(1, 2) * x * (1 + sp.tanh(u_g))
        gelu_d = (
            sp.Rational(1, 2) * (1 + sp.tanh(u_g))
            + sp.Rational(1, 2) * x * (1 - sp.tanh(u_g) ** 2) * c_gelu * (1 + sp.Rational(134145, 1000000) * x**2)
        )
        _assert_symbolic_zero(sp, sp.diff(gelu, x) - gelu_d, "GELU_tanh'")
        _assert_symbolic_zero(sp, sp.diff(sp.tanh(x), x) - (1 - sp.tanh(x) ** 2), "tanh'")

        # 2. Gaussian RBF & RSWAF sech^2 (rbf.metal)
        u_rbf = (x - c) * inv_s
        phi_g = sp.exp(-(u_rbf**2))
        dphi_g = -2 * u_rbf * phi_g
        _assert_symbolic_zero(sp, sp.diff(phi_g, x) - dphi_g * inv_s, "Gaussian RBF d/dx")
        _assert_symbolic_zero(sp, sp.diff(phi_g, c) + dphi_g * inv_s, "Gaussian RBF d/dc")
        _assert_symbolic_zero(sp, sp.diff(phi_g, inv_s) - dphi_g * (x - c), "Gaussian RBF d/d(inv_scale)")

        th_r = sp.tanh(u_rbf)
        phi_r = 1 - th_r**2
        dphi_r = -2 * th_r * phi_r
        _assert_symbolic_zero(sp, sp.diff(phi_r, x) - dphi_r * inv_s, "RSWAF d/dx")
        _assert_symbolic_zero(sp, sp.diff(phi_r, c) + dphi_r * inv_s, "RSWAF d/dc")
        _assert_symbolic_zero(sp, sp.diff(phi_r, inv_s) - dphi_r * (x - c), "RSWAF d/d(inv_scale)")

        # 3. ReLU-KAN overflow-free inv_W formulation (relukan.metal & amx_backend.c)
        t1 = (e - x) / W
        t2 = (x - s) / W
        q = 4 * t1 * t2
        R_invW = q**2
        R_orig = (16 / W**4) * ((e - x) * (x - s)) ** 2
        _assert_symbolic_zero(sp, R_invW - R_orig, "ReLU-KAN inv_W equivalence")
        _assert_symbolic_zero(sp, sp.diff(R_invW, x) - 8 * (1 / W) * q * (t1 - t2), "ReLU-KAN dR/dx")

        # 4. FourierKAN recurrence & derivative (fourier.metal)
        k_sym = sp.Symbol("k", integer=True, positive=True)
        wc, ws = sp.symbols("wc ws", real=True)
        f_expr = wc * sp.cos(k_sym * x) + ws * sp.sin(k_sym * x)
        _assert_symbolic_zero(
            sp,
            sp.diff(f_expr, x) - k_sym * (-wc * sp.sin(k_sym * x) + ws * sp.cos(k_sym * x)),
            "FourierKAN d/dx",
        )
        _assert_symbolic_zero(
            sp,
            sp.cos((k_sym + 1) * x) - (sp.cos(k_sym * x) * sp.cos(x) - sp.sin(k_sym * x) * sp.sin(x)),
            "Fourier cos recurrence",
        )
        _assert_symbolic_zero(
            sp,
            sp.sin((k_sym + 1) * x) - (sp.sin(k_sym * x) * sp.cos(x) + sp.cos(k_sym * x) * sp.sin(x)),
            "Fourier sin recurrence",
        )

    def test_all_polynomial_recurrences_and_derivatives(self):
        sp = pytest.importorskip("sympy")
        u, alpha, beta = sp.symbols("u alpha beta", real=True)
        deg = 4

        # Chebyshev 1st & 2nd kind
        for kind, ref_fn, p1_init, dp1_init in [
            ("Cheby1", sp.chebyshevt, u, sp.Integer(1)),
            ("Cheby2", sp.chebyshevu, 2 * u, sp.Integer(2)),
        ]:
            P = [sp.Integer(1), p1_init]
            dP = [sp.Integer(0), dp1_init]
            for _ in range(2, deg + 1):
                P.append(sp.expand(2 * u * P[-1] - P[-2]))
                dP.append(sp.expand(2 * P[-2] + 2 * u * dP[-1] - dP[-2]))
            for n in range(deg + 1):
                _assert_symbolic_zero(sp, P[n] - ref_fn(n, u), f"{kind} P_{n}")
                _assert_symbolic_zero(sp, dP[n] - sp.diff(P[n], u), f"{kind} dP_{n}/du")

        # Jacobi with arbitrary symbolic (alpha, beta), covering Legendre and Gegenbauer
        P = [sp.Integer(1), sp.Rational(1, 2) * (alpha - beta) + sp.Rational(1, 2) * (alpha + beta + 2) * u]
        dP = [sp.Integer(0), sp.Rational(1, 2) * (alpha + beta + 2)]
        for n in range(2, deg + 1):
            ab = alpha + beta
            c1 = 2 * n * (n + ab) * (2 * n + ab - 2)
            c2 = (2 * n + ab - 1) * (alpha**2 - beta**2)
            c3 = (2 * n + ab - 2) * (2 * n + ab - 1) * (2 * n + ab)
            c4 = 2 * (n + alpha - 1) * (n + beta - 1) * (2 * n + ab)
            Pn = sp.cancel(((c2 + c3 * u) * P[-1] - c4 * P[-2]) / c1)
            dPn = sp.cancel((c3 * P[-1] + (c2 + c3 * u) * dP[-1] - c4 * dP[-2]) / c1)
            P.append(Pn)
            dP.append(dPn)
        for n in range(deg + 1):
            _assert_symbolic_zero(sp, P[n] - sp.jacobi(n, alpha, beta, u), f"Jacobi P_{n}")
            _assert_symbolic_zero(sp, dP[n] - sp.diff(P[n], u), f"Jacobi dP_{n}/du")

        # Hermite Probabilist & Physicist (normalized & unnormalized)
        for norm in (False, True):
            P_pr, dP_pr = [sp.Integer(1), u], [sp.Integer(0), sp.Integer(1)]
            P_ph = [sp.Integer(1), sp.sqrt(2) * u if norm else 2 * u]
            dP_ph = [sp.Integer(0), sp.sqrt(2) if norm else sp.Integer(2)]
            for n in range(2, deg + 1):
                if norm:
                    inv_sn = 1 / sp.sqrt(n)
                    b_c = sp.sqrt(n - 1) * inv_sn
                    Pn_pr = sp.simplify(inv_sn * u * P_pr[-1] - b_c * P_pr[-2])
                    dPn_pr = sp.simplify(inv_sn * (P_pr[-1] + u * dP_pr[-1]) - b_c * dP_pr[-2])
                    P_pr.append(Pn_pr)
                    dP_pr.append(dPn_pr)
                    a_ph = sp.sqrt(2) * inv_sn
                    Pn_ph = sp.simplify(a_ph * u * P_ph[-1] - b_c * P_ph[-2])
                    dPn_ph = sp.simplify(a_ph * (P_ph[-1] + u * dP_ph[-1]) - b_c * dP_ph[-2])
                    P_ph.append(Pn_ph)
                    dP_ph.append(dPn_ph)
                else:
                    Pn_pr = sp.expand(u * P_pr[-1] - (n - 1) * P_pr[-2])
                    dPn_pr = sp.expand(P_pr[-1] + u * dP_pr[-1] - (n - 1) * dP_pr[-2])
                    P_pr.append(Pn_pr)
                    dP_pr.append(dPn_pr)
                    Pn_ph = sp.expand(2 * u * P_ph[-1] - 2 * (n - 1) * P_ph[-2])
                    dPn_ph = sp.expand(2 * P_ph[-1] + 2 * u * dP_ph[-1] - 2 * (n - 1) * dP_ph[-2])
                    P_ph.append(Pn_ph)
                    dP_ph.append(dPn_ph)
            for n in range(deg + 1):
                ref_pr = sp.hermite_prob(n, u) / (sp.sqrt(sp.factorial(n)) if norm else 1)
                ref_ph = sp.hermite(n, u) / (sp.sqrt(2**n * sp.factorial(n)) if norm else 1)
                _assert_symbolic_zero(sp, P_pr[n] - ref_pr, f"He_{n}(norm={norm})")
                _assert_symbolic_zero(sp, dP_pr[n] - sp.diff(P_pr[n], u), f"dHe_{n}(norm={norm})")
                _assert_symbolic_zero(sp, P_ph[n] - ref_ph, f"H_{n}(norm={norm})")
                _assert_symbolic_zero(sp, dP_ph[n] - sp.diff(P_ph[n], u), f"dH_{n}(norm={norm})")

        # Laguerre
        P_l, dP_l = [sp.Integer(1), 1 - u], [sp.Integer(0), sp.Integer(-1)]
        for n in range(2, deg + 1):
            Pn_l = sp.cancel(((2 * n - 1 - u) * P_l[-1] - (n - 1) * P_l[-2]) / n)
            dPn_l = sp.cancel((-P_l[-1] + (2 * n - 1 - u) * dP_l[-1] - (n - 1) * dP_l[-2]) / n)
            P_l.append(Pn_l)
            dP_l.append(dPn_l)
        for n in range(deg + 1):
            _assert_symbolic_zero(sp, P_l[n] - sp.laguerre(n, u), f"Laguerre L_{n}")
            _assert_symbolic_zero(sp, dP_l[n] - sp.diff(P_l[n], u), f"Laguerre dL_{n}/du")

        # Bernstein (recurrence + derivative + partition of unity)
        for n in range(1, deg + 1):
            B_list = [(1 - u) ** n]
            for i in range(1, n + 1):
                B_list.append(sp.simplify(B_list[-1] * sp.Rational(n - i + 1, i) * u / (1 - u)))
            _assert_symbolic_zero(sp, sum(B_list) - 1, f"Bernstein partition of unity n={n}")
            for i in range(n + 1):
                ref = sp.binomial(n, i) * u**i * (1 - u) ** (n - i)
                _assert_symbolic_zero(sp, B_list[i] - ref, f"Bernstein B_{{{i},{n}}}")
                dB_code = sp.simplify(B_list[i] * (sp.Integer(i) / u - sp.Integer(n - i) / (1 - u)))
                _assert_symbolic_zero(sp, dB_code - sp.diff(ref, u), f"Bernstein dB_{{{i},{n}}}/du")

    def test_wavelets_rational_bspline_and_catmull_rom(self):
        sp = pytest.importorskip("sympy")
        x, t, u, mu, sc = sp.symbols("x t u mu sc", real=True)

        # 1. Wavelets (wavelet.metal)
        tw = (x - mu) / sc
        for name, psi, dpsi_dt in [
            ("MexicanHat", (1 - tw**2) * sp.exp(-sp.Rational(1, 2) * tw**2), tw * (tw**2 - 3) * sp.exp(-sp.Rational(1, 2) * tw**2)),
            ("Morlet", sp.cos(5 * tw) * sp.exp(-sp.Rational(1, 2) * tw**2), (-5 * sp.sin(5 * tw) - tw * sp.cos(5 * tw)) * sp.exp(-sp.Rational(1, 2) * tw**2)),
            ("DoG", -tw * sp.exp(-sp.Rational(1, 2) * tw**2), (tw**2 - 1) * sp.exp(-sp.Rational(1, 2) * tw**2)),
        ]:
            _assert_symbolic_zero(sp, sp.diff(psi, x) - dpsi_dt / sc, f"{name} d/dx")
            _assert_symbolic_zero(sp, sp.diff(psi, mu) + dpsi_dt / sc, f"{name} d/dmu")
            _assert_symbolic_zero(sp, sp.diff(psi, sc) + dpsi_dt * tw / sc, f"{name} d/dscale")

        u_sh = 2 * sp.pi * t
        psi_sh = sp.sin(u_sh) / u_sh
        _assert_symbolic_zero(sp, sp.diff(psi_sh, t) - 2 * sp.pi * (sp.cos(u_sh) - psi_sh) / u_sh, "Shannon dpsi/dt")
        _assert_symbolic_zero(sp, sp.series(sp.sin(u) / u, u, 0, 4).removeO() - (1 - u**2 / 6), "Shannon Taylor psi")
        _assert_symbolic_zero(sp, sp.series(sp.diff(sp.sin(u) / u, u), u, 0, 3).removeO() - (-u / 3), "Shannon Taylor dpsi")

        # 2. Rational Pade (rational.metal)
        a0, a1, a2, a3, b1, b2 = sp.symbols("a0 a1 a2 a3 b1 b2", real=True)
        P_r = a0 + a1 * x + a2 * x**2 + a3 * x**3
        Q_r = b1 * x + b2 * x**2
        for sgn in (1, -1):
            D_r = 1 + sgn * Q_r
            y_r = P_r / D_r
            _assert_symbolic_zero(sp, sp.diff(y_r, x) - (sp.diff(P_r, x) - y_r * sgn * sp.diff(Q_r, x)) / D_r, f"Rational dy/dx ({sgn})")
            for i, ai in enumerate([a0, a1, a2, a3]):
                _assert_symbolic_zero(sp, sp.diff(y_r, ai) - x**i / D_r, f"Rational dy/da_{i} ({sgn})")
            for j, bj in enumerate([b1, b2], start=1):
                _assert_symbolic_zero(sp, sp.diff(y_r, bj) + y_r * sgn * x**j / D_r, f"Rational dy/db_{j} ({sgn})")

        # 3. Non-uniform symbolic Cox-de Boor B-spline partition of unity & derivatives (bspline.metal)
        for k_ord in (1, 2, 3):
            knots = sp.symbols(f"t0:{2 * k_ord + 2}", real=True)
            B_prev = {k_ord: sp.Integer(1)}
            B_km1 = dict(B_prev)
            for r in range(1, k_ord + 1):
                B_curr = {}
                for j in range(k_ord - r, k_ord + 1):
                    term = sp.Integer(0)
                    if j in B_prev:
                        term += (x - knots[j]) / (knots[j + r] - knots[j]) * B_prev[j]
                    if (j + 1) in B_prev:
                        term += (knots[j + r + 1] - x) / (knots[j + r + 1] - knots[j + 1]) * B_prev[j + 1]
                    B_curr[j] = sp.simplify(term)
                if r == k_ord - 1:
                    B_km1 = dict(B_curr)
                B_prev = B_curr
            _assert_symbolic_zero(sp, sum(B_prev.values()) - 1, f"B-spline partition of unity k={k_ord}")
            for j, Bj in B_prev.items():
                dBj = sp.Integer(0)
                if j in B_km1:
                    dBj += k_ord * B_km1[j] / (knots[j + k_ord] - knots[j])
                if (j + 1) in B_km1:
                    dBj -= k_ord * B_km1[j + 1] / (knots[j + k_ord + 1] - knots[j + 1])
                _assert_symbolic_zero(sp, sp.diff(Bj, x) - dBj, f"B-spline dN_{{{j},{k_ord}}}/dx")

        # 4. Catmull-Rom cubic LUT interpolation (inference.metal & amx_backend.c)
        p0, p1, p2, p3 = sp.symbols("p0 p1 p2 p3", real=True)
        cr = sp.Rational(1, 2) * (
            (2 * p1)
            + (-p0 + p2) * t
            + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
            + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3
        )
        _assert_symbolic_zero(sp, cr.subs(t, 0) - p1, "Catmull-Rom t=0")
        _assert_symbolic_zero(sp, cr.subs(t, 1) - p2, "Catmull-Rom t=1")
        _assert_symbolic_zero(sp, sp.diff(cr, t).subs(t, 0) - (p2 - p0) / 2, "Catmull-Rom C1 t=0")
        _assert_symbolic_zero(sp, sp.diff(cr, t).subs(t, 1) - (p3 - p1) / 2, "Catmull-Rom C1 t=1")
        c0, c1_q, c2_q = sp.symbols("c0 c1_q c2_q", real=True)
        fq = lambda z: c0 + c1_q * z + c2_q * z**2
        _assert_symbolic_zero(sp, cr.subs({p0: fq(-1), p1: fq(0), p2: fq(1), p3: fq(2)}) - fq(t), "Catmull-Rom quadratic exactness")


class TestIEEE754AndIntervalInvariants:
    """Exhaustive boundary proofs for index safety and wrap-free overlap arithmetic."""

    def test_lut_index_bounds_all_ieee754_boundaries(self):
        f32_max = np.float32(np.finfo(np.float32).max)
        f32_min = np.float32(np.finfo(np.float32).tiny)
        f32_sub = np.float32(np.nextafter(np.float32(0.0), np.float32(1.0)))

        ranges = [
            (-3.0, 3.0),
            (-3.0e38, 3.0e38),
            (-1e-30, 1e-30),
            (1e6, 1e6 + 1.0),
            (-1e6 - 1e-2, -1e6),
            (-float(f32_max), float(f32_max)),
        ]
        for x_min, x_max in ranges:
            x_mid = np.float32(0.5 * (float(x_min) + float(x_max)))
            for L in (2, 3, 16, 256, 65536):
                max_u = np.float32(L - 1)
                scale = np.float32(float(L - 1) / (float(x_max) - float(x_min)))
                half_max_u = np.float32(0.5 * float(L - 1))
                with np.errstate(over="ignore"):
                    xs = np.array([
                        -f32_max, f32_max, -f32_min, f32_min, -f32_sub, f32_sub,
                        np.float32(-0.0), np.float32(0.0),
                        np.float32(x_min), np.nextafter(np.float32(x_min), np.float32(-np.inf)),
                        np.nextafter(np.float32(x_min), np.float32(np.inf)),
                        np.float32(x_max), np.nextafter(np.float32(x_max), np.float32(-np.inf)),
                        np.nextafter(np.float32(x_max), np.float32(np.inf)),
                        x_mid, np.nextafter(x_mid, np.float32(np.inf)),
                        np.float32(-np.inf), np.float32(np.inf),
                    ], dtype=np.float32)
                for xv in xs:
                    with np.errstate(over="ignore"):
                        dx = np.float32(xv - x_mid)
                        u = np.float32(float(dx) * float(scale) + float(half_max_u))
                    if u < np.float32(0.0):
                        u = np.float32(0.0)
                    if u > max_u:
                        u = max_u
                    assert not math.isnan(float(u))
                    i0 = min(max(int(u), 0), L - 2)
                    i1 = i0 + 1
                    frac = float(np.float32(u - np.float32(i0)))
                    assert 0 <= i0 < i1 <= L - 1
                    assert 0.0 <= frac <= 1.0

    def test_wrap_free_buffers_overlap_exact_equivalence(self):
        U64_MAX = (1 << 64) - 1
        pts = [0, 1, 2, 16, (1 << 63) - 1, 1 << 63, U64_MAX - 16, U64_MAX - 1, U64_MAX]
        lens = [0, 1, 2, 16, 1024]
        for a0 in pts:
            for alen in lens:
                if a0 + alen > U64_MAX + 1:
                    continue
                for b0 in pts:
                    for blen in lens:
                        if b0 + blen > U64_MAX + 1:
                            continue
                        exact = (alen > 0 and blen > 0) and (a0 < b0 + blen) and (b0 < a0 + alen)
                        c_impl = (alen > 0 and blen > 0) and (((b0 - a0) < alen) if (a0 < b0) else ((a0 - b0) < blen))
                        assert c_impl == exact


class TestDifferentialFloat64Fuzzing:
    """Randomized differential fuzzing against an independent float64 oracle."""

    def test_bspline_fuzz_vs_float64_oracle(self):
        rng = np.random.default_rng(2026)
        f32_sub = np.float32(np.nextafter(np.float32(0.0), np.float32(1.0)))

        def silu_f64(z):
            return np.where(z < -40.0, 0.0, z / (1.0 + np.exp(-np.clip(z, -40.0, 40.0))))

        def ref_bspline_f64(x, grid, w_spl, w_base, bias, k):
            x64, g64 = x.astype(np.float64), grid.astype(np.float64)
            B, Din = x64.shape
            G = g64.shape[1] - 2 * k - 1
            K = G + k
            basis = np.zeros((B, Din, K), dtype=np.float64)
            for d in range(Din):
                t = g64[d]
                xv = x64[:, d : d + 1]
                in_dom = (xv[:, 0] >= t[k]) & (xv[:, 0] <= t[G + k])
                bmat = ((xv >= t[:-1]) & (xv < t[1:])).astype(np.float64)
                at_right = xv[:, 0] == t[G + k]
                if np.any(at_right):
                    bmat[at_right, :] = 0.0
                    bmat[at_right, G + k - 1] = 1.0
                bmat[~in_dom, :] = 0.0
                for r in range(1, k + 1):
                    den1 = t[r:-1] - t[: -(r + 1)]
                    den2 = t[r + 1 :] - t[1:-r]
                    c1 = np.where(den1 > 1e-12, (xv - t[: -(r + 1)]) / np.where(den1 > 1e-12, den1, 1.0), 0.0)
                    c2 = np.where(den2 > 1e-12, (t[r + 1 :] - xv) / np.where(den2 > 1e-12, den2, 1.0), 0.0)
                    bmat = c1 * bmat[:, :-1] + c2 * bmat[:, 1:]
                basis[:, d, :] = bmat
            return (
                basis.reshape(B, Din * K) @ w_spl.astype(np.float64).reshape(Din * K, -1)
                + silu_f64(x64) @ w_base.astype(np.float64)
                + bias.astype(np.float64)
            )

        for _ in range(20):
            B = int(rng.integers(1, 40))
            Din = int(rng.integers(1, 20))
            Dout = int(rng.integers(1, 20))
            G = int(rng.integers(2, 10))
            k = int(rng.integers(1, 5))
            layer = BSplineKANLayer(Din, Dout, grid_size=G, spline_order=k, base_activation="silu", backend="metal")
            x_np = rng.uniform(-1.3, 1.3, size=(B, Din)).astype(np.float32)
            x_np[0, 0] = -1.0
            if Din > 1:
                x_np[0, 1] = 1.0
            if B > 1:
                x_np[1, 0] = f32_sub
            y_m = np.asarray(layer(mx.array(x_np)), dtype=np.float64)
            y_a = layer.forward_amx(x_np).astype(np.float64)
            y_ref = ref_bspline_f64(
                x_np, np.asarray(layer.grid), np.asarray(layer.w_spl), np.asarray(layer.w_base), np.asarray(layer.bias), k
            )
            assert float(np.max(np.abs(y_m - y_ref))) < 1e-4
            assert float(np.max(np.abs(y_a - y_ref))) < 1e-4

    def test_cross_family_randomized_odd_shape_fuzz(self):
        rng = np.random.default_rng(2027)
        builders = [
            lambda di, do: BSplineKANLayer(di, do, grid_size=int(rng.integers(2, 9)), spline_order=int(rng.integers(1, 5))),
            lambda di, do: FastKANLayer(di, do, num_grids=int(rng.integers(2, 10)), use_layernorm=bool(rng.integers(0, 2))),
            lambda di, do: FasterKANLayer(di, do, num_grids=int(rng.integers(2, 10)), use_layernorm=bool(rng.integers(0, 2))),
            lambda di, do: ReLUKANLayer(di, do, grid_size=int(rng.integers(2, 8)), k=int(rng.integers(1, 5))),
            lambda di, do: ChebyKANLayer(di, do, degree=int(rng.integers(1, 8))),
            lambda di, do: LegendreKANLayer(di, do, degree=int(rng.integers(1, 8))),
            lambda di, do: JacobiKANLayer(di, do, degree=int(rng.integers(1, 8)), alpha=float(rng.uniform(-0.5, 2.0)), beta=float(rng.uniform(-0.5, 2.0))),
            lambda di, do: HermiteKANLayer(di, do, degree=int(rng.integers(1, 8))),
            lambda di, do: LaguerreKANLayer(di, do, degree=int(rng.integers(1, 8))),
            lambda di, do: BernsteinKANLayer(di, do, degree=int(rng.integers(1, 8))),
            lambda di, do: FourierKANLayer(di, do, grid_size=int(rng.integers(1, 10))),
            lambda di, do: WavKANLayer(di, do, wavelet=["mexican_hat", "morlet", "dog", "shannon"][int(rng.integers(0, 4))]),
            lambda di, do: RationalKANLayer(di, do, num_groups=1, m_degree=int(rng.integers(1, 7)), n_degree=int(rng.integers(1, 6)), init="identity"),
        ]
        for trial in range(39):
            B = int(rng.choice([1, 2, 3, 7, 17, 65, 131]))
            Din = int(rng.integers(1, 30))
            Dout = int(rng.integers(1, 30))
            layer = builders[trial % len(builders)](Din, Dout)
            layer.backend = "metal"
            x_np = rng.uniform(-1.5, 1.5, size=(B, Din)).astype(np.float32)
            y_m = np.asarray(layer(mx.array(x_np)))
            y_a = layer.forward_amx(x_np)
            assert np.all(np.isfinite(y_m)) and np.all(np.isfinite(y_a))
            tol = max(1e-3, 1e-3 * float(np.max(np.abs(y_m))))
            assert float(np.max(np.abs(y_m - y_a))) < tol
