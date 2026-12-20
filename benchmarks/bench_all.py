"""Apple Silicon (MLX + Metal) benchmark comparing mlx_kans against naive MLX."""

from __future__ import annotations

import time

import mlx.core as mx
from mlx import nn

import mlx_kans
from mlx_kans import (
    BSplineKANLayer,
    ChebyKANLayer,
    FastKANLayer,
    FourierKANLayer,
    GRKANLayer,
    ReLUKANLayer,
    WavKANLayer,
)


def bench(fn, warmup=10, iters=50):
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
        mx.eval(out)
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0 / iters


# ---- Naive pure-MLX reference implementations ----

def naive_bspline_fwd(x, grid, w_spl, w_base, bias, k=3):
    # grid: [Din, G+2k+1], x: [B, Din]
    x3 = x[:, :, None]
    g = grid[None, :, :]
    x_left = g[:, :, k : k + 1]
    x_right = g[:, :, -k - 1 : -k]
    in_dom = (x3 >= x_left) & (x3 <= x_right)
    bases = ((x3 >= g[:, :, :-1]) & (x3 < g[:, :, 1:])).astype(x.dtype)
    right_mask = (x3 == x_right) & (bases.sum(axis=-1, keepdims=True) == 0)
    is_last = mx.arange(g.shape[-1] - 1)[None, None, :] == (g.shape[-1] - k - 2)
    bases = mx.where(is_last & right_mask, mx.ones_like(bases), bases)
    bases = mx.where(in_dom, bases, mx.zeros_like(bases))
    for deg in range(1, k + 1):
        num1 = x3 - g[:, :, :-(deg + 1)]
        den1 = g[:, :, deg:-1] - g[:, :, :-(deg + 1)]
        num2 = g[:, :, deg + 1:] - x3
        den2 = g[:, :, deg + 1:] - g[:, :, 1:-deg]
        bases = (num1 / (den1 + 1e-12)) * bases[:, :, :-1] + (num2 / (den2 + 1e-12)) * bases[:, :, 1:]
    B, Din, K = bases.shape
    y = mx.matmul(bases.reshape(B, Din * K), w_spl.reshape(Din * K, -1))
    return y + mx.matmul(nn.silu(x), w_base) + bias


def naive_rbf_fwd(x, centers, inv_scale, w_rbf, w_base, bias):
    u = (x[:, :, None] - centers[None, None, :]) * inv_scale[None, None, :]
    basis = mx.exp(-(u * u))
    B, Din, G = basis.shape
    return mx.matmul(basis.reshape(B, Din * G), w_rbf.reshape(Din * G, -1)) + mx.matmul(nn.silu(x), w_base) + bias


def naive_relukan_fwd(x, w_relu, w_base, bias, G=8, k=3):
    K = G + k
    h = 2.0 / G
    W = (k + 1) * h
    norm_c = 16.0 / (W ** 4)
    idx = mx.arange(K, dtype=x.dtype)
    si = -1.0 + (idx - k) * h
    ei = -1.0 + (idx + 1.0) * h
    p = nn.relu(ei[None, None, :] - x[:, :, None]) * nn.relu(x[:, :, None] - si[None, None, :])
    R = norm_c * (p * p)
    B, Din, _ = R.shape
    return mx.matmul(R.reshape(B, Din * K), w_relu.reshape(Din * K, -1)) + mx.matmul(nn.silu(x), w_base) + bias


def naive_cheby_fwd(x, w_poly, bias, degree=6):
    u = mx.tanh(x)
    polys = [mx.ones_like(u), u]
    for _ in range(2, degree + 1):
        polys.append(2.0 * u * polys[-1] - polys[-2])
    basis = mx.stack(polys, axis=-1)
    B, Din, K = basis.shape
    return mx.matmul(basis.reshape(B, Din * K), w_poly.reshape(Din * K, -1)) + bias


def naive_fourier_fwd(x, w_fourier, bias, G=8):
    k = mx.arange(1, G + 1, dtype=x.dtype)[None, None, :]
    ang = x[:, :, None] * k
    basis = mx.concatenate([mx.cos(ang), mx.sin(ang)], axis=-1)
    B, Din, twoG = basis.shape
    return mx.matmul(basis.reshape(B, Din * twoG), w_fourier.reshape(Din * twoG, -1)) + bias


def naive_wavkan_fwd(x, w_wav, mu, scale, w_base, bias):
    t = (x[:, :, None] - mu[None, :, :]) / scale[None, :, :]
    psi = (1.0 - t * t) * mx.exp(-0.5 * t * t)
    y = mx.sum(psi * w_wav[None, :, :], axis=1)
    return y + mx.matmul(nn.silu(x), w_base) + bias


def naive_rational_fwd(x, a, b, weight, bias):
    B, D = x.shape
    G = a.shape[0]
    xg = x.reshape(B, G, D // G)
    P = a[:, 5:6]
    for i in range(4, -1, -1):
        P = P * xg + a[:, i : i + 1]
    S = b[:, 3:4]
    for j in range(2, -1, -1):
        S = S * xg + b[:, j : j + 1]
    S = S * xg
    h = (P / (1.0 + mx.abs(S))).reshape(B, D)
    return mx.matmul(h, weight) + bias


def run_suite(B: int, Din: int, Dout: int):
    print(f"\n{'='*86}")
    print(f"Apple Silicon Benchmark: B={B}, D_in={Din}, D_out={Dout} (fp32)")
    print(f"{'='*86}")
    print(f"{'KAN Variant':<24} | {'Naive Fwd':>10} | {'Metal Fwd':>10} | {'Fwd Spd':>8} | {'Naive F+B':>10} | {'Metal F+B':>10} | {'F+B Spd':>8}")
    print("-" * 86)

    x = mx.random.normal((B, Din))
    mx.eval(x)

    def report(name, fn_naive, fn_metal, grad_naive, grad_metal):
        tf_n = bench(fn_naive)
        tf_m = bench(fn_metal)
        tb_n = bench(grad_naive)
        tb_m = bench(grad_metal)
        print(
            f"{name:<24} | {tf_n:8.3f}ms | {tf_m:8.3f}ms | {tf_n/tf_m:7.2f}x | "
            f"{tb_n:8.3f}ms | {tb_m:8.3f}ms | {tb_n/tb_m:7.2f}x"
        )

    # 1. B-Spline (G=8, k=3)
    bs = BSplineKANLayer(Din, Dout, grid_size=8, spline_order=3)
    mx.eval(bs.parameters())
    g_bs_n = mx.value_and_grad(lambda x_, w, wb, b: naive_bspline_fwd(x_, bs.grid, w, wb, b, 3).sum(), argnums=(0, 1, 2, 3))
    g_bs_m = mx.value_and_grad(lambda x_, w, wb, b: mlx_kans.kernels.bspline_kan(x_, bs.grid, w, wb, b, k=3).sum(), argnums=(0, 1, 2, 3))
    report(
        "BSplineKAN (G=8,k=3)",
        lambda: naive_bspline_fwd(x, bs.grid, bs.w_spl, bs.w_base, bs.bias, 3),
        lambda: bs(x),
        lambda: g_bs_n(x, bs.w_spl, bs.w_base, bs.bias),
        lambda: g_bs_m(x, bs.w_spl, bs.w_base, bs.bias),
    )

    # 2. FastKAN (Gaussian RBF, G=8)
    fk = FastKANLayer(Din, Dout, num_grids=8, use_layernorm=False)
    mx.eval(fk.parameters())
    g_fk_n = mx.value_and_grad(lambda x_, w, wb, b: naive_rbf_fwd(x_, fk.centers, fk.inv_scale, w, wb, b).sum(), argnums=(0, 1, 2, 3))
    g_fk_m = mx.value_and_grad(lambda x_, w, wb, b: mlx_kans.kernels.rbf_kan(x_, fk.centers, fk.inv_scale, w, wb, b).sum(), argnums=(0, 1, 2, 3))
    report(
        "FastKAN (RBF G=8)",
        lambda: naive_rbf_fwd(x, fk.centers, fk.inv_scale, fk.w_rbf, fk.w_base, fk.bias),
        lambda: fk(x),
        lambda: g_fk_n(x, fk.w_rbf, fk.w_base, fk.bias),
        lambda: g_fk_m(x, fk.w_rbf, fk.w_base, fk.bias),
    )

    # 3. ReLU-KAN (G=8, k=3)
    rk = ReLUKANLayer(Din, Dout, grid_size=8, k=3)
    mx.eval(rk.parameters())
    g_rk_n = mx.value_and_grad(lambda x_, w, wb, b: naive_relukan_fwd(x_, w, wb, b, 8, 3).sum(), argnums=(0, 1, 2, 3))
    g_rk_m = mx.value_and_grad(lambda x_, w, wb, b: mlx_kans.kernels.relu_kan(x_, w, wb, b, k=3).sum(), argnums=(0, 1, 2, 3))
    report(
        "ReLUKAN (G=8,k=3)",
        lambda: naive_relukan_fwd(x, rk.w_relu, rk.w_base, rk.bias, 8, 3),
        lambda: rk(x),
        lambda: g_rk_n(x, rk.w_relu, rk.w_base, rk.bias),
        lambda: g_rk_m(x, rk.w_relu, rk.w_base, rk.bias),
    )

    # 4. ChebyKAN (deg=6)
    ck = ChebyKANLayer(Din, Dout, degree=6)
    mx.eval(ck.parameters())
    g_ck_n = mx.value_and_grad(lambda x_, w, b: naive_cheby_fwd(x_, w, b, 6).sum(), argnums=(0, 1, 2))
    g_ck_m = mx.value_and_grad(lambda x_, w, b: mlx_kans.kernels.poly_kan(x_, w, None, b, poly_type="cheby1").sum(), argnums=(0, 1, 2))
    report(
        "ChebyKAN (deg=6)",
        lambda: naive_cheby_fwd(x, ck.w_poly, ck.bias, 6),
        lambda: ck(x),
        lambda: g_ck_n(x, ck.w_poly, ck.bias),
        lambda: g_ck_m(x, ck.w_poly, ck.bias),
    )

    # 5. FourierKAN (G=8)
    fok = FourierKANLayer(Din, Dout, grid_size=8)
    mx.eval(fok.parameters())
    g_fo_n = mx.value_and_grad(lambda x_, w, b: naive_fourier_fwd(x_, w, b, 8).sum(), argnums=(0, 1, 2))
    g_fo_m = mx.value_and_grad(lambda x_, w, b: mlx_kans.kernels.fourier_kan(x_, w, None, b).sum(), argnums=(0, 1, 2))
    report(
        "FourierKAN (G=8)",
        lambda: naive_fourier_fwd(x, fok.w_fourier, fok.bias, 8),
        lambda: fok(x),
        lambda: g_fo_n(x, fok.w_fourier, fok.bias),
        lambda: g_fo_m(x, fok.w_fourier, fok.bias),
    )

    # 6. WavKAN (Mexican Hat)
    wk = WavKANLayer(Din, Dout, wavelet="mexican_hat")
    mx.eval(wk.parameters())
    g_wk_n = mx.value_and_grad(lambda x_, w, m_, s_, wb, b: naive_wavkan_fwd(x_, w, m_, s_, wb, b).sum(), argnums=(0, 1, 2, 3, 4, 5))
    g_wk_m = mx.value_and_grad(lambda x_, w, m_, s_, wb, b: mlx_kans.kernels.wav_kan(x_, w, m_, s_, wb, b).sum(), argnums=(0, 1, 2, 3, 4, 5))
    report(
        "WavKAN (MexicanHat)",
        lambda: naive_wavkan_fwd(x, wk.w_wav, wk.mu, wk.scale, wk.w_base, wk.bias),
        lambda: wk(x),
        lambda: g_wk_n(x, wk.w_wav, wk.mu, wk.scale, wk.w_base, wk.bias),
        lambda: g_wk_m(x, wk.w_wav, wk.mu, wk.scale, wk.w_base, wk.bias),
    )

    # 7. GRKAN / KAT (Safe Pade Rational)
    gk = GRKANLayer(Din, Dout, num_groups=8)
    mx.eval(gk.parameters())
    g_gk_n = mx.value_and_grad(lambda x_, a, b, w, bi: naive_rational_fwd(x_, a, b, w, bi).sum(), argnums=(0, 1, 2, 3, 4))
    g_gk_m = mx.value_and_grad(lambda x_, a, b, w, bi: mx.addmm(bi, mlx_kans.kernels.rational_activation(x_, a, b), w).sum(), argnums=(0, 1, 2, 3, 4))
    report(
        "GRKAN / KAT (Pade 5/4)",
        lambda: naive_rational_fwd(x, gk.rational.a, gk.rational.b, gk.weight, gk.bias),
        lambda: gk(x),
        lambda: g_gk_n(x, gk.rational.a, gk.rational.b, gk.weight, gk.bias),
        lambda: g_gk_m(x, gk.rational.a, gk.rational.b, gk.weight, gk.bias),
    )

    # 8. Universal Baked-LUT Inference (fp32 & fp16) vs BSplineKAN exact
    lut32 = bs.bake_lut(lut_size=256, x_range=(-3.0, 3.0), interp="linear", dtype=mx.float32)
    lut16 = bs.bake_lut(lut_size=256, x_range=(-3.0, 3.0), interp="linear", dtype=mx.float16)
    x16 = x.astype(mx.float16)
    mx.eval(lut32.parameters(), lut16.parameters(), x16)
    t_bs_n = bench(lambda: naive_bspline_fwd(x, bs.grid, bs.w_spl, bs.w_base, bs.bias, 3))
    t_lut32 = bench(lambda: lut32(x))
    t_lut16 = bench(lambda: lut16(x16))
    print(f"{'BakedLUT (fp32,L=256)':<24} | {t_bs_n:8.3f}ms | {t_lut32:8.3f}ms | {t_bs_n/t_lut32:7.2f}x | {'(inference)':>10} | {'-':>10} | {'-':>8}")
    print(f"{'BakedLUT (fp16,L=256)':<24} | {t_bs_n:8.3f}ms | {t_lut16:8.3f}ms | {t_bs_n/t_lut16:7.2f}x | {'(inference)':>10} | {'-':>10} | {'-':>8}")


if __name__ == "__main__":
    try:
        info = mlx_kans.native.metal_device_info()
        print(f"Device: {info['device_name']} | Unified Memory: {info['has_unified_memory']} | SIMD: {info['simd_width']}")
    except RuntimeError:
        print("Device: CPU (Metal unavailable)")
    run_suite(B=16, Din=128, Dout=128)
    run_suite(B=128, Din=256, Dout=256)
