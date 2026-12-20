"""Reproducible experiment suite for the mlx-KANs arXiv systems paper.

Runs five self-contained experiments on Apple Silicon and writes all measured
results to paper/results.json:
  1. Cross-framework BSplineKAN comparison (PyTorch MPS, PyTorch CPU, Naive MLX,
     mlx-KANs Metal GPU, and an MLX MLP reference).
  2. Multi-family Metal kernel speedups and fused WavKAN peak-memory ablation.
  3. CPU/Accelerate AMX vs. Metal GPU crossover sweep across batch size B and width D.
  4. BakedLUT accuracy-vs-latency ablation across table size L, interpolation mode,
     and precision (fp32 vs. fp16).
  5. Scientific function approximation on three Feynman / KAN benchmarks comparing
     BSplineKAN (with extend_grid), ChebyKAN, FastKAN, and MLP.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as mnn
import mlx.optimizers as mopt
import numpy as np
import torch
import torch.nn as tnn
import torch.nn.functional as F

import mlx_kans
from mlx_kans import KAN, BSplineKANLayer

OUT_JSON = Path(__file__).resolve().parent / "results.json"


# Helpers

def time_mlx(fn, warmup=10, iters=40):
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
        mx.eval(out)
    return (time.perf_counter() - t0) * 1000.0 / iters


class TorchEfficientKANLinear(tnn.Module):
    """Exact Cox-de Boor B-spline linear layer from Blealtan/efficient-kan."""

    def __init__(self, in_features: int, out_features: int, grid_size: int = 8, spline_order: int = 3):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        h = 2.0 / grid_size
        grid = (
            (torch.arange(-spline_order, grid_size + spline_order + 1) * h - 1.0)
            .expand(in_features, -1)
            .contiguous()
        )
        self.register_buffer("grid", grid)
        self.base_weight = tnn.Parameter(torch.randn(out_features, in_features) * 0.1)
        self.spline_weight = tnn.Parameter(torch.randn(out_features, in_features, grid_size + spline_order) * 0.1)

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        grid = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (
                (x - grid[:, :-(k + 1)]) / (grid[:, k:-1] - grid[:, :-(k + 1)]) * bases[:, :, :-1]
                + (grid[:, k + 1:] - x) / (grid[:, k + 1:] - grid[:, 1:-k]) * bases[:, :, 1:]
            )
        return bases.contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(F.silu(x), self.base_weight)
        spline_basis = self.b_splines(x).view(x.size(0), -1)
        spline_out = F.linear(spline_basis, self.spline_weight.view(self.out_features, -1))
        return base_out + spline_out


def naive_mlx_bspline(x, grid, base_w, spline_w, spline_order=3):
    x_e = x[:, :, None]
    bases = ((x_e >= grid[:, :-1]) & (x_e < grid[:, 1:])).astype(x.dtype)
    for k in range(1, spline_order + 1):
        left = (x_e - grid[:, :-(k + 1)]) / (grid[:, k:-1] - grid[:, :-(k + 1)]) * bases[:, :, :-1]
        right = (grid[:, k + 1:] - x_e) / (grid[:, k + 1:] - grid[:, 1:-k]) * bases[:, :, 1:]
        bases = left + right
    base_out = mnn.silu(x) @ base_w.T
    d_out = spline_w.shape[0]
    spline_out = bases.reshape(x.shape[0], -1) @ spline_w.reshape(d_out, -1).T
    return base_out + spline_out


# Experiment 1: Cross-framework comparison (B=128, D=256, G=8, k=3, fp32)

def exp1_cross_framework():
    B, D_IN, D_OUT, G, K = 128, 256, 256, 8, 3
    warmup, iters = 10, 40

    def bench_torch(device_str):
        dev = torch.device(device_str)
        layer = TorchEfficientKANLinear(D_IN, D_OUT, G, K).to(dev)
        x = torch.randn(B, D_IN, device=dev)
        sync = torch.mps.synchronize if device_str == "mps" else (lambda: None)

        with torch.no_grad():
            for _ in range(warmup):
                _ = layer(x); sync()
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = layer(x); sync()
            fwd_ms = (time.perf_counter() - t0) * 1000.0 / iters

        for _ in range(warmup):
            layer.zero_grad(set_to_none=True)
            layer(x).sum().backward(); sync()
        t0 = time.perf_counter()
        for _ in range(iters):
            layer.zero_grad(set_to_none=True)
            layer(x).sum().backward(); sync()
        fb_ms = (time.perf_counter() - t0) * 1000.0 / iters
        return round(fwd_ms, 3), round(fb_ms, 3)

    pt_mps_f, pt_mps_fb = bench_torch("mps")
    pt_cpu_f, pt_cpu_fb = bench_torch("cpu")

    # Naive MLX (mlx-kan style)
    h = 2.0 / G
    g1 = mx.arange(-K, G + K + 1, dtype=mx.float32) * h - 1.0
    grid = mx.broadcast_to(g1[None, :], (D_IN, G + 2 * K + 1))
    base_w = mx.random.normal((D_OUT, D_IN)) * 0.1
    spline_w = mx.random.normal((D_OUT, D_IN, G + K)) * 0.1
    x = mx.random.normal((B, D_IN))
    mx.eval(grid, base_w, spline_w, x)

    nmlx_f = round(time_mlx(lambda: naive_mlx_bspline(x, grid, base_w, spline_w, K), warmup, iters), 3)
    vg_naive = mx.value_and_grad(lambda bw, sw: mx.sum(naive_mlx_bspline(x, grid, bw, sw, K)), argnums=(0, 1))
    nmlx_fb = round(time_mlx(lambda: vg_naive(base_w, spline_w), warmup, iters), 3)

    # mlx-KANs Metal GPU
    layer = BSplineKANLayer(D_IN, D_OUT, grid_size=G, spline_order=K)
    mx.eval(layer.parameters())
    ours_f = round(time_mlx(lambda: layer(x), warmup, iters), 3)
    vg_ours = mnn.value_and_grad(layer, lambda m, inp: mx.sum(m(inp)))
    ours_fb = round(time_mlx(lambda: vg_ours(layer, x), warmup, iters), 3)

    # MLX MLP reference (single Linear + SiLU, same D_IN -> D_OUT)
    mlp = mnn.Linear(D_IN, D_OUT)
    mx.eval(mlp.parameters())
    mlp_f = round(time_mlx(lambda: mnn.silu(mlp(x)), warmup, iters), 3)
    vg_mlp = mnn.value_and_grad(mlp, lambda m, inp: mx.sum(mnn.silu(m(inp))))
    mlp_fb = round(time_mlx(lambda: vg_mlp(mlp, x), warmup, iters), 3)

    return {
        "config": {"B": B, "D_in": D_IN, "D_out": D_OUT, "G": G, "k": K, "dtype": "fp32"},
        "pytorch_mps": {"fwd_ms": pt_mps_f, "fb_ms": pt_mps_fb},
        "pytorch_cpu": {"fwd_ms": pt_cpu_f, "fb_ms": pt_cpu_fb},
        "naive_mlx": {"fwd_ms": nmlx_f, "fb_ms": nmlx_fb},
        "mlx_kans_metal": {"fwd_ms": ours_f, "fb_ms": ours_fb},
        "mlx_mlp_ref": {"fwd_ms": mlp_f, "fb_ms": mlp_fb},
    }


# Experiment 2: Fused WavKAN memory & latency ablation

def exp2_wavkan_memory_ablation():
    B, D_IN, D_OUT = 128, 256, 256
    x = mx.random.normal((B, D_IN))
    w = mx.random.normal((D_OUT, D_IN)) * 0.1
    mu = mx.zeros((D_OUT, D_IN))
    s = mx.ones((D_OUT, D_IN))
    mx.eval(x, w, mu, s)

    def naive_wav(inp, ww, mm, ss):
        # Materializes (B, D_out, D_in) = 32 MB intermediate tensor in fp32
        u = (inp[:, None, :] - mm[None, :, :]) / (ss[None, :, :] + 1e-6)
        u2 = u * u
        psi = (1.0 - u2) * mx.exp(-0.5 * u2)
        return mx.sum(psi * ww[None, :, :], axis=-1)

    mx.reset_peak_memory()
    y_n = naive_wav(x, w, mu, s)
    mx.eval(y_n)
    naive_fwd_peak_mb = mx.get_peak_memory() / (1024 ** 2)

    vg_n = mx.value_and_grad(lambda ww, mm, ss: mx.sum(naive_wav(x, ww, mm, ss)), argnums=(0, 1, 2))
    mx.reset_peak_memory()
    l_n, g_n = vg_n(w, mu, s)
    mx.eval(l_n, g_n)
    naive_fb_peak_mb = mx.get_peak_memory() / (1024 ** 2)
    naive_f_ms = time_mlx(lambda: naive_wav(x, w, mu, s), 5, 20)
    naive_fb_ms = time_mlx(lambda: vg_n(w, mu, s), 5, 20)

    wav = mlx_kans.WavKANLayer(D_IN, D_OUT, wavelet="mexican_hat")
    mx.eval(wav.parameters())
    mx.reset_peak_memory()
    y_f = wav(x)
    mx.eval(y_f)
    fused_fwd_peak_mb = mx.get_peak_memory() / (1024 ** 2)

    vg_f = mnn.value_and_grad(wav, lambda m, inp: mx.sum(m(inp)))
    mx.reset_peak_memory()
    l_f, g_f = vg_f(wav, x)
    mx.eval(l_f, g_f)
    fused_fb_peak_mb = mx.get_peak_memory() / (1024 ** 2)
    fused_f_ms = time_mlx(lambda: wav(x), 10, 40)
    fused_fb_ms = time_mlx(lambda: vg_f(wav, x), 10, 40)

    return {
        "naive": {
            "fwd_ms": round(naive_f_ms, 3),
            "fb_ms": round(naive_fb_ms, 3),
            "fwd_peak_mb": round(naive_fwd_peak_mb, 2),
            "fb_peak_mb": round(naive_fb_peak_mb, 2),
        },
        "fused_metal": {
            "fwd_ms": round(fused_f_ms, 3),
            "fb_ms": round(fused_fb_ms, 3),
            "fwd_peak_mb": round(fused_fwd_peak_mb, 2),
            "fb_peak_mb": round(fused_fb_peak_mb, 2),
        },
    }


# Experiment 3: CPU/AMX vs Metal GPU crossover sweep (B x D)

def exp3_amx_crossover():
    batches = [1, 2, 4, 8, 16, 32, 64, 128]
    widths = [64, 128, 256]
    grid = {}
    for D in widths:
        layer = BSplineKANLayer(D, D, grid_size=8, spline_order=3)
        mx.eval(layer.parameters())
        grid[str(D)] = {}
        for B in batches:
            x = mx.random.normal((B, D))
            mx.eval(x)
            t_metal = time_mlx(lambda m=layer, inp=x: m(inp), warmup=10, iters=40)
            t_amx = time_mlx(lambda m=layer, inp=x: m.forward_amx(inp), warmup=10, iters=40)
            grid[str(D)][str(B)] = {
                "metal_ms": round(t_metal, 3),
                "amx_ms": round(t_amx, 3),
                "speedup": round(t_metal / t_amx, 2),
            }
    return {"batches": batches, "widths": widths, "grid": grid}


# Experiment 4: BakedLUT size, interpolation & precision trade-off

def exp4_lut_ablation():
    mx.random.seed(42)
    rng = np.random.default_rng(42)
    x_tr = mx.array(rng.uniform(-1.0, 1.0, size=(256, 2)).astype(np.float32))
    y_tr = mx.sin(np.pi * x_tr[:, 0:1]) + 0.5 * (x_tr[:, 1:2] ** 2)
    x_ev = mx.array(rng.uniform(-0.95, 0.95, size=(512, 2)).astype(np.float32))

    model = KAN([2, 8, 1], variant="bspline", grid_size=8, spline_order=3)
    opt = mopt.AdamW(learning_rate=2e-2)
    lg = mnn.value_and_grad(model, lambda m, a, b: mx.mean((m(a) - b) ** 2))
    for _ in range(200):
        _, g = lg(model, x_tr, y_tr)
        opt.update(model, g)
        mx.eval(model.parameters(), opt.state)
    y_exact = np.array(model(x_ev))

    # Separate layer for latency benchmark (B=128, D=256)
    bench_layer = BSplineKANLayer(256, 256, grid_size=8, spline_order=3)
    x_bench = mx.random.normal((128, 256))
    mx.eval(bench_layer.parameters(), x_bench)
    exact_ms = round(time_mlx(lambda: bench_layer(x_bench), 10, 40), 3)

    rows = []
    for L in [32, 64, 128, 256, 512]:
        for interp in ["linear", "cubic"]:
            for dt_name, dt in [("fp32", mx.float32), ("fp16", mx.float16)]:
                baked = model.compile_for_inference(lut_size=L, calibration_x=x_tr, interp=interp, dtype=dt)
                y_lut = np.array(baked(x_ev).astype(mx.float32))
                diff = np.abs(y_exact - y_lut)
                max_err = float(np.max(diff))
                rmse = float(np.sqrt(np.mean(diff ** 2)))

                lut_b = bench_layer.bake_lut(lut_size=L, x_range=(-3.0, 3.0), interp=interp, dtype=dt)
                mx.eval(lut_b.parameters())
                x_b = x_bench.astype(dt)
                mx.eval(x_b)
                lat_ms = round(time_mlx(lambda m=lut_b, inp=x_b: m(inp), 10, 40), 3)
                rows.append({
                    "L": L,
                    "interp": interp,
                    "dtype": dt_name,
                    "max_err": round(max_err, 6),
                    "rmse": round(rmse, 6),
                    "latency_ms": lat_ms,
                })
    return {"exact_bspline_ms": exact_ms, "rows": rows}


# Experiment 5: Scientific function approximation (Feynman benchmarks)

class SimpleMLP(mnn.Module):
    def __init__(self, in_d, hidden_d, out_d):
        super().__init__()
        self.l1 = mnn.Linear(in_d, hidden_d)
        self.l2 = mnn.Linear(hidden_d, hidden_d)
        self.l3 = mnn.Linear(hidden_d, out_d)

    def __call__(self, x):
        return self.l3(mnn.silu(self.l2(mnn.silu(self.l1(x)))))


def count_params(model) -> int:
    def _cnt(tree):
        if isinstance(tree, mx.array):
            return tree.size
        if isinstance(tree, dict):
            return sum(_cnt(v) for v in tree.values())
        if isinstance(tree, list):
            return sum(_cnt(v) for v in tree)
        return 0
    return _cnt(model.trainable_parameters())


def exp5_feynman_benchmarks():
    rng = np.random.default_rng(123)

    def make_dataset(name):
        if name == "rel_vel":
            # Feynman I.15.3x: f(u, v) = (u + v) / (1 + u*v)
            x = rng.uniform(-0.85, 0.85, size=(1200, 2)).astype(np.float32)
            y = ((x[:, 0] + x[:, 1]) / (1.0 + x[:, 0] * x[:, 1]))[:, None].astype(np.float32)
        elif name == "wave_interf":
            # Feynman I.29.16: f(a, b, th) = sqrt(a^2 + b^2 + 2ab cos(pi*th))
            a = rng.uniform(0.5, 1.5, size=(1200, 1)).astype(np.float32)
            b = rng.uniform(0.5, 1.5, size=(1200, 1)).astype(np.float32)
            th = rng.uniform(-1.0, 1.0, size=(1200, 1)).astype(np.float32)
            x = np.concatenate([a, b, th], axis=1)
            y = np.sqrt(np.maximum(1e-6, a**2 + b**2 + 2 * a * b * np.cos(np.pi * th))).astype(np.float32)
        else:
            # Classic 2D KAN benchmark: sin(pi*x1) + 0.5*x2^2
            x = rng.uniform(-1.0, 1.0, size=(1200, 2)).astype(np.float32)
            y = (np.sin(np.pi * x[:, 0]) + 0.5 * x[:, 1] ** 2)[:, None].astype(np.float32)
        return (
            mx.array(x[:800]), mx.array(y[:800]),
            mx.array(x[800:]), mx.array(y[800:]),
            x.shape[1],
        )

    results = {}
    for ds_name in ["sin_quad", "rel_vel", "wave_interf"]:
        x_tr, y_tr, x_te, y_te, in_d = make_dataset(ds_name)
        results[ds_name] = {}

        configs = [
            ("BSplineKAN_ext", lambda d=in_d: KAN([d, 8, 1], variant="bspline", grid_size=4, spline_order=3)),
            ("ChebyKAN",       lambda d=in_d: KAN([d, 8, 1], variant="cheby1", degree=6)),
            ("FastKAN",        lambda d=in_d: KAN([d, 8, 1], variant="fast", num_grids=8)),
            ("MLP",            lambda d=in_d: SimpleMLP(d, 32, 1)),
        ]
        for mname, ctor in configs:
            mx.random.seed(42)
            model = ctor()
            mx.eval(model.parameters())
            n_params = count_params(model)
            opt = mopt.AdamW(learning_rate=2e-2)
            lg = mnn.value_and_grad(model, lambda m, a, b: mx.mean((m(a) - b) ** 2))

            t0 = time.perf_counter()
            if mname == "BSplineKAN_ext":
                for _ in range(150):
                    _, g = lg(model, x_tr, y_tr)
                    opt.update(model, g)
                    mx.eval(model.parameters(), opt.state)
                model.extend_grid(new_grid_size=10, x=x_tr)
                n_params = count_params(model)
                opt2 = mopt.AdamW(learning_rate=5e-3)
                for _ in range(150):
                    _, g = lg(model, x_tr, y_tr)
                    opt2.update(model, g)
                    mx.eval(model.parameters(), opt2.state)
            else:
                for step in range(300):
                    if step == 150:
                        opt = mopt.AdamW(learning_rate=5e-3)
                    _, g = lg(model, x_tr, y_tr)
                    opt.update(model, g)
                    mx.eval(model.parameters(), opt.state)
            elapsed_s = time.perf_counter() - t0
            pred = model(x_te)
            mx.eval(pred)
            test_rmse = float(np.sqrt(np.mean((np.array(pred) - np.array(y_te)) ** 2)))
            results[ds_name][mname] = {
                "params": n_params,
                "test_rmse": round(test_rmse, 6),
                "train_s": round(elapsed_s, 3),
            }
    return results


def main():
    info = {
        "machine": platform.machine(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mlx_kans": getattr(mlx_kans, "__version__", "0.1.x"),
    }
    print("Running Exp 1: Cross-framework comparison...")
    e1 = exp1_cross_framework()
    print("Running Exp 2: Fused WavKAN memory ablation...")
    e2 = exp2_wavkan_memory_ablation()
    print("Running Exp 3: CPU/AMX vs Metal crossover sweep...")
    e3 = exp3_amx_crossover()
    print("Running Exp 4: BakedLUT ablation...")
    e4 = exp4_lut_ablation()
    print("Running Exp 5: Feynman scientific benchmarks...")
    e5 = exp5_feynman_benchmarks()

    out = {"env": info, "exp1": e1, "exp2": e2, "exp3": e3, "exp4": e4, "exp5": e5}
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved all measured results to {OUT_JSON}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
