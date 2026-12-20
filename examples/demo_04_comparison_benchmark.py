"""Demo 4: Честное сравнение mlx-KANs с похожими библиотеками на Apple Silicon.

Сравниваем на одной и той же машине и одинаковой задаче (B-Spline KAN, G=8, k=3):
  1. mlx-KANs (Metal GPU: кастомные Metal-кернелы + VJP)
  2. mlx-KANs (BakedLUT Metal fp32 / fp16: O(1) инференс)
  3. mlx-KANs (CPU / Accelerate AMX + NEON: инференс малых батчей)
  4. Naive pure-MLX B-Spline KAN (без кастомных Metal-кернелов)
  5. efficient-kan (PyTorch CPU и PyTorch MPS)
  6. pykan (оригинальная реализация Liu et al., PyTorch CPU и MPS)
  7. Базовый MLX MLP (ориентир скорости стандартного полносвязного слоя)

Замеры:
  - Прямой проход (Forward) на малом (B=16) и среднем (B=128) батчах, D=64->64.
  - Шаг обучения (Forward + Backward) на B=128, D=64->64.
  - Сквозное обучение 2-слойной сети [2, 16, 1] на 150 шагах Adam (время и итоговый MSE).

Запуск:
    python3 examples/demo_04_comparison_benchmark.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import torch
from mlx import nn

import mlx_kans
from mlx_kans import KAN, BSplineKANLayer

OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BG = "#0D1117"
PANEL = "#161B22"
GRID_CLR = "#2A3241"
TEXT = "#E6EDF3"
MUTED = "#8B949E"


def setup_dark_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": PANEL,
        "axes.edgecolor": GRID_CLR,
        "axes.labelcolor": TEXT,
        "text.color": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": GRID_CLR,
        "grid.alpha": 0.45,
        "font.family": "DejaVu Sans",
        "figure.dpi": 200,
    })


def naive_bspline_fwd(x, grid, w_spl, w_base, bias, k=3):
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
        num2 = g[:, :, deg + 1 :] - x3
        den2 = g[:, :, deg + 1 :] - g[:, :, 1:-deg]
        bases = (num1 / (den1 + 1e-12)) * bases[:, :, :-1] + (num2 / (den2 + 1e-12)) * bases[:, :, 1:]
    B, Din, K = bases.shape
    return mx.matmul(bases.reshape(B, Din * K), w_spl.reshape(Din * K, -1)) + mx.matmul(nn.silu(x), w_base) + bias


def bench_mlx(fn, warmup: int = 8, iters: int = 40) -> float:
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
        mx.eval(out)
    return (time.perf_counter() - t0) * 1000.0 / iters


def bench_cpu(fn, warmup: int = 8, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000.0 / iters


def bench_torch(fn, device: str, warmup: int = 8, iters: int = 40) -> float:
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)
    for _ in range(warmup):
        fn()
        sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
        sync()
    return (time.perf_counter() - t0) * 1000.0 / iters


def run_layer_benchmarks(Din: int = 64, Dout: int = 64, G: int = 8, k: int = 3) -> dict:
    from efficient_kan import KANLinear as EffKANLinear
    from kan import KAN as PyKAN

    results = {}

    for B in (16, 128):
        x_np = np.random.default_rng(42).standard_normal((B, Din)).astype(np.float32)
        x_mx = mx.array(x_np)
        x_mx16 = x_mx.astype(mx.float16)
        mx.eval(x_mx, x_mx16)

        # 1. mlx-KANs Metal
        bs = BSplineKANLayer(Din, Dout, grid_size=G, spline_order=k)
        mx.eval(bs.parameters())
        g_bs = mx.value_and_grad(
            lambda x_, w, wb, b, g=bs.grid: mlx_kans.kernels.bspline_kan(x_, g, w, wb, b, k=k).sum(),
            argnums=(0, 1, 2, 3),
        )
        t_fwd = bench_mlx(lambda m=bs, inp=x_mx: m(inp))
        t_fb = bench_mlx(lambda fn=g_bs, m=bs, inp=x_mx: fn(inp, m.w_spl, m.w_base, m.bias))

        # 2. mlx-KANs BakedLUT (fp32 & fp16)
        lut32 = bs.bake_lut(lut_size=256, x_range=(-3.0, 3.0), interp="linear", dtype=mx.float32)
        lut16 = bs.bake_lut(lut_size=256, x_range=(-3.0, 3.0), interp="linear", dtype=mx.float16)
        mx.eval(lut32.parameters(), lut16.parameters())
        t_lut32 = bench_mlx(lambda m=lut32, inp=x_mx: m(inp))
        t_lut16 = bench_mlx(lambda m=lut16, inp=x_mx16: m(inp))

        # 3. mlx-KANs CPU / AMX
        t_amx = bench_cpu(lambda m=bs, inp=x_np: m.forward_amx(inp))

        # 4. Naive pure-MLX B-Spline
        g_naive = mx.value_and_grad(
            lambda x_, w, wb, b, g=bs.grid: naive_bspline_fwd(x_, g, w, wb, b, k).sum(),
            argnums=(0, 1, 2, 3),
        )
        t_naive_fwd = bench_mlx(lambda m=bs, inp=x_mx: naive_bspline_fwd(inp, m.grid, m.w_spl, m.w_base, m.bias, k))
        t_naive_fb = bench_mlx(lambda fn=g_naive, m=bs, inp=x_mx: fn(inp, m.w_spl, m.w_base, m.bias))

        # 5. MLX Linear+SiLU (MLP baseline)
        mlp = nn.Linear(Din, Dout)
        mx.eval(mlp.parameters())
        g_mlp = nn.value_and_grad(mlp, lambda m, a: nn.silu(m(a)).sum())
        t_mlp_fwd = bench_mlx(lambda m=mlp, inp=x_mx: nn.silu(m(inp)))
        t_mlp_fb = bench_mlx(lambda fn=g_mlp, m=mlp, inp=x_mx: fn(m, inp))

        # 6. efficient-kan (CPU & MPS)
        torch_devs = ("cpu", "mps") if torch.backends.mps.is_available() else ("cpu",)
        eff_res = {}
        for dev in torch_devs:
            m_eff = EffKANLinear(Din, Dout, grid_size=G, spline_order=k).to(dev)
            xt = torch.from_numpy(x_np).to(dev)
            with torch.no_grad():
                tf = bench_torch(lambda m=m_eff, inp=xt: m(inp), dev)

            def eff_fb(m=m_eff, inp=xt):
                m.zero_grad(set_to_none=True)
                y = m(inp).sum()
                y.backward()

            tfb = bench_torch(eff_fb, dev)
            eff_res[dev] = (tf, tfb)

        # 7. pykan (CPU & MPS, symbolic_enabled=False для честного численного замера)
        pykan_res = {}
        for dev in torch_devs:
            print(f"    -> pykan ({dev.upper()}), B={B}...", flush=True)
            m_pk = PyKAN(
                width=[Din, Dout],
                grid=G,
                k=k,
                auto_save=False,
                symbolic_enabled=False,
                device=dev,
            )
            xt = torch.from_numpy(x_np).to(dev)
            iters_pk = 8 if B == 128 else 15
            with torch.no_grad():
                tf = bench_torch(lambda m=m_pk, inp=xt: m(inp), dev, warmup=2, iters=iters_pk)

            def pk_fb(m=m_pk, inp=xt):
                m.zero_grad(set_to_none=True)
                y = m(inp).sum()
                y.backward()

            tfb = bench_torch(pk_fb, dev, warmup=2, iters=iters_pk)
            pykan_res[dev] = (tf, tfb)

        row = {
            "mlx-KANs (Metal)": {"fwd_ms": t_fwd, "fb_ms": t_fb},
            "mlx-KANs (LUT fp32)": {"fwd_ms": t_lut32, "fb_ms": None},
            "mlx-KANs (LUT fp16)": {"fwd_ms": t_lut16, "fb_ms": None},
            "mlx-KANs (CPU AMX)": {"fwd_ms": t_amx, "fb_ms": None},
            "Naive pure-MLX": {"fwd_ms": t_naive_fwd, "fb_ms": t_naive_fb},
        }
        if "mps" in eff_res:
            row["efficient-kan (MPS)"] = {"fwd_ms": eff_res["mps"][0], "fb_ms": eff_res["mps"][1]}
        row["efficient-kan (CPU)"] = {"fwd_ms": eff_res["cpu"][0], "fb_ms": eff_res["cpu"][1]}
        if "mps" in pykan_res:
            row["pykan (MPS)"] = {"fwd_ms": pykan_res["mps"][0], "fb_ms": pykan_res["mps"][1]}
        row["pykan (CPU)"] = {"fwd_ms": pykan_res["cpu"][0], "fb_ms": pykan_res["cpu"][1]}
        row["MLX MLP (ref)"] = {"fwd_ms": t_mlp_fwd, "fb_ms": t_mlp_fb}
        results[f"B={B}"] = row
    return results


def run_e2e_training_comparison(steps: int = 150) -> list[dict]:
    """Сквозное обучение [2, 16, 1] (G=8, k=3) на 2D-функции f(x,y) = sin(pi*x) + 0.5*y^2."""
    from efficient_kan import KAN as EffKAN
    from kan import KAN as PyKAN

    rng = np.random.default_rng(42)
    x_np = rng.uniform(-1.0, 1.0, size=(256, 2)).astype(np.float32)
    y_np = (np.sin(np.pi * x_np[:, 0]) + 0.5 * (x_np[:, 1] ** 2))[:, None].astype(np.float32)

    e2e = []

    # 1. mlx-KANs (Metal)
    mx.random.seed(42)
    x_mx, y_mx = mx.array(x_np), mx.array(y_np)
    m_mlx = KAN([2, 16, 1], variant="bspline", grid_size=8, spline_order=3)
    opt_mlx = optim.Adam(learning_rate=2e-2)
    lg = nn.value_and_grad(m_mlx, lambda m, a, b: mx.mean((m(a) - b) ** 2))
    # прогрев компиляции Metal
    _, g0 = lg(m_mlx, x_mx, y_mx)
    mx.eval(g0)
    t0 = time.perf_counter()
    for _ in range(steps):
        loss, grads = lg(m_mlx, x_mx, y_mx)
        opt_mlx.update(m_mlx, grads)
        mx.eval(m_mlx.parameters(), opt_mlx.state)
    dt = time.perf_counter() - t0
    mse = float(mx.mean((m_mlx(x_mx) - y_mx) ** 2).item())
    e2e.append({"lib": "mlx-KANs (Metal)", "time_s": dt, "mse": mse})

    # 2. efficient-kan (CPU & MPS)
    has_mps = torch.backends.mps.is_available()
    eff_targets = [("mps", "efficient-kan (MPS)"), ("cpu", "efficient-kan (CPU)")] if has_mps else [("cpu", "efficient-kan (CPU)")]
    for dev, label in eff_targets:
        torch.manual_seed(42)
        xt = torch.from_numpy(x_np).to(dev)
        yt = torch.from_numpy(y_np).to(dev)
        m_eff = EffKAN([2, 16, 1], grid_size=8, spline_order=3).to(dev)
        opt_eff = torch.optim.Adam(m_eff.parameters(), lr=2e-2)
        sync = torch.mps.synchronize if dev == "mps" else (lambda: None)
        # прогрев
        m_eff(xt).sum().backward()
        opt_eff.zero_grad()
        sync()
        t0 = time.perf_counter()
        for _ in range(steps):
            opt_eff.zero_grad(set_to_none=True)
            loss = torch.mean((m_eff(xt) - yt) ** 2)
            loss.backward()
            opt_eff.step()
        sync()
        dt = time.perf_counter() - t0
        with torch.no_grad():
            mse = float(torch.mean((m_eff(xt) - yt) ** 2).item())
        e2e.append({"lib": label, "time_s": dt, "mse": mse})

    # 3. pykan (CPU & MPS, symbolic_enabled=False)
    pk_targets = [("cpu", "pykan (CPU)"), ("mps", "pykan (MPS)")] if has_mps else [("cpu", "pykan (CPU)")]
    for dev, label in pk_targets:
        torch.manual_seed(42)
        xt = torch.from_numpy(x_np).to(dev)
        yt = torch.from_numpy(y_np).to(dev)
        m_pk = PyKAN(width=[2, 16, 1], grid=8, k=3, auto_save=False, symbolic_enabled=False, device=dev)
        opt_pk = torch.optim.Adam(m_pk.parameters(), lr=2e-2)
        sync = torch.mps.synchronize if dev == "mps" else (lambda: None)
        m_pk(xt).sum().backward()
        opt_pk.zero_grad()
        sync()
        t0 = time.perf_counter()
        for _ in range(steps):
            opt_pk.zero_grad(set_to_none=True)
            loss = torch.mean((m_pk(xt) - yt) ** 2)
            loss.backward()
            opt_pk.step()
        sync()
        dt = time.perf_counter() - t0
        with torch.no_grad():
            mse = float(torch.mean((m_pk(xt) - yt) ** 2).item())
        e2e.append({"lib": label, "time_s": dt, "mse": mse})

    return e2e


def plot_comparison(layer_res: dict, e2e_res: list[dict], device_name: str) -> Path:
    setup_dark_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.8))
    fig.suptitle(
        f"Сравнение mlx-KANs с pykan, efficient-kan и Naive MLX на {device_name} (B-Spline G=8, k=3)",
        fontsize=14,
        fontweight="bold",
        color=TEXT,
        y=0.99,
    )

    # Panel 1: Forward B=128 (log scale)
    ax = axes[0]
    b128 = layer_res["B=128"]
    order_fwd = [
        k for k in [
            "mlx-KANs (LUT fp16)",
            "mlx-KANs (LUT fp32)",
            "mlx-KANs (Metal)",
            "mlx-KANs (CPU AMX)",
            "Naive pure-MLX",
            "efficient-kan (CPU)",
            "efficient-kan (MPS)",
            "pykan (CPU)",
            "pykan (MPS)",
        ] if k in b128
    ]
    vals_fwd = [b128[k]["fwd_ms"] for k in order_fwd]
    colors_fwd = [
        "#39D353" if k.startswith("mlx-KANs") else ("#58A6FF" if "Naive" in k else ("#FFA657" if "efficient" in k else "#FF7B72"))
        for k in order_fwd
    ]
    y_pos = np.arange(len(order_fwd))
    bars = ax.barh(y_pos, vals_fwd, color=colors_fwd, height=0.66, edgecolor=BG)
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(order_fwd, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Время прямого прохода (мс, лог. шкала ↓)")
    ax.set_title("1. Forward (B=128, 64→64)", fontsize=11, fontweight="bold", color="#3FB950")
    ax.grid(True, axis="x")
    ax.set_xlim(right=max(vals_fwd) * 3.8)
    for bar, v in zip(bars, vals_fwd):
        ax.text(v * 1.12, bar.get_y() + bar.get_height() / 2, f"{v:.3f} ms", va="center", fontsize=8.3, color=TEXT)

    # Panel 2: Forward + Backward B=128
    ax = axes[1]
    order_fb = [
        k for k in [
            "mlx-KANs (Metal)",
            "Naive pure-MLX",
            "efficient-kan (CPU)",
            "efficient-kan (MPS)",
            "pykan (CPU)",
            "pykan (MPS)",
        ] if k in b128
    ]
    vals_fb = [b128[k]["fb_ms"] for k in order_fb]
    colors_fb = [
        "#39D353" if k.startswith("mlx-KANs") else ("#58A6FF" if "Naive" in k else ("#FFA657" if "efficient" in k else "#FF7B72"))
        for k in order_fb
    ]
    y_pos2 = np.arange(len(order_fb))
    bars2 = ax.barh(y_pos2, vals_fb, color=colors_fb, height=0.6, edgecolor=BG)
    ax.set_xscale("log")
    ax.set_yticks(y_pos2)
    ax.set_yticklabels(order_fb, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Время Forward + Backward (мс, лог. шкала ↓)")
    ax.set_title("2. Шаг обучения F+B (B=128, 64→64)", fontsize=11, fontweight="bold", color="#58A6FF")
    ax.grid(True, axis="x")
    ax.set_xlim(right=max(vals_fb) * 4.5)
    base_fb = vals_fb[0]
    for bar, v in zip(bars2, vals_fb):
        spd = v / base_fb
        lbl = f"{v:.2f} ms" if spd <= 1.05 else f"{v:.2f} ms ({spd:.1f}× медл.)"
        ax.text(v * 1.12, bar.get_y() + bar.get_height() / 2, lbl, va="center", fontsize=8.2, color=TEXT)

    # Panel 3: End-to-End 150 steps training [2, 16, 1]
    ax = axes[2]
    e2e_sorted = sorted(e2e_res, key=lambda r: r["time_s"])
    labels_e2e = [r["lib"] for r in e2e_sorted]
    times_e2e = [r["time_s"] for r in e2e_sorted]
    colors_e2e = [
        "#39D353" if lbl.startswith("mlx-KANs") else ("#FFA657" if "efficient" in lbl else "#FF7B72")
        for lbl in labels_e2e
    ]
    y_pos3 = np.arange(len(labels_e2e))
    bars3 = ax.barh(y_pos3, times_e2e, color=colors_e2e, height=0.58, edgecolor=BG)
    ax.set_yticks(y_pos3)
    ax.set_yticklabels(labels_e2e, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Общее время обучения (сек ↓)")
    ax.set_title("3. Обучение [2→16→1], 150 шагов Adam", fontsize=11, fontweight="bold", color="#D2A8FF")
    ax.grid(True, axis="x")
    ax.set_xlim(right=max(times_e2e) * 1.55)
    for bar, r in zip(bars3, e2e_sorted):
        ax.text(
            r["time_s"] + max(times_e2e) * 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"{r['time_s']:.2f}s  (MSE {r['mse']:.1e})",
            va="center",
            fontsize=8.2,
            color=TEXT,
        )

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path = OUT_DIR / "demo_04_library_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    try:
        info = mlx_kans.native.metal_device_info()
        device_label = info["device_name"]
    except RuntimeError:
        device_label = "CPU (Metal unavailable)"
    print(f"mlx-KANs v{mlx_kans.__version__} | {device_label} | PyTorch {torch.__version__} (MPS={torch.backends.mps.is_available()})")

    print("\n[1/2] Замер слоёв (Din=64, Dout=64, G=8, k=3)...")
    layer_res = run_layer_benchmarks(Din=64, Dout=64, G=8, k=3)

    print("[2/2] Сквозное обучение [2, 16, 1] (150 шагов Adam, B=256)...")
    e2e_res = run_e2e_training_comparison(steps=150)

    try:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        for bkey in ("B=16", "B=128"):
            t = Table(title=f"Сравнение слоя B-Spline KAN (64→64, G=8, k=3, {bkey})")
            t.add_column("Библиотека / Бэкенд", style="bold cyan")
            t.add_column("Forward (ms)", justify="right", style="green")
            t.add_column("Fwd+Bwd (ms)", justify="right", style="yellow")
            t.add_column("Ускорение vs mlx-KANs (F+B)", justify="right")
            base_fb = layer_res[bkey]["mlx-KANs (Metal)"]["fb_ms"]
            for name, m in layer_res[bkey].items():
                fb_str = f"{m['fb_ms']:.3f}" if m["fb_ms"] is not None else "-"
                spd_str = f"{m['fb_ms'] / base_fb:.2f}× медл." if (m["fb_ms"] is not None and name != "mlx-KANs (Metal)") else ("1.00× (база)" if name == "mlx-KANs (Metal)" else "только инференс")
                t.add_row(name, f"{m['fwd_ms']:.3f}", fb_str, spd_str)
            console.print(t)

        t2 = Table(title="Сквозное обучение [2 → 16 → 1] (150 шагов Adam, B=256)")
        t2.add_column("Библиотека", style="bold cyan")
        t2.add_column("Время (с) ↓", justify="right", style="green")
        t2.add_column("Итоговый MSE ↓", justify="right", style="magenta")
        for r in sorted(e2e_res, key=lambda x: x["time_s"]):
            t2.add_row(r["lib"], f"{r['time_s']:.3f}", f"{r['mse']:.2e}")
        console.print(t2)
    except ImportError:
        print(json.dumps({"layer": layer_res, "e2e": e2e_res}, indent=2))

    json_path = OUT_DIR / "benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"device": device_label, "layer": layer_res, "e2e": e2e_res}, f, indent=2, ensure_ascii=False)

    plot_path = plot_comparison(layer_res, e2e_res, device_label)
    print(f"\nСохранены результаты:\n  - График: {plot_path}\n  - JSON  : {json_path}")


if __name__ == "__main__":
    main()
