"""Demo 2: Адаптация сетки (Coarse-to-Fine), символьный подбор и 3 бэкенда инференса.

Показывает уникальные возможности mlx-KANs:
1. Поэтапное уточнение B-сплайн сетки G=4 -> G=8 -> G=16 с сохранением функции
   через нативный C fp64 Cholesky-солвер (extend_grid).
2. Быстрый символьный подбор формул для выученных рёбер на C (suggest_symbolic).
3. Запекание обученной сети в O(1) BakedLUT (linear & cubic Catmull-Rom) и
   сравнение точности на 2D-поверхности.
4. Замер задержки инференса Metal GPU vs BakedLUT (Metal) vs CPU/Accelerate (AMX+NEON)
   для батчей B = 1 .. 128 (точка перехода CPU/AMX -> GPU).

Запуск:
    python3 examples/demo_02_symbolic_and_grid.py
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn

import mlx_kans
from mlx_kans import KAN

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


def f_surface(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Классический 2D-бенчмарк в стиле KAN: f(x, y) = exp(0.6*sin(pi*x) + 0.4*y^2)."""
    return np.exp(0.6 * np.sin(np.pi * x) + 0.4 * (y ** 2)).astype(np.float32)


def bench_ms(fn, is_mlx: bool = True, warmup: int = 12, iters: int = 80) -> float:
    for _ in range(warmup):
        out = fn()
        if is_mlx:
            mx.eval(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
        if is_mlx:
            mx.eval(out)
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> None:
    setup_dark_style()
    try:
        info = mlx_kans.native.metal_device_info()
        device_label = info["device_name"]
    except RuntimeError:
        device_label = "CPU (Metal unavailable)"
    print(f"mlx-KANs v{mlx_kans.__version__} | {device_label}")

    mx.random.seed(42)
    rng = np.random.default_rng(42)
    x_np = rng.uniform(-1.0, 1.0, size=(512, 2)).astype(np.float32)
    y_np = f_surface(x_np[:, 0], x_np[:, 1])[:, None]
    x, y = mx.array(x_np), mx.array(y_np)

    # 1. Поэтапное обучение Coarse-to-Fine: G=4 -> G=8 -> G=16
    model = KAN([2, 8, 1], variant="bspline", grid_size=4, spline_order=3)

    def loss_fn(m, a, b):
        return mx.mean((m(a) - b) ** 2) + 5e-5 * m.regularization_loss()

    lg = nn.value_and_grad(model, loss_fn)
    stages = [(4, 150, 2.0e-2), (8, 150, 8.0e-3), (16, 150, 3.0e-3)]
    mse_hist: list[float] = []
    stage_marks: list[tuple[int, int]] = []

    for idx, (g_size, steps, lr) in enumerate(stages):
        if idx > 0:
            stage_marks.append((len(mse_hist), g_size))
            model.extend_grid(new_grid_size=g_size, x=x)
        opt = optim.AdamW(learning_rate=lr)
        for _ in range(steps):
            _, grads = lg(model, x, y)
            opt.update(model, grads)
            mx.eval(model.parameters(), opt.state)
            mse_hist.append(float(mx.mean((model(x) - y) ** 2).item()))
        print(f"  Stage G={g_size:2d} -> MSE = {mse_hist[-1]:.2e}")

    # 2. Символьный подбор на C для самых важных рёбер 1-го слоя
    scores, _ = model.layers[0].edge_scores(x)
    top_edges = sorted(
        [(float(scores[j, i]), i, j) for i in range(2) for j in range(8)],
        reverse=True,
    )[:4]
    print("\nТоп-4 наиболее значимых рёбер (1-й слой, C suggest_symbolic):")
    for sc, i, j in top_edges:
        fit = model.layers[0].suggest_symbolic(i, j, x_range=(-1.0, 1.0), top_k=1)[0]
        print(f"  edge ({i} -> {j}) | score={sc:.3f} | best={fit['name']:<10s} | R²={fit['r2']:.4f}")

    # 3. Компиляция в BakedLUT (cubic & linear) и сравнение на 2D-сетке
    baked_cubic = model.compile_for_inference(lut_size=256, calibration_x=x, interp="cubic")
    baked_linear = model.compile_for_inference(lut_size=256, calibration_x=x, interp="linear")

    gx = np.linspace(-1.0, 1.0, 90, dtype=np.float32)
    gy = np.linspace(-1.0, 1.0, 90, dtype=np.float32)
    XX, YY = np.meshgrid(gx, gy)
    grid_pts = np.stack([XX.ravel(), YY.ravel()], axis=-1)
    Z_true = f_surface(XX, YY)

    Z_kan = np.asarray(model(mx.array(grid_pts))).reshape(XX.shape)
    Z_lut_c = np.asarray(baked_cubic(mx.array(grid_pts))).reshape(XX.shape)
    Z_lut_l = np.asarray(baked_linear(mx.array(grid_pts))).reshape(XX.shape)
    Z_amx = model.forward_amx(grid_pts).reshape(XX.shape)

    err_kan = np.abs(Z_kan - Z_true)
    err_lut_c = np.abs(Z_lut_c - Z_kan)
    err_lut_l = np.abs(Z_lut_l - Z_kan)
    err_amx = np.abs(Z_amx - Z_kan)

    print("\nТочность инференса на 2D-сетке (8100 точек):")
    print(f"  Exact Metal KAN vs Truth  : max |err| = {err_kan.max():.5f}, mean = {err_kan.mean():.5f}")
    print(f"  BakedLUT (cubic) vs Exact : max |err| = {err_lut_c.max():.6f}, mean = {err_lut_c.mean():.6f}")
    print(f"  BakedLUT (linear) vs Exact: max |err| = {err_lut_l.max():.6f}, mean = {err_lut_l.mean():.6f}")
    print(f"  CPU/AMX vs Exact Metal    : max |err| = {err_amx.max():.7f}")

    # 4. Замер задержки инференса для сети [64 -> 128 -> 64] по батчам B = 1..128
    bench_model = KAN([64, 128, 64], variant="bspline", grid_size=8, spline_order=3)
    calib = mx.random.normal((64, 64))
    mx.eval(bench_model.parameters(), calib)
    bench_lut = bench_model.compile_for_inference(lut_size=256, calibration_x=calib, interp="linear")
    bench_lut_amx = bench_model.compile_for_inference(
        lut_size=256, calibration_x=calib, interp="linear", backend="amx"
    )

    batches = [1, 2, 4, 8, 16, 32, 64, 128]
    t_metal, t_amx, t_lut_metal, t_lut_neon = [], [], [], []
    for b in batches:
        xb_mx = mx.random.normal((b, 64))
        mx.eval(xb_mx)
        xb_np = np.ascontiguousarray(np.asarray(xb_mx, dtype=np.float32))
        t_metal.append(bench_ms(lambda inp=xb_mx: bench_model(inp), is_mlx=True))
        t_lut_metal.append(bench_ms(lambda inp=xb_mx: bench_lut(inp), is_mlx=True))
        t_amx.append(bench_ms(lambda inp=xb_np: bench_model.forward_amx(inp), is_mlx=False))
        t_lut_neon.append(bench_ms(lambda inp=xb_np: bench_lut_amx.forward_amx(inp), is_mlx=False))

    print("\nЗадержка инференса KAN [64 -> 128 -> 64] (мс):")
    print(f"{'Batch':>6} | {'Metal GPU':>10} | {'LUT Metal':>10} | {'CPU AMX':>10} | {'LUT NEON':>10}")
    print("-" * 58)
    for b, tm, tlm, ta, tln in zip(batches, t_metal, t_lut_metal, t_amx, t_lut_neon):
        print(f"{b:6d} | {tm:8.3f}ms | {tlm:8.3f}ms | {ta:8.3f}ms | {tln:8.3f}ms")

    # 5. Красивая 4-панельная фигура
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.6))
    fig.suptitle(
        "mlx-KANs: Coarse-to-Fine сетка, BakedLUT (O(1)) и выбор бэкенда (Metal vs AMX/NEON)",
        fontsize=14.5,
        fontweight="bold",
        color=TEXT,
        y=0.97,
    )

    # (a) Кривая обучения с extend_grid
    ax = axes[0, 0]
    ax.semilogy(mse_hist, color="#58A6FF", lw=2.2, label="MSE обучения")
    for step_x, g_new in stage_marks:
        ax.axvline(step_x, color="#FFA657", ls="--", lw=1.5, alpha=0.9)
        ax.text(
            step_x + 4,
            max(mse_hist) * 0.35,
            f"extend_grid\n→ G={g_new}",
            color="#FFA657",
            fontsize=8.8,
            fontweight="bold",
        )
    ax.set_title("1. Поэтапное уточнение сетки (C fp64 Cholesky)", fontsize=11, fontweight="bold", color="#58A6FF")
    ax.set_xlabel("Шаг AdamW")
    ax.set_ylabel("MSE (лог. шкала)")
    ax.grid(True)
    ax.legend(facecolor=BG, edgecolor=GRID_CLR)

    # (b) Предсказанная 2D поверхность
    ax = axes[0, 1]
    im = ax.contourf(XX, YY, Z_kan, levels=28, cmap="viridis")
    ax.contour(XX, YY, Z_true, levels=10, colors="white", linewidths=0.6, alpha=0.45)
    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.tick_params(colors=MUTED)
    ax.set_title("2. Восстановленная поверхность f(x, y) = exp(0.6 sin πx + 0.4 y²)", fontsize=10.5, fontweight="bold", color="#3FB950")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    # (c) Карта расхождения BakedLUT (cubic) vs Exact KAN
    ax = axes[1, 0]
    im2 = ax.imshow(
        err_lut_c,
        extent=[-1, 1, -1, 1],
        origin="lower",
        cmap="magma",
        aspect="auto",
    )
    cbar2 = fig.colorbar(im2, ax=ax)
    cbar2.set_label("|BakedLUT_cubic - Exact KAN|", color=TEXT)
    cbar2.ax.tick_params(colors=MUTED)
    ax.set_title(
        f"3. Погрешность запекания BakedLUT (cubic, L=256)\nmax |Δ| = {err_lut_c.max():.2e}, mean = {err_lut_c.mean():.2e}",
        fontsize=10.5,
        fontweight="bold",
        color="#D2A8FF",
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    # (d) Задержка инференса по батчам: Metal vs AMX vs LUT
    ax = axes[1, 1]
    ax.plot(batches, t_metal, "o-", color="#58A6FF", lw=2.2, label="Metal GPU (BSpline)")
    ax.plot(batches, t_lut_metal, "s-", color="#D2A8FF", lw=2.2, label="BakedLUT (Metal)")
    ax.plot(batches, t_amx, "^-", color="#3FB950", lw=2.2, label="CPU / AMX (BSpline)")
    ax.plot(batches, t_lut_neon, "d-", color="#FFA657", lw=2.2, label="BakedLUT (CPU NEON)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(batches)
    ax.set_xticklabels([str(b) for b in batches])
    ax.set_title("4. Задержка инференса KAN [64→128→64] по размеру батча", fontsize=10.5, fontweight="bold", color="#FFA657")
    ax.set_xlabel("Размер батча B")
    ax.set_ylabel("Время прямого прохода (мс, меньше лучше)")
    ax.grid(True)
    ax.legend(facecolor=BG, edgecolor=GRID_CLR, fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = OUT_DIR / "demo_02_coarse_to_fine_lut.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nСохранён график: {out_path}")


if __name__ == "__main__":
    main()
