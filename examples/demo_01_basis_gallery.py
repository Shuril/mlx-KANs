"""Demo 1: Галерея базисных семейств mlx-KANs и визуализация выученных рёбер.

Показывает:
1. Как 9 разных семейств KAN (B-Spline, FastKAN/RBF, FasterKAN/RSWAF, ReLU-KAN,
   Chebyshev, Legendre, Fourier, WavKAN, GR-KAN/Rational) аппроксимируют
   сложную многочастотную нелинейную функцию.
2. Как выглядят реальные одномерные функции активации phi_{i,j}(x) на рёбрах
   обученной B-Spline KAN сети, главное отличие KAN от MLP.

Запуск:
    python3 examples/demo_01_basis_gallery.py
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
from mlx.utils import tree_flatten

import mlx_kans
from mlx_kans import KAN

OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Единая тёмная палитра для всех графиков
BG = "#0D1117"
PANEL = "#161B22"
GRID_CLR = "#2A3241"
TEXT = "#E6EDF3"
MUTED = "#8B949E"
ACCENTS = [
    "#58A6FF",  # blue
    "#3FB950",  # green
    "#F78166",  # coral
    "#D2A8FF",  # violet
    "#FFA657",  # amber
    "#39D353",  # emerald
    "#79C0FF",  # sky
    "#FF7B72",  # red-pink
    "#E3B341",  # gold
]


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


def count_params(model: nn.Module) -> int:
    return sum(v.size for _, v in tree_flatten(model.trainable_parameters()))


def target_fn(x: np.ndarray) -> np.ndarray:
    """Сложная многочастотная 1D-функция с локальным пиком и квадратичным трендом."""
    return (
        np.sin(2.5 * np.pi * x) * np.exp(-0.6 * x * x)
        + 0.45 * np.cos(6.0 * np.pi * x) * np.exp(-3.0 * (x - 0.25) ** 2)
        + 0.35 * (x ** 2)
    ).astype(np.float32)


def train_variant(
    name: str,
    variant: str,
    kwargs: dict,
    x_train: mx.array,
    y_train: mx.array,
    x_eval: mx.array,
    steps: int = 350,
    lr: float = 1.5e-2,
) -> dict:
    mx.random.seed(42)
    widths = [1, 12, 1]
    if variant == "rational":
        # Ширина 16 кратна num_groups=4
        model = nn.Sequential(
            mlx_kans.FastKANLayer(1, 16, num_grids=8),
            mlx_kans.GRKANLayer(16, 16, num_groups=4),
            mlx_kans.FastKANLayer(16, 1, num_grids=8),
        )
    else:
        model = KAN(widths, variant=variant, **kwargs)

    opt = optim.AdamW(learning_rate=lr)

    def loss_fn(m, a, b):
        pred = m(a)
        reg = m.regularization_loss() if hasattr(m, "regularization_loss") else mx.array(0.0)
        return mx.mean((pred - b) ** 2) + 5e-5 * reg

    lg = nn.value_and_grad(model, loss_fn)
    t0 = time.perf_counter()
    losses = []
    for _ in range(steps):
        loss, grads = lg(model, x_train, y_train)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
        losses.append(float(loss.item()))
    dt = time.perf_counter() - t0

    pred = model(x_eval)
    mx.eval(pred)
    pred_np = np.asarray(pred).reshape(-1)
    y_true = target_fn(np.asarray(x_eval).reshape(-1))
    mse = float(np.mean((pred_np - y_true) ** 2))
    mae = float(np.mean(np.abs(pred_np - y_true)))

    return {
        "name": name,
        "variant": variant,
        "model": model,
        "pred": pred_np,
        "mse": mse,
        "mae": mae,
        "params": count_params(model),
        "time_s": dt,
        "losses": losses,
    }


def plot_basis_gallery(x_eval_np: np.ndarray, y_true_np: np.ndarray, results: list[dict]) -> Path:
    setup_dark_style()
    fig, axes = plt.subplots(3, 3, figsize=(14.5, 10.5), sharex=True, sharey=True)
    fig.suptitle(
        "mlx-KANs: Галерея 9 семейств базисных функций на сложной 1D-функции",
        fontsize=15,
        fontweight="bold",
        color=TEXT,
        y=0.97,
    )

    for idx, (ax, res) in enumerate(zip(axes.flat, results)):
        color = ACCENTS[idx % len(ACCENTS)]
        ax.plot(x_eval_np, y_true_np, color="#6E7681", lw=2.2, ls="--", label="Истинная f(x)", zorder=2)
        ax.plot(x_eval_np, res["pred"], color=color, lw=2.3, label=res["name"], zorder=3)
        ax.fill_between(x_eval_np, y_true_np, res["pred"], color=color, alpha=0.14, zorder=1)
        ax.grid(True)
        ax.set_title(res["name"], fontsize=11, fontweight="bold", color=color, pad=8)
        badge = f"MSE: {res['mse']:.2e}\nParams: {res['params']} | {res['time_s']:.2f}s"
        ax.text(
            0.03,
            0.94,
            badge,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            family="monospace",
            color=TEXT,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": BG, "edgecolor": color, "alpha": 0.88, "lw": 0.9},
        )
        if idx >= 6:
            ax.set_xlabel("x")
        if idx % 3 == 0:
            ax.set_ylabel("f(x)")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = OUT_DIR / "demo_01_basis_gallery.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_learned_edges() -> Path:
    """Обучает компактную KAN [2, 4, 1] на f(x, y) = sin(pi*x) + 0.5*y^2 и рисует рёбра phi_{i,j}(x)."""
    setup_dark_style()
    mx.random.seed(7)
    rng = np.random.default_rng(7)
    x_np = rng.uniform(-1.0, 1.0, size=(384, 2)).astype(np.float32)
    y_np = (np.sin(np.pi * x_np[:, 0]) + 0.5 * (x_np[:, 1] ** 2))[:, None].astype(np.float32)
    x, y = mx.array(x_np), mx.array(y_np)

    model = KAN([2, 4, 1], variant="bspline", grid_size=6, spline_order=3)
    opt = optim.AdamW(learning_rate=2.5e-2)
    lg = nn.value_and_grad(
        model,
        lambda m, a, b: mx.mean((m(a) - b) ** 2) + 2e-4 * m.regularization_loss(l1_weight=1.0, entropy_weight=0.1),
    )
    for _ in range(260):
        _, grads = lg(model, x, y)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)

    t = np.linspace(-1.0, 1.0, 200, dtype=np.float32)
    # eval_edge_grid возвращает [in_features, T, out_features]
    edges_l0 = np.asarray(model.layers[0].eval_edge_grid(t))
    scores_l0, _ = model.layers[0].edge_scores(x)

    fig, axes = plt.subplots(2, 4, figsize=(14, 5.8), sharex=True)
    fig.suptitle(
        "Выученные одномерные функции активации φᵢ,ⱼ(x) на рёбрах 1-го слоя KAN [2 → 4 → 1]\n"
        "Целевая функция: f(x₀, x₁) = sin(πx₀) + 0.5·x₁²",
        fontsize=13.5,
        fontweight="bold",
        color=TEXT,
        y=0.99,
    )

    in_labels = ["Вход x₀ (sin πx₀)", "Вход x₁ (0.5 x₁²)"]
    row_colors = ["#58A6FF", "#3FB950"]

    for i in range(2):
        for j in range(4):
            ax = axes[i, j]
            phi = edges_l0[i, :, j]
            sym = model.layers[0].suggest_symbolic(i, j, x_range=(-1.0, 1.0), top_k=1)[0]
            score = float(scores_l0[j, i])
            alpha = min(1.0, 0.35 + 0.65 * (score / (scores_l0.max() + 1e-8)))
            ax.plot(t, phi, color=row_colors[i], lw=2.4, alpha=alpha)
            ax.axhline(0, color=GRID_CLR, lw=0.8)
            ax.axvline(0, color=GRID_CLR, lw=0.8)
            ax.grid(True)
            ax.set_title(f"φ({i} → {j})  |  ≈ {sym['name']} (R²={sym['r2']:.3f})", fontsize=9.5, color=TEXT)
            ax.text(
                0.04,
                0.06,
                f"важность: {score:.2f}",
                transform=ax.transAxes,
                fontsize=8,
                family="monospace",
                color=MUTED,
            )
            if j == 0:
                ax.set_ylabel(in_labels[i], fontsize=9.5, color=row_colors[i], fontweight="bold")
            if i == 1:
                ax.set_xlabel("x")

    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out_path = OUT_DIR / "demo_01_learned_edges.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    try:
        info = mlx_kans.native.metal_device_info()
        device_desc = f"{info['device_name']} (SIMD={info['simd_width']})"
    except RuntimeError:
        device_desc = "CPU (Metal unavailable)"
    print(f"mlx-KANs v{mlx_kans.__version__} | {device_desc}")

    rng = np.random.default_rng(42)
    x_train_np = np.sort(rng.uniform(-1.0, 1.0, size=(300, 1)).astype(np.float32), axis=0)
    y_train_np = target_fn(x_train_np)
    x_eval_np = np.linspace(-1.0, 1.0, 400, dtype=np.float32)
    y_true_np = target_fn(x_eval_np)

    x_train = mx.array(x_train_np)
    y_train = mx.array(y_train_np)
    x_eval = mx.array(x_eval_np[:, None])

    specs = [
        ("BSplineKAN (G=10, k=3)", "bspline", {"grid_size": 10, "spline_order": 3}),
        ("FastKAN (Gaussian RBF)", "fast", {"num_grids": 12}),
        ("FasterKAN (RSWAF sech²)", "faster", {"num_grids": 12}),
        ("ReLU-KAN (G=10, k=3)", "relu", {"grid_size": 10, "k": 3}),
        ("ChebyKAN (deg=10)", "cheby1", {"degree": 10}),
        ("LegendreKAN (deg=10)", "legendre", {"degree": 10}),
        ("FourierKAN (G=8)", "fourier", {"grid_size": 8}),
        ("WavKAN (Morlet)", "wav", {"wavelet": "morlet"}),
        ("GR-KAN / KAT (Padé 5/4)", "rational", {}),
    ]

    results = []
    for name, var, kw in specs:
        res = train_variant(name, var, kw, x_train, y_train, x_eval)
        results.append(res)

    results_sorted = sorted(results, key=lambda r: r["mse"])
    try:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        table = Table(title="Demo 1: Сравнение 9 базисных семейств mlx-KANs (350 шагов AdamW)")
        table.add_column("Семейство", style="bold cyan")
        table.add_column("MSE ↓", justify="right", style="green")
        table.add_column("MAE ↓", justify="right")
        table.add_column("Параметры", justify="right")
        table.add_column("Время (с)", justify="right", style="yellow")
        for r in results_sorted:
            table.add_row(r["name"], f"{r['mse']:.2e}", f"{r['mae']:.4f}", str(r["params"]), f"{r['time_s']:.2f}")
        console.print(table)
    except ImportError:
        for r in results_sorted:
            print(f"{r['name']:<26} | MSE={r['mse']:.2e} | MAE={r['mae']:.4f} | params={r['params']} | {r['time_s']:.2f}s")

    p1 = plot_basis_gallery(x_eval_np, y_true_np, results)
    p2 = plot_learned_edges()
    print(f"\nСохранены графики:\n  1. {p1}\n  2. {p2}")


if __name__ == "__main__":
    main()
