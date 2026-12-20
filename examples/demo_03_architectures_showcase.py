"""Demo 3: Архитектурная витрина mlx-KANs: спирали, KAN 2.0 (MultKAN), KANGRU, KATBlock и KANConv2d.

Показывает:
1. Классификацию сложных 2D-спиралей: BSplineKAN vs FourierKAN vs MultKAN (KAN 2.0) vs MLP
   при сопоставимом бюджете параметров.
2. Прогноз квазипериодического временного ряда с помощью KANGRU и трансформера KATBlock.
3. Демонстрацию свёрточного слоя KANConv2d (NLC/NHWC Metal im2col).

Запуск:
    python3 examples/demo_03_architectures_showcase.py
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
from mlx_kans import KAN, KANGRU, KANConv2d, KATBlock, MultKANLayer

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


def count_params(model: nn.Module) -> int:
    return sum(v.size for _, v in tree_flatten(model.trainable_parameters()))


def make_two_spirals(n_per_class: int = 200, noise: float = 0.06, seed: int = 42):
    rng = np.random.default_rng(seed)
    theta = np.sqrt(rng.uniform(0.05, 1.0, size=n_per_class)) * 3.0 * np.pi
    r = theta / (3.0 * np.pi)
    x0 = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1) + rng.normal(0, noise, (n_per_class, 2))
    x1 = np.stack([-r * np.cos(theta), -r * np.sin(theta)], axis=1) + rng.normal(0, noise, (n_per_class, 2))
    X = np.vstack([x0, x1]).astype(np.float32)
    y = np.concatenate([np.zeros(n_per_class), np.ones(n_per_class)]).astype(np.float32)[:, None]
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


class MultKANClassifier(nn.Module):
    """Двухслойная сеть с мультипликативными узлами MultKANLayer (KAN 2.0)."""

    def __init__(self):
        super().__init__()
        self.l1 = MultKANLayer(2, n_add=6, n_mult=4, mult_arity=2, variant="bspline", grid_size=6)
        self.l2 = mlx_kans.BSplineKANLayer(10, 1, grid_size=6)

    def __call__(self, x: mx.array) -> mx.array:
        return self.l2(self.l1(x))


class BaselineMLP(nn.Module):
    def __init__(self, hidden: int = 24):
        super().__init__()
        self.l1 = nn.Linear(2, hidden)
        self.l2 = nn.Linear(hidden, hidden)
        self.l3 = nn.Linear(hidden, 1)

    def __call__(self, x: mx.array) -> mx.array:
        return self.l3(nn.silu(self.l2(nn.silu(self.l1(x)))))


def train_classifier(name: str, model: nn.Module, X: mx.array, y: mx.array, steps: int = 450, lr: float = 1.5e-2):
    opt = optim.AdamW(learning_rate=lr)

    def loss_fn(m, a, b):
        logits = m(a)
        return mx.mean(nn.losses.binary_cross_entropy(logits, b, with_logits=True))

    lg = nn.value_and_grad(model, loss_fn)
    t0 = time.perf_counter()
    for _ in range(steps):
        _, grads = lg(model, X, y)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
    dt = time.perf_counter() - t0

    probs = mx.sigmoid(model(X))
    mx.eval(probs)
    acc = float(mx.mean(((probs > 0.5).astype(mx.float32) == y).astype(mx.float32)).item())
    return {
        "name": name,
        "model": model,
        "acc": acc,
        "params": count_params(model),
        "time_s": dt,
    }


class KANGRUForecaster(nn.Module):
    def __init__(self, hidden: int = 16):
        super().__init__()
        self.gru = KANGRU(input_size=1, hidden_size=hidden, variant="fast", num_grids=6)
        self.head = nn.Linear(hidden, 1)

    def __call__(self, seq: mx.array) -> mx.array:
        out, _ = self.gru(seq)
        return self.head(out[:, -1, :])


class KATForecaster(nn.Module):
    def __init__(self, d_model: int = 16):
        super().__init__()
        self.in_proj = nn.Linear(1, d_model)
        self.block = KATBlock(d_model=d_model, num_heads=4, d_ff=32, num_groups=4)
        self.head = nn.Linear(d_model, 1)

    def __call__(self, seq: mx.array) -> mx.array:
        h = self.in_proj(seq)
        h = self.block(h)
        return self.head(h[:, -1, :])


def run_sequence_demo():
    """Прогноз сложного временного ряда (сумма гармоник с модуляцией) с KANGRU и KATBlock."""
    t = np.linspace(0, 14 * np.pi, 320, dtype=np.float32)
    series = (np.sin(t) + 0.5 * np.sin(2.3 * t + 0.4) + 0.25 * np.cos(0.4 * t)).astype(np.float32)
    win = 20
    X_seq = np.stack([series[i : i + win] for i in range(len(series) - win)], axis=0)[:, :, None]
    y_seq = series[win:, None]

    split = 220
    X_tr, y_tr = mx.array(X_seq[:split]), mx.array(y_seq[:split])
    X_te, y_te = mx.array(X_seq[split:]), y_seq[split:]

    seq_results = {}
    for label, ctor, lr in [
        ("KANGRU (FastKAN)", lambda: KANGRUForecaster(hidden=16), 1.5e-2),
        ("KATBlock (Transformer)", lambda: KATForecaster(d_model=16), 1.0e-2),
    ]:
        mx.random.seed(42)
        m = ctor()
        opt = optim.AdamW(learning_rate=lr)
        lg = nn.value_and_grad(m, lambda mod, a, b: mx.mean((mod(a) - b) ** 2))
        t0 = time.perf_counter()
        for _ in range(180):
            _, grads = lg(m, X_tr, y_tr)
            opt.update(m, grads)
            mx.eval(m.parameters(), opt.state)
        dt = time.perf_counter() - t0
        pred = m(X_te)
        mx.eval(pred)
        pred_np = np.asarray(pred).reshape(-1)
        mse = float(np.mean((pred_np - y_te.reshape(-1)) ** 2))
        seq_results[label] = {
            "pred": pred_np,
            "mse": mse,
            "params": count_params(m),
            "time_s": dt,
        }
        print(f"  {label:<24s} | Test MSE={mse:.5f} | params={seq_results[label]['params']} | {dt:.2f}s")

    return t[win + split :], y_te.reshape(-1), seq_results


def main() -> None:
    setup_dark_style()
    try:
        info = mlx_kans.native.metal_device_info()
        device_label = info["device_name"]
    except RuntimeError:
        device_label = "CPU (Metal unavailable)"
    print(f"mlx-KANs v{mlx_kans.__version__} | {device_label}")

    # 1. Спирали
    X_np, y_np = make_two_spirals(n_per_class=200, noise=0.055, seed=42)
    X_mx, y_mx = mx.array(X_np), mx.array(y_np)

    mx.random.seed(42)
    clf_specs = [
        ("BSplineKAN [2→12→1]", KAN([2, 12, 1], variant="bspline", grid_size=6, spline_order=3)),
        ("FourierKAN [2→12→1]", KAN([2, 12, 1], variant="fourier", grid_size=6)),
        ("MultKAN (KAN 2.0)", MultKANClassifier()),
        ("MLP SiLU [2→24→24→1]", BaselineMLP(hidden=24)),
    ]
    print("\n1. Классификация 2D-спиралей (450 шагов AdamW):")
    clf_results = []
    for name, model in clf_specs:
        res = train_classifier(name, model, X_mx, y_mx)
        clf_results.append(res)
        print(f"  {name:<24s} | Acc={res['acc']*100:5.1f}% | params={res['params']:4d} | {res['time_s']:.2f}s")

    # 2. Временные ряды: KANGRU и KATBlock
    print("\n2. Прогноз временного ряда (KANGRU vs KATBlock):")
    t_test, y_test, seq_results = run_sequence_demo()

    # 3. Быстрая проверка KANConv2d (NHWC)
    conv = KANConv2d(3, 8, kernel_size=3, padding=1, variant="fast", num_grids=6)
    img = mx.random.normal((2, 16, 16, 3))
    out_conv = conv(img)
    mx.eval(out_conv)
    print(f"\n3. KANConv2d (NHWC Metal im2col): {tuple(img.shape)} -> {tuple(out_conv.shape)} | params={count_params(conv)}")

    # 4. Визуализация: верхний ряд - 4 карты решений спиралей, нижний ряд - прогноз ряда
    fig = plt.figure(figsize=(15, 8.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 0.95], hspace=0.35, wspace=0.22)
    fig.suptitle(
        "mlx-KANs: Архитектуры: классификация спиралей (KAN / MultKAN vs MLP) и последовательности (KANGRU / KAT)",
        fontsize=14,
        fontweight="bold",
        color=TEXT,
        y=0.97,
    )

    gx = np.linspace(-1.25, 1.25, 130, dtype=np.float32)
    gy = np.linspace(-1.25, 1.25, 130, dtype=np.float32)
    XX, YY = np.meshgrid(gx, gy)
    grid_mx = mx.array(np.stack([XX.ravel(), YY.ravel()], axis=-1))

    title_colors = ["#58A6FF", "#3FB950", "#D2A8FF", "#FFA657"]
    for i, res in enumerate(clf_results):
        ax = fig.add_subplot(gs[0, i])
        probs = mx.sigmoid(res["model"](grid_mx))
        mx.eval(probs)
        ZZ = np.asarray(probs).reshape(XX.shape)
        ax.contourf(XX, YY, ZZ, levels=20, cmap="coolwarm", alpha=0.65, vmin=0, vmax=1)
        ax.contour(XX, YY, ZZ, levels=[0.5], colors="#FFFFFF", linewidths=1.4)
        mask0 = y_np[:, 0] == 0
        ax.scatter(X_np[mask0, 0], X_np[mask0, 1], c="#58A6FF", s=10, edgecolors="#0D1117", lw=0.3)
        ax.scatter(X_np[~mask0, 0], X_np[~mask0, 1], c="#FF7B72", s=10, edgecolors="#0D1117", lw=0.3)
        ax.set_title(
            f"{res['name']}\nAcc: {res['acc']*100:.1f}% | {res['params']} params",
            fontsize=9.8,
            fontweight="bold",
            color=title_colors[i],
        )
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.25, 1.25)
        ax.set_xticks([])
        ax.set_yticks([])

    ax_seq = fig.add_subplot(gs[1, :])
    ax_seq.plot(t_test, y_test, color="#E6EDF3", lw=2.3, ls="--", label="Истинный ряд", zorder=3)
    seq_colors = {"KANGRU (FastKAN)": "#3FB950", "KATBlock (Transformer)": "#D2A8FF"}
    for label, sres in seq_results.items():
        ax_seq.plot(
            t_test,
            sres["pred"],
            color=seq_colors[label],
            lw=2.1,
            label=f"{label}  (Test MSE={sres['mse']:.4f}, {sres['params']} params)",
        )
    ax_seq.set_title(
        "Прогноз квазипериодического временного ряда на тестовом участке (KANGRU и Kolmogorov-Arnold Transformer)",
        fontsize=11.5,
        fontweight="bold",
        color="#79C0FF",
    )
    ax_seq.set_xlabel("Время t")
    ax_seq.set_ylabel("Значение ряда")
    ax_seq.grid(True)
    ax_seq.legend(facecolor=BG, edgecolor=GRID_CLR, loc="upper right")

    out_path = OUT_DIR / "demo_03_architectures.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nСохранён график: {out_path}")


if __name__ == "__main__":
    main()
