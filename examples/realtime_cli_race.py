"""Real-Time CLI Race: живая гонка mlx-KANs (BSpline / FastKAN / Legendre) vs MLP в терминале.

Отображает в реальном времени (через rich.live):
  - Таблицу лидеров с текущим MSE, скоростью шага (ms), числом параметров и sparkline-графиком лосса.
  - Живой ASCII-график среза функции f(x, 0) = exp(0.6 * sin(pi * x)): Истина vs BSplineKAN vs MLP.
  - Автоматическое уточнение сетки B-сплайнов (extend_grid: G=4 -> G=10) прямо посреди гонки!

Запуск:
    python3 examples/realtime_cli_race.py
    python3 examples/realtime_cli_race.py --steps 250 --delay 0.02
"""

from __future__ import annotations

import argparse
import math
import time

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

import mlx_kans
from mlx_kans import KAN

SPARK = "▁▂▃▄▅▆▇█"


def count_params(model: nn.Module) -> int:
    return sum(v.size for _, v in tree_flatten(model.trainable_parameters()))


class BaselineMLP(nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.l1 = nn.Linear(2, hidden)
        self.l2 = nn.Linear(hidden, hidden)
        self.l3 = nn.Linear(hidden, 1)

    def __call__(self, x: mx.array) -> mx.array:
        return self.l3(nn.silu(self.l2(nn.silu(self.l1(x)))))


def sparkline(vals: list[float], width: int = 24) -> str:
    if not vals:
        return ""
    tail = [v for v in vals[-width:] if math.isfinite(v)]
    if not tail:
        return ""
    logs = [math.log10(max(v, 1e-8)) for v in tail]
    lo, hi = min(logs), max(logs)
    span = max(1e-6, hi - lo)
    return "".join(SPARK[min(7, max(0, int((v - lo) / span * 7)))] for v in logs)


def render_ascii_slice(x_grid: np.ndarray, y_true: np.ndarray, y_kan: np.ndarray, y_mlp: np.ndarray, w: int = 66, h: int = 12) -> Text:
    canvas = [[" " for _ in range(w)] for _ in range(h)]
    colors = [["" for _ in range(w)] for _ in range(h)]
    finite_vals = np.concatenate([
        y_true[np.isfinite(y_true)],
        y_kan[np.isfinite(y_kan)],
        y_mlp[np.isfinite(y_mlp)],
    ])
    if finite_vals.size == 0:
        ymin, ymax = -1.0, 1.0
    else:
        ymin = float(finite_vals.min()) - 0.1
        ymax = float(finite_vals.max()) + 0.1
    span = max(1e-5, ymax - ymin)

    def put(ys: np.ndarray, ch: str, style: str):
        for col in range(w):
            idx = int(col * (len(ys) - 1) / (w - 1))
            val = float(ys[idx])
            if not math.isfinite(val):
                continue
            row = h - 1 - round((val - ymin) / span * (h - 1))
            row = max(0, min(h - 1, row))
            canvas[row][col] = ch
            colors[row][col] = style

    put(y_true, "·", "bold cyan")
    put(y_mlp, "×", "bold yellow")
    put(y_kan, "●", "bold green")

    txt = Text()
    for r in range(h):
        label_y = ymax - (r / (h - 1)) * span
        txt.append(f"{label_y:5.2f} │ ", style="dim")
        for c in range(w):
            ch = canvas[r][c]
            st = colors[r][c]
            txt.append(ch, style=st if st else "dim")
        txt.append("\n")
    txt.append("      └" + "─" * w + "\n", style="dim")
    txt.append("        Легенда: ", style="dim")
    txt.append("· Истина  ", style="bold cyan")
    txt.append("● BSplineKAN  ", style="bold green")
    txt.append("× MLP (SiLU)", style="bold yellow")
    return txt


def main() -> None:
    parser = argparse.ArgumentParser(description="mlx-KANs Real-Time CLI Race vs MLP")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--delay", type=float, default=0.02, help="Пауза между шагами (с) для плавности анимации")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be >= 1")
    if args.delay < 0.0 or not math.isfinite(args.delay):
        parser.error("--delay must be finite and >= 0")

    try:
        info = mlx_kans.native.metal_device_info()
    except RuntimeError:
        info = {"device_name": "CPU (Metal unavailable)", "simd_width": 0}
    mx.random.seed(42)
    rng = np.random.default_rng(42)

    # Целевая 2D-функция
    x_np = rng.uniform(-1.0, 1.0, size=(384, 2)).astype(np.float32)
    y_np = np.exp(0.6 * np.sin(np.pi * x_np[:, 0]) + 0.4 * (x_np[:, 1] ** 2))[:, None].astype(np.float32)
    x_mx, y_mx = mx.array(x_np), mx.array(y_np)

    # Срез y = 0 для живого ASCII-графика
    xs = np.linspace(-1.0, 1.0, 80, dtype=np.float32)
    slice_mx = mx.array(np.stack([xs, np.zeros_like(xs)], axis=-1))
    slice_true = np.exp(0.6 * np.sin(np.pi * xs)).astype(np.float32)

    racers = [
        {
            "name": "BSplineKAN [2→8→1] (G=4→10)",
            "style": "bold green",
            "model": KAN([2, 8, 1], variant="bspline", grid_size=4, spline_order=3),
            "lr": 2.0e-2,
            "is_bspline": True,
        },
        {
            "name": "FastKAN RBF [2→8→1]",
            "style": "bold cyan",
            "model": KAN([2, 8, 1], variant="fast", num_grids=8),
            "lr": 2.0e-2,
            "is_bspline": False,
        },
        {
            "name": "LegendreKAN [2→8→1]",
            "style": "bold magenta",
            "model": KAN([2, 8, 1], variant="legendre", degree=8),
            "lr": 1.5e-2,
            "is_bspline": False,
        },
        {
            "name": "MLP SiLU [2→32→32→1]",
            "style": "bold yellow",
            "model": BaselineMLP(hidden=32),
            "lr": 1.5e-2,
            "is_bspline": False,
        },
    ]

    for r in racers:
        r["opt"] = optim.AdamW(learning_rate=r["lr"])
        r["lg"] = nn.value_and_grad(r["model"], lambda m, a, b: mx.mean((m(a) - b) ** 2))
        r["params"] = count_params(r["model"])
        r["hist"] = []
        r["ms"] = 0.0

    extend_step = args.steps // 2
    status_note = f"Старт гонки на {info['device_name']} | На шаге {extend_step} сработает extend_grid(G=4 → 10)"

    def build_view(step: int, y_kan_s: np.ndarray, y_mlp_s: np.ndarray) -> Layout:
        layout = Layout()
        layout.split_column(
            Layout(name="table", size=11),
            Layout(name="plot", size=18),
        )
        t = Table(
            title=f"mlx-KANs Real-Time Race: Шаг {step}/{args.steps} | {status_note}",
            expand=True,
        )
        t.add_column("Модель", style="bold")
        t.add_column("Параметры", justify="right")
        t.add_column("MSE ↓", justify="right")
        t.add_column("Шаг (ms)", justify="right")
        t.add_column("Тренд MSE (лог)", justify="left")

        ranked = sorted(racers, key=lambda r: r["hist"][-1] if r["hist"] else 1e9)
        for rank, r in enumerate(ranked, 1):
            mse = r["hist"][-1] if r["hist"] else 0.0
            medal = "#1 " if rank == 1 else ("#2 " if rank == 2 else ("#3 " if rank == 3 else "   "))
            t.add_row(
                f"[{r['style']}]{medal}{r['name']}[/]",
                str(r["params"]),
                f"[{r['style']}]{mse:.2e}[/]",
                f"{r['ms']:.2f}",
                f"[{r['style']}]{sparkline(r['hist'])}[/]",
            )
        layout["table"].update(t)
        layout["plot"].update(
            Panel(
                render_ascii_slice(xs, slice_true, y_kan_s, y_mlp_s),
                title="Живой срез f(x, 0) = exp(0.6·sin πx): BSplineKAN vs MLP",
                border_style="bright_blue",
            )
        )
        return layout

    console = Console()
    with Live(console=console, refresh_per_second=20) as live:
        for step in range(1, args.steps + 1):
            if step == extend_step:
                bs = racers[0]
                bs["model"].extend_grid(new_grid_size=10, x=x_mx)
                bs["params"] = count_params(bs["model"])
                bs["opt"] = optim.AdamW(learning_rate=6e-3)
                status_note = f"Шаг {step}: BSplineKAN уточнил сетку G=4 → G=10 (C fp64 Cholesky)!"

            for r in racers:
                t0 = time.perf_counter()
                loss, grads = r["lg"](r["model"], x_mx, y_mx)
                r["opt"].update(r["model"], grads)
                mx.eval(r["model"].parameters(), r["opt"].state)
                r["ms"] = (time.perf_counter() - t0) * 1000.0
                r["hist"].append(float(loss.item()))

            pk = racers[0]["model"](slice_mx)
            pm = racers[-1]["model"](slice_mx)
            mx.eval(pk, pm)
            live.update(
                build_view(
                    step,
                    np.asarray(pk).reshape(-1),
                    np.asarray(pm).reshape(-1),
                )
            )
            if args.delay > 0:
                time.sleep(args.delay)


if __name__ == "__main__":
    main()
