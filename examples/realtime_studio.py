"""Real-Time Interactive Studio для mlx-KANs: живое обучение и сравнение с MLP в браузере.

3 интерактивных real-time демо на одном дашборде (HTML5 Canvas + SSE, без лишних зависимостей):
  1. 1D Гонка функций (KAN vs MLP): живая аппроксимация, кривые MSE, живые рёбра phi(x),
     выбор семейства KAN и кнопка «Уточнить сетку (extend_grid)» прямо во время обучения!
  2. 2D Спирали / Кольца / Шахматка (KAN vs MLP): живая эволюция карты решений (heatmap)
     и точности шаг за шагом с сопоставимым числом параметров.
  3. Live Speedometer (Metal vs CPU AMX vs BakedLUT vs MLP): непрерывный замер задержки
     инференса в реальном времени при изменении размера батча ползунком.

Запуск:
    python3 examples/realtime_studio.py
    # Откройте в браузере http://127.0.0.1:8765 (откроется автоматически, --no-browser чтобы отключить)
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten

import mlx_kans
from mlx_kans import KAN, BSplineKANLayer


def count_params(model: nn.Module) -> int:
    return sum(v.size for _, v in tree_flatten(model.trainable_parameters()))


class MLP1D(nn.Module):
    def __init__(self, hidden: int = 24):
        super().__init__()
        self.l1 = nn.Linear(1, hidden)
        self.l2 = nn.Linear(hidden, hidden)
        self.l3 = nn.Linear(hidden, 1)

    def __call__(self, x: mx.array) -> mx.array:
        return self.l3(nn.silu(self.l2(nn.silu(self.l1(x)))))


class MLP2D(nn.Module):
    def __init__(self, hidden: int = 24):
        super().__init__()
        self.l1 = nn.Linear(2, hidden)
        self.l2 = nn.Linear(hidden, hidden)
        self.l3 = nn.Linear(hidden, 1)

    def __call__(self, x: mx.array) -> mx.array:
        return self.l3(nn.silu(self.l2(nn.silu(self.l1(x)))))


def make_1d_target(func_name: str, x: np.ndarray) -> np.ndarray:
    if func_name == "chirp":
        return (
            np.sin(2.5 * np.pi * x) * np.exp(-0.55 * x * x)
            + 0.45 * np.cos(6.0 * np.pi * x) * np.exp(-3.0 * (x - 0.25) ** 2)
            + 0.35 * (x ** 2)
        ).astype(np.float32)
    if func_name == "step":
        return (np.tanh(12.0 * (x + 0.35)) - 0.8 * np.tanh(14.0 * (x - 0.35)) + 0.25 * np.sin(4 * np.pi * x)).astype(
            np.float32
        )
    if func_name == "peaks":
        return (
            1.1 * np.exp(-18.0 * (x + 0.5) ** 2)
            - 0.9 * np.exp(-22.0 * (x - 0.05) ** 2)
            + 1.0 * np.exp(-16.0 * (x - 0.55) ** 2)
            + 0.2 * x
        ).astype(np.float32)
    # sin_poly
    return (np.sin(3.0 * np.pi * x) + 0.5 * (x ** 3) - 0.3 * x).astype(np.float32)


def make_2d_dataset(ds_name: str, n: int = 360, seed: int = 42):
    rng = np.random.default_rng(seed)
    half = n // 2
    if ds_name == "spirals":
        theta = np.sqrt(rng.uniform(0.05, 1.0, size=half)) * 3.0 * np.pi
        r = theta / (3.0 * np.pi)
        x0 = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1) + rng.normal(0, 0.055, (half, 2))
        x1 = np.stack([-r * np.cos(theta), -r * np.sin(theta)], axis=1) + rng.normal(0, 0.055, (half, 2))
    elif ds_name == "circles":
        a0 = rng.uniform(0, 2 * np.pi, half)
        r0 = rng.normal(0.38, 0.06, half)
        a1 = rng.uniform(0, 2 * np.pi, half)
        r1 = rng.normal(0.85, 0.06, half)
        x0 = np.stack([r0 * np.cos(a0), r0 * np.sin(a0)], axis=1)
        x1 = np.stack([r1 * np.cos(a1), r1 * np.sin(a1)], axis=1)
    else:  # checker
        pts = rng.uniform(-1.0, 1.0, size=(n, 2)).astype(np.float32)
        labels = (((np.floor(pts[:, 0] * 2) + np.floor(pts[:, 1] * 2)) % 2) == 0).astype(np.float32)[:, None]
        return pts, labels

    X = np.vstack([x0, x1]).astype(np.float32)
    y = np.concatenate([np.zeros(half), np.ones(half)]).astype(np.float32)[:, None]
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


def build_kan(widths: list[int], variant: str, grid_size: int) -> KAN:
    if variant == "bspline":
        return KAN(widths, variant="bspline", grid_size=grid_size, spline_order=3)
    if variant in ("fast", "faster"):
        return KAN(widths, variant=variant, num_grids=max(6, grid_size))
    if variant == "relu":
        return KAN(widths, variant="relu", grid_size=grid_size, k=3)
    if variant in ("cheby1", "legendre"):
        return KAN(widths, variant=variant, degree=max(4, min(16, grid_size)))
    if variant == "fourier":
        return KAN(widths, variant="fourier", grid_size=max(4, grid_size))
    if variant == "wav":
        return KAN(widths, variant="wav", wavelet="morlet")
    return KAN(widths, variant="bspline", grid_size=grid_size, spline_order=3)


_VALID_ACTIONS = {"toggle", "reset", "config", "extend_grid"}
_VALID_MODES = {"1d", "2d", "speed"}
_VALID_VARIANTS = {"bspline", "fast", "faster", "relu", "cheby1", "legendre", "fourier", "wav"}
_VALID_FUNCS = {"chirp", "step", "peaks", "sin_poly"}
_VALID_DATASETS = {"spirals", "circles", "checker"}


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats with None and copy containers."""
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (int, np.integer)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _validate_cmd(cmd: Any) -> dict[str, Any]:
    """Validate incoming POST /api/cmd payload; raises ValueError on invalid input."""
    if not isinstance(cmd, dict):
        raise ValueError("Command payload must be a JSON object.")  # noqa: TRY004
    action = cmd.get("action")
    if not isinstance(action, str) or action not in _VALID_ACTIONS:
        raise ValueError(f"Invalid action: {action!r}")
    out: dict[str, Any] = {"action": action}
    if action != "config":
        return out
    if "mode" in cmd:
        if not isinstance(cmd["mode"], str) or cmd["mode"] not in _VALID_MODES:
            raise ValueError(f"Invalid mode: {cmd['mode']!r}")
        out["mode"] = cmd["mode"]
    if "variant" in cmd:
        if not isinstance(cmd["variant"], str) or cmd["variant"] not in _VALID_VARIANTS:
            raise ValueError(f"Invalid variant: {cmd['variant']!r}")
        out["variant"] = cmd["variant"]
    if "func_name" in cmd:
        if not isinstance(cmd["func_name"], str) or cmd["func_name"] not in _VALID_FUNCS:
            raise ValueError(f"Invalid func_name: {cmd['func_name']!r}")
        out["func_name"] = cmd["func_name"]
    if "ds_name" in cmd:
        if not isinstance(cmd["ds_name"], str) or cmd["ds_name"] not in _VALID_DATASETS:
            raise ValueError(f"Invalid ds_name: {cmd['ds_name']!r}")
        out["ds_name"] = cmd["ds_name"]
    if "grid_size" in cmd:
        gs = cmd["grid_size"]
        if isinstance(gs, bool) or not isinstance(gs, int) or not (1 <= gs <= 64):
            raise ValueError(f"grid_size must be an int in [1, 64], got {gs!r}")
        out["grid_size"] = gs
    if "lr" in cmd:
        lr = cmd["lr"]
        if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not (math.isfinite(float(lr)) and float(lr) > 0.0):
            raise ValueError(f"lr must be a finite positive number, got {lr!r}")
        out["lr"] = float(lr)
    if "speed_batch" in cmd:
        sb = cmd["speed_batch"]
        if isinstance(sb, bool) or not isinstance(sb, int) or not (1 <= sb <= 4096):
            raise ValueError(f"speed_batch must be an int in [1, 4096], got {sb!r}")
        out["speed_batch"] = sb
    if "reinit" in cmd:
        if not isinstance(cmd["reinit"], bool):
            raise ValueError(f"reinit must be a bool, got {cmd['reinit']!r}")
        out["reinit"] = cmd["reinit"]
    return out


class RealtimeEngine:
    """Единый поток MLX (потокобезопасно для Metal), транслирующий кадры состояния в SSE."""

    def __init__(self) -> None:
        self.cmd_q: queue.Queue[dict] = queue.Queue()
        self.lock = threading.Lock()
        self.latest_frame: dict | None = None
        self.latest_frame_json: bytes | None = None
        self.frame_seq = 0
        self.frame_cond = threading.Condition(self.lock)
        self.stop_event = threading.Event()
        try:
            self.device_info = mlx_kans.native.metal_device_info()
        except RuntimeError:
            self.device_info = {"device_name": "CPU (Metal unavailable)", "simd_width": 0}

        # Активное состояние симуляции
        self.mode = "1d"  # "1d" | "2d" | "speed"
        self.running = True
        self.variant = "bspline"
        self.grid_size = 6
        self.lr = 1.8e-2
        self.func_name = "chirp"
        self.ds_name = "spirals"
        self.speed_batch = 16

        self.step = 0
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()

    def send_cmd(self, cmd: dict) -> None:
        self.cmd_q.put(cmd)

    def _publish(self, payload: dict) -> None:
        clean = _sanitize_json(payload)
        with self.frame_cond:
            self.frame_seq += 1
            clean["seq"] = self.frame_seq
            self.latest_frame = clean
            self.latest_frame_json = json.dumps(clean, allow_nan=False).encode("utf-8")
            self.frame_cond.notify_all()

    def _init_1d(self) -> None:
        mx.random.seed(42)
        rng = np.random.default_rng(42)
        x_tr = np.sort(rng.uniform(-1.0, 1.0, size=(256, 1)).astype(np.float32), axis=0)
        y_tr = make_1d_target(self.func_name, x_tr)
        x_ev = np.linspace(-1.0, 1.0, 200, dtype=np.float32)
        y_ev = make_1d_target(self.func_name, x_ev)

        self.x1_tr = mx.array(x_tr)
        self.y1_tr = mx.array(y_tr)
        self.x1_ev_np = x_ev
        self.y1_ev_np = y_ev
        self.x1_ev = mx.array(x_ev[:, None])

        self.kan1 = build_kan([1, 10, 1], self.variant, self.grid_size)
        self.mlp1 = MLP1D(hidden=20)
        self.opt_k1 = optim.AdamW(learning_rate=self.lr)
        self.opt_m1 = optim.AdamW(learning_rate=self.lr)
        self.lg_k1 = nn.value_and_grad(
            self.kan1,
            lambda m, a, b: mx.mean((m(a) - b) ** 2) + 3e-5 * m.regularization_loss(),
        )
        self.lg_m1 = nn.value_and_grad(self.mlp1, lambda m, a, b: mx.mean((m(a) - b) ** 2))
        self.hist_k1: list[float] = []
        self.hist_m1: list[float] = []
        self.grid_events: list[int] = []
        self.step = 0
        self.k1_params = count_params(self.kan1)
        self.m1_params = count_params(self.mlp1)
        self.k1_time_ms = 0.0
        self.m1_time_ms = 0.0

    def _init_2d(self) -> None:
        mx.random.seed(42)
        X_np, y_np = make_2d_dataset(self.ds_name, n=360, seed=42)
        self.x2_np = X_np
        self.y2_np = y_np[:, 0]
        self.x2_mx = mx.array(X_np)
        self.y2_mx = mx.array(y_np)

        # Сетка 40x40 для быстрого рендеринга 2D-карты решений в реальном времени
        self.grid_res = 40
        gx = np.linspace(-1.2, 1.2, self.grid_res, dtype=np.float32)
        gy = np.linspace(-1.2, 1.2, self.grid_res, dtype=np.float32)
        XX, YY = np.meshgrid(gx, gy)
        self.grid2_mx = mx.array(np.stack([XX.ravel(), YY.ravel()], axis=-1))

        self.kan2 = build_kan([2, 10, 1], self.variant, self.grid_size)
        self.mlp2 = MLP2D(hidden=24)
        self.opt_k2 = optim.AdamW(learning_rate=self.lr)
        self.opt_m2 = optim.AdamW(learning_rate=self.lr)
        self.lg_k2 = nn.value_and_grad(
            self.kan2,
            lambda m, a, b: mx.mean(nn.losses.binary_cross_entropy(m(a), b, with_logits=True)),
        )
        self.lg_m2 = nn.value_and_grad(
            self.mlp2,
            lambda m, a, b: mx.mean(nn.losses.binary_cross_entropy(m(a), b, with_logits=True)),
        )
        self.hist_k2_acc: list[float] = []
        self.hist_m2_acc: list[float] = []
        self.step = 0
        self.k2_params = count_params(self.kan2)
        self.m2_params = count_params(self.mlp2)

    def _init_speed(self) -> None:
        mx.random.seed(42)
        self.sp_kan = KAN([64, 128, 64], variant="bspline", grid_size=8, spline_order=3)
        calib = mx.random.normal((64, 64))
        mx.eval(self.sp_kan.parameters(), calib)
        self.sp_lut_metal = self.sp_kan.compile_for_inference(lut_size=256, calibration_x=calib, interp="linear")
        self.sp_lut_neon = self.sp_kan.compile_for_inference(
            lut_size=256, calibration_x=calib, interp="linear", backend="amx"
        )
        self.sp_mlp = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 64))
        mx.eval(self.sp_mlp.parameters())
        self.sp_hist: list[dict] = []

    def _step_1d(self) -> None:
        t0 = time.perf_counter()
        _, gk = self.lg_k1(self.kan1, self.x1_tr, self.y1_tr)
        self.opt_k1.update(self.kan1, gk)
        mx.eval(self.kan1.parameters(), self.opt_k1.state)
        self.k1_time_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        _, gm = self.lg_m1(self.mlp1, self.x1_tr, self.y1_tr)
        self.opt_m1.update(self.mlp1, gm)
        mx.eval(self.mlp1.parameters(), self.opt_m1.state)
        self.m1_time_ms = (time.perf_counter() - t1) * 1000.0

        pk = self.kan1(self.x1_ev)
        pm = self.mlp1(self.x1_ev)
        mx.eval(pk, pm)
        pk_np = np.asarray(pk).reshape(-1)
        pm_np = np.asarray(pm).reshape(-1)
        mse_k = float(np.mean((pk_np - self.y1_ev_np) ** 2))
        mse_m = float(np.mean((pm_np - self.y1_ev_np) ** 2))
        self.hist_k1.append(mse_k)
        self.hist_m1.append(mse_m)
        if len(self.hist_k1) > 400:
            self.hist_k1.pop(0)
            self.hist_m1.pop(0)
            self.grid_events = [e - 1 for e in self.grid_events if e > 0]
        self.step += 1

        # 6 рёбер первого слоя KAN для живой визуализации активаций
        edges = []
        try:
            t_edge = np.linspace(-1.0, 1.0, 50, dtype=np.float32)
            eg = np.asarray(self.kan1.layers[0].eval_edge_grid(t_edge))  # [1, 50, 10]
            for j in range(min(6, eg.shape[2])):
                edges.append([round(float(v), 4) for v in eg[0, :, j]])
        except Exception:  # noqa: BLE001
            edges = []

        self._publish({
            "mode": "1d",
            "step": self.step,
            "running": self.running,
            "variant": self.variant,
            "grid_size": self.grid_size,
            "func_name": self.func_name,
            "x": [round(float(v), 4) for v in self.x1_ev_np],
            "y_true": [round(float(v), 4) for v in self.y1_ev_np],
            "y_kan": [round(float(v), 4) for v in pk_np],
            "y_mlp": [round(float(v), 4) for v in pm_np],
            "mse_kan": mse_k,
            "mse_mlp": mse_m,
            "hist_kan": list(self.hist_k1),
            "hist_mlp": list(self.hist_m1),
            "grid_events": list(self.grid_events),
            "kan_params": self.k1_params,
            "mlp_params": self.m1_params,
            "kan_step_ms": round(self.k1_time_ms, 2),
            "mlp_step_ms": round(self.m1_time_ms, 2),
            "edges": edges,
        })

    def _step_2d(self) -> None:
        # 2 шага оптимизации за кадр для динамичной картинки
        for _ in range(2):
            _, gk = self.lg_k2(self.kan2, self.x2_mx, self.y2_mx)
            self.opt_k2.update(self.kan2, gk)
            _, gm = self.lg_m2(self.mlp2, self.x2_mx, self.y2_mx)
            self.opt_m2.update(self.mlp2, gm)
            mx.eval(self.kan2.parameters(), self.opt_k2.state, self.mlp2.parameters(), self.opt_m2.state)
            self.step += 1

        pk_tr = mx.sigmoid(self.kan2(self.x2_mx))
        pm_tr = mx.sigmoid(self.mlp2(self.x2_mx))
        zk = mx.sigmoid(self.kan2(self.grid2_mx))
        zm = mx.sigmoid(self.mlp2(self.grid2_mx))
        mx.eval(pk_tr, pm_tr, zk, zm)

        acc_k = float(mx.mean(((pk_tr > 0.5).astype(mx.float32) == self.y2_mx).astype(mx.float32)).item())
        acc_m = float(mx.mean(((pm_tr > 0.5).astype(mx.float32) == self.y2_mx).astype(mx.float32)).item())
        self.hist_k2_acc.append(acc_k)
        self.hist_m2_acc.append(acc_m)
        if len(self.hist_k2_acc) > 250:
            self.hist_k2_acc.pop(0)
            self.hist_m2_acc.pop(0)

        self._publish({
            "mode": "2d",
            "step": self.step,
            "running": self.running,
            "variant": self.variant,
            "ds_name": self.ds_name,
            "grid_res": self.grid_res,
            "z_kan": [round(float(v), 3) for v in np.asarray(zk).reshape(-1)],
            "z_mlp": [round(float(v), 3) for v in np.asarray(zm).reshape(-1)],
            "pts_x": [round(float(v), 3) for v in self.x2_np[:, 0]],
            "pts_y": [round(float(v), 3) for v in self.x2_np[:, 1]],
            "pts_c": [int(v) for v in self.y2_np],
            "acc_kan": acc_k,
            "acc_mlp": acc_m,
            "hist_kan": list(self.hist_k2_acc),
            "hist_mlp": list(self.hist_m2_acc),
            "kan_params": self.k2_params,
            "mlp_params": self.m2_params,
        })

    def _step_speed(self) -> None:
        B = self.speed_batch
        xb_mx = mx.random.normal((B, 64))
        mx.eval(xb_mx)
        xb_np = np.ascontiguousarray(np.asarray(xb_mx, dtype=np.float32))
        iters = 25

        def measure(fn, is_mlx: bool) -> float:
            t0 = time.perf_counter()
            for _ in range(iters):
                out = fn()
                if is_mlx:
                    mx.eval(out)
            return (time.perf_counter() - t0) * 1000.0 / iters

        t_metal = measure(lambda: self.sp_kan(xb_mx), True)
        t_lut_m = measure(lambda: self.sp_lut_metal(xb_mx), True)
        t_amx = measure(lambda: self.sp_kan.forward_amx(xb_np), False)
        t_lut_n = measure(lambda: self.sp_lut_neon.forward_amx(xb_np), False)
        t_mlp = measure(lambda: self.sp_mlp(xb_mx), True)

        sample = {
            "batch": B,
            "metal_ms": round(t_metal, 4),
            "lut_metal_ms": round(t_lut_m, 4),
            "amx_ms": round(t_amx, 4),
            "lut_neon_ms": round(t_lut_n, 4),
            "mlp_ms": round(t_mlp, 4),
        }
        self.sp_hist.append(sample)
        if len(self.sp_hist) > 60:
            self.sp_hist.pop(0)

        self._publish({
            "mode": "speed",
            "running": self.running,
            "device": self.device_info["device_name"],
            "batch": B,
            "current": dict(sample),
            "history": [dict(s) for s in self.sp_hist],
        })

    def _process_cmds(self) -> None:
        while not self.cmd_q.empty():
            raw_cmd = self.cmd_q.get_nowait()
            try:
                cmd = _validate_cmd(raw_cmd)
                action = cmd["action"]
                if action == "toggle":
                    self.running = not self.running
                    if not self.running:
                        with self.frame_cond:
                            frame_copy = dict(self.latest_frame) if self.latest_frame is not None else None
                        if frame_copy is not None:
                            frame_copy["running"] = False
                            self._publish(frame_copy)
                elif action == "reset":
                    if self.mode == "1d":
                        self._init_1d()
                    elif self.mode == "2d":
                        self._init_2d()
                    else:
                        self._init_speed()
                elif action == "config":
                    new_mode = cmd.get("mode", self.mode)
                    mode_changed = new_mode != self.mode
                    do_reinit = cmd.get("reinit", True) or mode_changed
                    lr_changed = "lr" in cmd
                    self.variant = cmd.get("variant", self.variant)
                    if do_reinit:
                        self.grid_size = int(cmd.get("grid_size", self.grid_size))
                    if lr_changed:
                        self.lr = float(cmd["lr"])
                    self.func_name = cmd.get("func_name", self.func_name)
                    self.ds_name = cmd.get("ds_name", self.ds_name)
                    self.speed_batch = int(cmd.get("speed_batch", self.speed_batch))
                    self.mode = new_mode
                    if do_reinit:
                        if self.mode == "1d":
                            self._init_1d()
                        elif self.mode == "2d":
                            self._init_2d()
                        elif not hasattr(self, "sp_kan"):
                            self._init_speed()
                    elif lr_changed:
                        for opt_name in ("opt_k1", "opt_m1", "opt_k2", "opt_m2"):
                            opt = getattr(self, opt_name, None)
                            if opt is not None:
                                opt.learning_rate = self.lr
                elif action == "extend_grid" and self.mode == "1d" and isinstance(self.kan1.layers[0], BSplineKANLayer):
                    new_g = min(24, self.grid_size + 4)
                    if new_g > self.grid_size:
                        self.kan1.extend_grid(new_grid_size=new_g, x=self.x1_tr)
                        self.grid_size = new_g
                        self.k1_params = count_params(self.kan1)
                        self.opt_k1 = optim.AdamW(learning_rate=self.lr * 0.45)
                        self.grid_events.append(max(0, len(self.hist_k1) - 1))
            except Exception as exc:  # noqa: BLE001
                print(f"[realtime_studio] command error: {exc}", file=sys.stderr)

    def _run_loop(self) -> None:
        self._init_1d()
        self._init_speed()
        while not self.stop_event.is_set():
            try:
                self._process_cmds()
                if not self.running:
                    time.sleep(0.05)
                    continue
                if self.mode == "1d":
                    self._step_1d()
                    time.sleep(0.025)
                elif self.mode == "2d":
                    self._step_2d()
                    time.sleep(0.03)
                else:
                    self._step_speed()
                    time.sleep(0.15)
            except Exception as exc:  # noqa: BLE001
                print(f"[realtime_studio] loop error: {exc}", file=sys.stderr)
                time.sleep(0.1)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>mlx-KANs Real-Time Studio: KAN vs MLP</title>
<style>
  :root {
    --bg: #0d1117; --panel: #161b22; --border: #2a3241;
    --text: #e6edf3; --muted: #8b949e;
    --kan: #3fb950; --mlp: #ffa657; --true: #58a6ff; --violet: #d2a8ff;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; padding: 16px 22px; }
  header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); padding-bottom: 12px; margin-bottom: 14px; flex-wrap: wrap; gap: 10px; }
  h1 { font-size: 20px; letter-spacing: -0.3px; }
  h1 span { color: var(--kan); }
  .badge { background: var(--panel); border: 1px solid var(--border); padding: 4px 10px; border-radius: 999px; font-size: 12px; color: var(--muted); }
  .tabs { display: flex; gap: 8px; margin-bottom: 14px; flex-wrap: wrap; }
  .tab { background: var(--panel); color: var(--muted); border: 1px solid var(--border); padding: 8px 16px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 13px; transition: 0.15s; }
  .tab.active { background: #1f2937; color: var(--text); border-color: var(--true); }
  .controls { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; background: var(--panel); border: 1px solid var(--border); padding: 10px 14px; border-radius: 10px; margin-bottom: 14px; }
  .controls label { font-size: 12px; color: var(--muted); display: flex; align-items: center; gap: 6px; }
  select, input[type=range] { background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; font-size: 12px; }
  button.btn { background: #21262d; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 12px; cursor: pointer; font-weight: 600; font-size: 12px; }
  button.btn:hover { border-color: var(--true); }
  button.btn.primary { background: #238636; border-color: #2ea043; }
  button.btn.accent { background: #6e40c9; border-color: #8957e5; }
  .grid-2 { display: grid; grid-template-columns: 1.35fr 1fr; gap: 14px; }
  .grid-equal { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; }
  .card-title { font-size: 13px; font-weight: 700; margin-bottom: 8px; display: flex; justify-content: space-between; align-items: center; }
  canvas { width: 100%; height: auto; display: block; border-radius: 8px; background: #0b0f14; }
  .metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 14px; }
  .metric { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  .metric .k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }
  .metric .v { font-size: 18px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .hidden { display: none !important; }
  .edges-grid { display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; margin-top: 10px; }
  .edge-box { background: #0b0f14; border: 1px solid var(--border); border-radius: 8px; padding: 4px; text-align: center; font-size: 10px; color: var(--muted); }
  @media (max-width: 900px) { .grid-2, .grid-equal, .metrics { grid-template-columns: 1fr; } .edges-grid { grid-template-columns: repeat(3, 1fr); } }
</style>
</head>
<body>
<header>
  <h1><span>mlx-KANs</span> Real-Time Studio: сравнение KAN и MLP</h1>
  <div class="badge" id="devBadge">Подключение к Apple Silicon...</div>
</header>

<div class="tabs">
  <button class="tab active" data-mode="1d" onclick="switchMode('1d')">1. 1D Гонка функций (KAN vs MLP)</button>
  <button class="tab" data-mode="2d" onclick="switchMode('2d')">2. 2D Спирали и границы решений</button>
  <button class="tab" data-mode="speed" onclick="switchMode('speed')">3. Live Speedometer (Metal vs AMX vs LUT)</button>
</div>

<div class="controls">
  <button class="btn primary" id="btnToggle" onclick="sendCmd({action:'toggle'})">Пауза</button>
  <button class="btn" onclick="sendCmd({action:'reset'})">Сбросить</button>
  <label id="ctrlVariant">Семейство KAN:
    <select id="selVariant" onchange="applyConfig(true)">
      <option value="bspline" selected>BSplineKAN</option>
      <option value="fast">FastKAN (RBF)</option>
      <option value="faster">FasterKAN (RSWAF)</option>
      <option value="relu">ReLU-KAN</option>
      <option value="legendre">LegendreKAN</option>
      <option value="cheby1">ChebyKAN</option>
      <option value="fourier">FourierKAN</option>
      <option value="wav">WavKAN (Morlet)</option>
    </select>
  </label>
  <label id="ctrlFunc">Функция:
    <select id="selFunc" onchange="applyConfig(true)">
      <option value="chirp" selected>Многочастотная волна</option>
      <option value="step">Резкие ступеньки</option>
      <option value="peaks">Три узких пика</option>
      <option value="sin_poly">sin(3πx) + 0.5x³</option>
    </select>
  </label>
  <label id="ctrlDs" class="hidden">Датасет:
    <select id="selDs" onchange="applyConfig(true)">
      <option value="spirals" selected>Две спирали</option>
      <option value="circles">Концентрические кольца</option>
      <option value="checker">Шахматная доска</option>
    </select>
  </label>
  <label id="ctrlBatch" class="hidden">Размер батча B = <b id="lblBatch">16</b>:
    <input type="range" id="rngBatch" min="0" max="7" value="4" oninput="onBatchSlider(this.value)" />
  </label>
  <button class="btn accent" id="btnExtend" onclick="sendCmd({action:'extend_grid'})">Уточнить сетку (extend_grid +4)</button>
</div>

<!-- VIEW 1D -->
<div id="view1d">
  <div class="metrics">
    <div class="metric"><div class="k">Шаг обучения</div><div class="v" id="m1Step">0</div></div>
    <div class="metric"><div class="k" style="color:var(--kan)">KAN MSE ↓</div><div class="v" style="color:var(--kan)" id="m1KanMse">—</div></div>
    <div class="metric"><div class="k" style="color:var(--mlp)">MLP MSE ↓</div><div class="v" style="color:var(--mlp)" id="m1MlpMse">—</div></div>
    <div class="metric"><div class="k">Параметры (KAN / MLP)</div><div class="v" id="m1Params">—</div></div>
  </div>
  <div class="grid-2">
    <div class="card">
      <div class="card-title">
        <span>Живая аппроксимация f(x)</span>
        <span style="font-size:11px;color:var(--muted)">— <b style="color:var(--true)">Истина</b> &nbsp; — <b style="color:var(--kan)">KAN</b> &nbsp; — <b style="color:var(--mlp)">MLP</b></span>
      </div>
      <canvas id="cv1dFunc" width="700" height="330"></canvas>
    </div>
    <div class="card">
      <div class="card-title">
        <span>История MSE (лог. шкала)</span>
        <span id="m1GridTag" style="font-size:11px;color:var(--violet)">G = 6</span>
      </div>
      <canvas id="cv1dLoss" width="520" height="330"></canvas>
    </div>
  </div>
  <div class="card" style="margin-top:14px">
    <div class="card-title"><span>Живые одномерные активации φ(0 → j)(x) на рёбрах 1-го слоя KAN</span><span style="font-size:11px;color:var(--muted)">Меняются на каждом шаге обучения</span></div>
    <div class="edges-grid" id="edgesGrid"></div>
  </div>
</div>

<!-- VIEW 2D -->
<div id="view2d" class="hidden">
  <div class="metrics">
    <div class="metric"><div class="k">Шаг обучения</div><div class="v" id="m2Step">0</div></div>
    <div class="metric"><div class="k" style="color:var(--kan)">KAN Accuracy ↑</div><div class="v" style="color:var(--kan)" id="m2KanAcc">—</div></div>
    <div class="metric"><div class="k" style="color:var(--mlp)">MLP Accuracy ↑</div><div class="v" style="color:var(--mlp)" id="m2MlpAcc">—</div></div>
    <div class="metric"><div class="k">Параметры (KAN / MLP)</div><div class="v" id="m2Params">—</div></div>
  </div>
  <div class="grid-equal">
    <div class="card">
      <div class="card-title"><span style="color:var(--kan)" id="t2Kan">mlx-KANs</span><span id="s2Kan" style="font-size:12px;color:var(--muted)"></span></div>
      <canvas id="cv2dKan" width="440" height="440"></canvas>
    </div>
    <div class="card">
      <div class="card-title"><span style="color:var(--mlp)">MLP (SiLU, 2→24→24→1)</span><span id="s2Mlp" style="font-size:12px;color:var(--muted)"></span></div>
      <canvas id="cv2dMlp" width="440" height="440"></canvas>
    </div>
  </div>
</div>

<!-- VIEW SPEED -->
<div id="viewSpeed" class="hidden">
  <div class="metrics">
    <div class="metric"><div class="k" style="color:var(--kan)">CPU AMX (BSpline)</div><div class="v" style="color:var(--kan)" id="spAmx">—</div></div>
    <div class="metric"><div class="k" style="color:var(--violet)">BakedLUT (NEON)</div><div class="v" style="color:var(--violet)" id="spLutN">—</div></div>
    <div class="metric"><div class="k" style="color:var(--true)">Metal GPU (BSpline)</div><div class="v" style="color:var(--true)" id="spMetal">—</div></div>
    <div class="metric"><div class="k" style="color:var(--mlp)">MLX MLP (SiLU)</div><div class="v" style="color:var(--mlp)" id="spMlp">—</div></div>
  </div>
  <div class="card">
    <div class="card-title"><span>Задержка прямого прохода KAN [64 → 128 → 64] в реальном времени (мс, меньше лучше)</span><span id="spBatchTag" style="color:var(--true)">B = 16</span></div>
    <canvas id="cvSpeed" width="1100" height="360"></canvas>
  </div>
</div>

<script>
const BATCHES = [1, 2, 4, 8, 16, 32, 64, 128];
let curMode = "1d";

// Инициализация 6 мини-канвасов для рёбер
const edgesGrid = document.getElementById("edgesGrid");
const edgeCanvases = [];
for (let i = 0; i < 6; i++) {
  const box = document.createElement("div");
  box.className = "edge-box";
  const cv = document.createElement("canvas");
  cv.width = 160; cv.height = 80;
  const lbl = document.createElement("div");
  lbl.textContent = `φ(0 → ${i})`;
  box.appendChild(cv); box.appendChild(lbl);
  edgesGrid.appendChild(box);
  edgeCanvases.push(cv);
}

function sendCmd(obj) {
  fetch("/api/cmd", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(obj) });
}

function switchMode(mode) {
  curMode = mode;
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.dataset.mode === mode));
  document.getElementById("view1d").classList.toggle("hidden", mode !== "1d");
  document.getElementById("view2d").classList.toggle("hidden", mode !== "2d");
  document.getElementById("viewSpeed").classList.toggle("hidden", mode !== "speed");
  document.getElementById("ctrlFunc").classList.toggle("hidden", mode !== "1d");
  document.getElementById("ctrlDs").classList.toggle("hidden", mode !== "2d");
  document.getElementById("ctrlVariant").classList.toggle("hidden", mode === "speed");
  document.getElementById("btnExtend").classList.toggle("hidden", mode !== "1d");
  document.getElementById("ctrlBatch").classList.toggle("hidden", mode !== "speed");
  applyConfig(true);
}

function applyConfig(reinit) {
  const b = BATCHES[parseInt(document.getElementById("rngBatch").value, 10)];
  const payload = {
    action: "config",
    mode: curMode,
    variant: document.getElementById("selVariant").value,
    func_name: document.getElementById("selFunc").value,
    ds_name: document.getElementById("selDs").value,
    speed_batch: b,
    reinit: reinit
  };
  if (reinit) {
    payload.grid_size = 6;
  }
  sendCmd(payload);
}

function onBatchSlider(idx) {
  const b = BATCHES[parseInt(idx, 10)];
  document.getElementById("lblBatch").textContent = b;
  applyConfig(false);
}

const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const fmtExp = (v, d = 2) => isNum(v) ? v.toExponential(d) : "N/A";
const fmtFix = (v, d = 3) => isNum(v) ? v.toFixed(d) : "N/A";
const fmtPct = (v, d = 1) => isNum(v) ? (v * 100).toFixed(d) + "%" : "N/A";

function draw1D(d) {
  document.getElementById("m1Step").textContent = d.step;
  document.getElementById("m1KanMse").textContent = fmtExp(d.mse_kan, 2);
  document.getElementById("m1MlpMse").textContent = fmtExp(d.mse_mlp, 2);
  document.getElementById("m1Params").textContent = `${d.kan_params} / ${d.mlp_params}`;
  document.getElementById("m1GridTag").textContent = `${d.variant.toUpperCase()} | G=${d.grid_size} | ${fmtFix(d.kan_step_ms, 2)}ms vs ${fmtFix(d.mlp_step_ms, 2)}ms`;
  document.getElementById("btnExtend").disabled = (d.variant !== "bspline");

  // 1. График функции
  const cv = document.getElementById("cv1dFunc");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, pad = 34;
  ctx.clearRect(0, 0, W, H);
  // Сетка
  ctx.strokeStyle = "#1f2733"; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad + (H - 2*pad) * i / 4;
    ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(W - pad, y); ctx.stroke();
  }
  const allY = (d.y_true || []).filter(isNum);
  let ymin = (allY.length ? Math.min(...allY) : -1) - 0.35;
  let ymax = (allY.length ? Math.max(...allY) : 1) + 0.35;
  if (!(ymax > ymin)) { ymin = -1; ymax = 1; }
  const mapX = (x) => pad + (x + 1) * 0.5 * (W - 2*pad);
  const mapY = (y) => H - pad - ((y - ymin) / (ymax - ymin)) * (H - 2*pad);

  function plotCurve(ys, color, lw, dash=[]) {
    ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.setLineDash(dash);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < ys.length; i++) {
      if (!isNum(d.x[i]) || !isNum(ys[i])) { started = false; continue; }
      const px = mapX(d.x[i]), py = mapY(ys[i]);
      if (!started) { ctx.moveTo(px, py); started = true; } else { ctx.lineTo(px, py); }
    }
    ctx.stroke(); ctx.restore();
  }
  plotCurve(d.y_true, "#58a6ff", 2.2, [6, 5]);
  plotCurve(d.y_mlp, "#ffa657", 2.4);
  plotCurve(d.y_kan, "#3fb950", 2.8);

  // 2. График лосса (лог. шкала)
  const cvL = document.getElementById("cv1dLoss");
  const cL = cvL.getContext("2d");
  const WL = cvL.width, HL = cvL.height;
  cL.clearRect(0, 0, WL, HL);
  const hk = d.hist_kan || [], hm = d.hist_mlp || [];
  const finiteHist = hk.concat(hm).filter(isNum);
  if (hk.length > 1 && finiteHist.length > 0) {
    const logs = finiteHist.map(v => Math.log10(Math.max(v, 1e-7)));
    const lmin = Math.min(...logs) - 0.2, lmax = Math.max(...logs) + 0.2;
    const lx = (i) => pad + (i / Math.max(1, hk.length - 1)) * (WL - 2*pad);
    const ly = (v) => HL - pad - ((Math.log10(Math.max(v, 1e-7)) - lmin) / (lmax - lmin)) * (HL - 2*pad);

    cL.strokeStyle = "#1f2733"; cL.lineWidth = 1;
    for (let p = Math.ceil(lmin); p <= Math.floor(lmax); p++) {
      const yy = HL - pad - ((p - lmin) / (lmax - lmin)) * (HL - 2*pad);
      cL.beginPath(); cL.moveTo(pad, yy); cL.lineTo(WL - pad, yy); cL.stroke();
      cL.fillStyle = "#8b949e"; cL.font = "10px monospace";
      cL.fillText(`1e${p}`, 4, yy + 3);
    }
    for (const ev of d.grid_events || []) {
      const xx = lx(ev);
      cL.strokeStyle = "#d2a8ff"; cL.setLineDash([4,4]);
      cL.beginPath(); cL.moveTo(xx, pad); cL.lineTo(xx, HL - pad); cL.stroke();
      cL.setLineDash([]);
    }
    const drawH = (arr, col) => {
      cL.strokeStyle = col; cL.lineWidth = 2.4; cL.beginPath();
      let started = false;
      arr.forEach((v, i) => {
        if (!isNum(v)) { started = false; return; }
        const x = lx(i), y = ly(v);
        if (!started) { cL.moveTo(x, y); started = true; } else { cL.lineTo(x, y); }
      });
      cL.stroke();
    };
    drawH(hm, "#ffa657");
    drawH(hk, "#3fb950");
  }

  // 3. Живые рёбра
  (d.edges || []).forEach((vals, idx) => {
    const ec = edgeCanvases[idx]; if (!ec) return;
    const ectx = ec.getContext("2d");
    const ew = ec.width, eh = ec.height;
    ectx.clearRect(0, 0, ew, eh);
    const fin = (vals || []).filter(isNum);
    if (!fin.length) return;
    const mn = Math.min(...fin), mxv = Math.max(...fin);
    const span = Math.max(1e-4, mxv - mn);
    ectx.strokeStyle = "#3fb950"; ectx.lineWidth = 2; ectx.beginPath();
    let started = false;
    vals.forEach((v, i) => {
      if (!isNum(v)) { started = false; return; }
      const x = 6 + (i / Math.max(1, vals.length - 1)) * (ew - 12);
      const y = eh - 8 - ((v - mn) / span) * (eh - 16);
      if (!started) { ectx.moveTo(x, y); started = true; } else { ectx.lineTo(x, y); }
    });
    ectx.stroke();
  });
}

function drawHeatmap(canvasId, z, res, ptsX, ptsY, ptsC) {
  const cv = document.getElementById(canvasId);
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  const cw = W / res, ch = H / res;
  for (let row = 0; row < res; row++) {
    for (let col = 0; col < res; col++) {
      const p = z[row * res + col];
      if (!isNum(p)) {
        ctx.fillStyle = "#1f2733";
      } else {
        // Синий (0) -> Тёмный (0.5) -> Коралловый (1)
        const r = Math.round(35 + 205 * p);
        const g = Math.round(70 + 35 * (1 - Math.abs(p - 0.5) * 2));
        const b = Math.round(230 - 175 * p);
        ctx.fillStyle = `rgb(${r},${g},${b})`;
      }
      ctx.fillRect(col * cw, (res - 1 - row) * ch, Math.ceil(cw), Math.ceil(ch));
    }
  }
  for (let i = 0; i < ptsX.length; i++) {
    if (!isNum(ptsX[i]) || !isNum(ptsY[i])) continue;
    const px = ((ptsX[i] + 1.2) / 2.4) * W;
    const py = (1 - (ptsY[i] + 1.2) / 2.4) * H;
    ctx.beginPath(); ctx.arc(px, py, 3.1, 0, Math.PI * 2);
    ctx.fillStyle = ptsC[i] === 0 ? "#58a6ff" : "#ff7b72";
    ctx.fill();
    ctx.strokeStyle = "#0d1117"; ctx.lineWidth = 1; ctx.stroke();
  }
}

function draw2D(d) {
  document.getElementById("m2Step").textContent = d.step;
  document.getElementById("m2KanAcc").textContent = fmtPct(d.acc_kan, 1);
  document.getElementById("m2MlpAcc").textContent = fmtPct(d.acc_mlp, 1);
  document.getElementById("m2Params").textContent = `${d.kan_params} / ${d.mlp_params}`;
  document.getElementById("t2Kan").textContent = `mlx-KANs (${d.variant.toUpperCase()}, 2→10→1)`;
  document.getElementById("s2Kan").textContent = `${fmtPct(d.acc_kan, 1)} | ${d.kan_params} params`;
  document.getElementById("s2Mlp").textContent = `${fmtPct(d.acc_mlp, 1)} | ${d.mlp_params} params`;
  drawHeatmap("cv2dKan", d.z_kan, d.grid_res, d.pts_x, d.pts_y, d.pts_c);
  drawHeatmap("cv2dMlp", d.z_mlp, d.grid_res, d.pts_x, d.pts_y, d.pts_c);
}

function drawSpeed(d) {
  const c = d.current || {};
  document.getElementById("spAmx").textContent = fmtFix(c.amx_ms, 3) + " ms";
  document.getElementById("spLutN").textContent = fmtFix(c.lut_neon_ms, 3) + " ms";
  document.getElementById("spMetal").textContent = fmtFix(c.metal_ms, 3) + " ms";
  document.getElementById("spMlp").textContent = fmtFix(c.mlp_ms, 3) + " ms";
  document.getElementById("spBatchTag").textContent = `B = ${d.batch} | ${d.device}`;

  const cv = document.getElementById("cvSpeed");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, pad = 42;
  ctx.clearRect(0, 0, W, H);
  const hist = d.history || [];
  if (hist.length < 2) return;
  const vals = hist.flatMap(h => [h.metal_ms, h.lut_metal_ms, h.amx_ms, h.lut_neon_ms, h.mlp_ms]).filter(isNum);
  const maxVal = (vals.length ? Math.max(...vals) : 1.0) * 1.15 || 1.0;

  ctx.strokeStyle = "#1f2733"; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad + (H - 2*pad) * i / 4;
    ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(W - pad, y); ctx.stroke();
    ctx.fillStyle = "#8b949e"; ctx.font = "11px monospace";
    ctx.fillText((maxVal * (1 - i/4)).toFixed(2) + "ms", 4, y + 4);
  }

  const series = [
    ["metal_ms", "#58a6ff", "Metal GPU (BSpline)"],
    ["lut_metal_ms", "#79c0ff", "BakedLUT (Metal)"],
    ["amx_ms", "#3fb950", "CPU AMX (BSpline)"],
    ["lut_neon_ms", "#d2a8ff", "BakedLUT (NEON)"],
    ["mlp_ms", "#ffa657", "MLX MLP (SiLU)"],
  ];
  series.forEach(([key, color, label], idx) => {
    ctx.strokeStyle = color; ctx.lineWidth = 2.5; ctx.beginPath();
    let started = false;
    hist.forEach((h, i) => {
      if (!isNum(h[key])) { started = false; return; }
      const x = pad + (i / (hist.length - 1)) * (W - 2*pad);
      const y = H - pad - (h[key] / maxVal) * (H - 2*pad);
      if (!started) { ctx.moveTo(x, y); started = true; } else { ctx.lineTo(x, y); }
    });
    ctx.stroke();
    ctx.fillStyle = color; ctx.font = "bold 12px sans-serif";
    ctx.fillText(`● ${label}`, pad + idx * 185, 22);
  });
}

// Подписка на поток Server-Sent Events
const es = new EventSource("/api/stream");
es.onmessage = (ev) => {
  try {
    const d = JSON.parse(ev.data);
    document.getElementById("btnToggle").textContent = d.running ? "Пауза" : "Продолжить";
    if (d.mode === "1d") draw1D(d);
    else if (d.mode === "2d") draw2D(d);
    else if (d.mode === "speed") drawSpeed(d);
  } catch (err) {
    console.error("SSE render error:", err);
  }
};
fetch("/api/info").then(r => r.json()).then(info => {
  document.getElementById("devBadge").textContent = `mlx-KANs v${info.version} • ${info.device_name} (SIMD=${info.simd_width})`;
});
</script>
</body>
</html>
"""


def make_handler(engine: RealtimeEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return  # тихий лог

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/" or path == "/index.html":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/info":
                body = json.dumps({
                    "version": mlx_kans.__version__,
                    "device_name": engine.device_info["device_name"],
                    "simd_width": engine.device_info["simd_width"],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                last_seq = -1
                try:
                    while not engine.stop_event.is_set():
                        with engine.frame_cond:
                            engine.frame_cond.wait_for(
                                lambda seq=last_seq: engine.frame_seq != seq or engine.stop_event.is_set(),
                                timeout=1.0,
                            )
                            frame_json = engine.latest_frame_json
                            seq = engine.frame_seq
                        if frame_json is not None and seq != last_seq:
                            last_seq = seq
                            msg = b"data: " + frame_json + b"\n\n"
                            self.wfile.write(msg)
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                return
            self.send_error(404)

        def do_POST(self) -> None:
            if urlparse(self.path).path == "/api/cmd":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self.send_error(400, "Invalid Content-Length")
                    return
                if length < 0 or length > 65536:
                    self.send_error(400, "Content-Length out of range")
                    return
                try:
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    cmd = _validate_cmd(json.loads(raw.decode("utf-8")))
                except (ValueError, UnicodeDecodeError) as exc:
                    self.send_error(400, f"Invalid command payload: {exc}")
                    return
                engine.send_cmd(cmd)
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404)

    return Handler


class QuietThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        return  # не засорять терминал при закрытии SSE-соединения браузером


def main() -> None:
    parser = argparse.ArgumentParser(description="mlx-KANs Real-Time Web Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    engine = RealtimeEngine()
    server = QuietThreadingHTTPServer((args.host, args.port), make_handler(engine))
    url = f"http://{args.host}:{args.port}"
    print(f"mlx-KANs Real-Time Studio запущен на {url}")
    print("Нажмите Ctrl+C для остановки.")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановка сервера...")
    finally:
        engine.stop_event.set()
        with engine.frame_cond:
            engine.frame_cond.notify_all()
        server.server_close()


if __name__ == "__main__":
    main()
