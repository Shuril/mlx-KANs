"""Python interface to the native C / ARM64 NEON / Objective-C Metal engine (_mlx_kans_c)."""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import numpy as np

try:
    from . import _mlx_kans_c  # type: ignore[attr-defined]
except ImportError as exc:
    raise ImportError(
        "The compiled C extension 'mlx_kans._mlx_kans_c' is not built or could not be loaded. "
        "Rebuild it with `pip install -e . --no-build-isolation` or `python3 setup.py build_ext --inplace`."
    ) from exc

ACT_NAME_TO_ID = {
    None: 0,
    "none": 0,
    "silu": 1,
    "gelu": 2,
    "tanh": 3,
    "relu": 4,
    "identity": 5,
}

POLY_NAME_TO_ID = {
    "cheby1": 0,
    "chebyshev": 0,
    "cheby2": 1,
    "jacobi": 2,
    "legendre": 2,
    "gegenbauer": 7,
    "hermite_prob": 3,
    "hermite": 3,
    "hermite_phys": 4,
    "laguerre": 5,
    "bernstein": 6,
}

WAVELET_NAME_TO_ID = {
    "mexican_hat": 0,
    "ricker": 0,
    "morlet": 1,
    "dog": 2,
    "shannon": 3,
}


def _is_transform_eval_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("transform", "compile", "vmap", "tracer", "grad", "vjp", "jvp"))


def _to_f32_np(arr: Any) -> np.ndarray:
    if isinstance(arr, mx.array):
        try:
            if arr.dtype != mx.float32:
                arr = arr.astype(mx.float32, stream=mx.cpu)
            mx.eval(arr)
        except Exception as exc:
            if _is_transform_eval_error(exc):
                raise RuntimeError(
                    "AMX / native C backend is inference-only and cannot be used inside "
                    "MLX autograd transformations (grad / value_and_grad). "
                    "Use backend='auto' or 'metal' for training."
                ) from exc
            raise
        arr = np.asarray(arr)
    else:
        arr = np.asarray(arr, dtype=np.float32)
    if arr.dtype == np.float32 and arr.flags.c_contiguous and arr.flags.aligned:
        return arr
    return np.array(arr, dtype=np.float32, order="C", copy=True)


def _fast_f32_np(arr: Any) -> np.ndarray:
    if isinstance(arr, np.ndarray) and arr.dtype == np.float32 and arr.flags.c_contiguous and arr.flags.aligned:
        return arr
    return _to_f32_np(arr)


def _act_id(base_act: str | None) -> int:
    if base_act not in ACT_NAME_TO_ID:
        raise ValueError(f"Unknown base_act '{base_act}'.")
    return ACT_NAME_TO_ID[base_act]


def _flatten_x_np(x: Any) -> tuple[np.ndarray, tuple[int, ...]]:
    x_np = _fast_f32_np(x)
    if x_np.ndim < 1:
        raise ValueError(f"Expected input with ndim >= 1, got shape {x_np.shape}.")
    orig = x_np.shape
    if x_np.ndim != 2:
        x_np = x_np.reshape(-1, orig[-1])
    return x_np, orig


_F32_TINY = float(np.finfo(np.float32).tiny)


def _validate_lut_f32_range(x_min: float, x_max: float, lut_size: int) -> None:
    if lut_size < 2 or lut_size > (1 << 24) + 1:
        raise ValueError(f"lut_size must be in [2, {(1 << 24) + 1}], got {lut_size}.")
    lo_f, hi_f = float(x_min), float(x_max)
    if not (math.isfinite(lo_f) and math.isfinite(hi_f) and hi_f > lo_f):
        raise ValueError(f"x_min ({x_min}) and x_max ({x_max}) must be finite with x_max > x_min.")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        lo32 = float(np.float32(lo_f))
        hi32 = float(np.float32(hi_f))
        x_mid32 = float(np.float32(0.5 * (lo32 + hi32)))
        scale32 = float(np.float32(float(lut_size - 1) / (hi32 - lo32))) if hi32 > lo32 else float("inf")
    if not (
        math.isfinite(lo32)
        and math.isfinite(hi32)
        and hi32 > lo32
        and math.isfinite(x_mid32)
        and math.isfinite(scale32)
        and scale32 >= _F32_TINY
    ):
        raise ValueError(f"LUT range ({x_min}, {x_max}) with L={lut_size} is not representable in float32.")


def _validate_bspline_grid_np(g_np: np.ndarray, D_in: int, G: int, k: int) -> None:
    if g_np.shape != (D_in, G + 2 * k + 1):
        raise ValueError(f"grid shape {g_np.shape} expected ({D_in}, {G + 2 * k + 1}).")
    if not np.all(np.isfinite(g_np)):
        raise ValueError("grid must contain only finite float32 values.")
    if np.any(g_np[:, 1:] < g_np[:, :-1]):
        raise ValueError("grid knots must be non-decreasing along each input dimension.")
    if not np.all(g_np[:, G + k] > g_np[:, k]):
        raise ValueError("grid must have a non-degenerate active domain (t[G+k] > t[k]).")


def metal_device_info() -> dict[str, Any]:
    """Return Apple Silicon Metal GPU properties directly from Metal framework."""
    return _mlx_kans_c.metal_device_info()


def bspline_basis_cpu(
    x: np.ndarray | mx.array,
    grid: np.ndarray | mx.array,
    G: int,
    k: int,
) -> np.ndarray:
    """Evaluate B-spline basis [B, D_in, G + k] using the C engine."""
    if G < 1 or k < 1 or k > 15:
        raise ValueError(f"G must be >= 1 and k in [1, 15], got G={G}, k={k}.")
    x_np = _to_f32_np(x)
    g_np = _to_f32_np(grid)
    if x_np.ndim != 2:
        raise ValueError(f"x must be 2D [B, D_in], got shape {x_np.shape}.")
    B, D_in = x_np.shape
    if D_in < 1:
        raise ValueError(f"Input feature dim must be >= 1, got {D_in}.")
    _validate_bspline_grid_np(g_np, D_in, G, k)
    if B == 0:
        return np.empty((0, D_in, G + k), dtype=np.float32)
    out = np.empty((B, D_in, G + k), dtype=np.float32)
    _mlx_kans_c.bspline_basis_cpu(x_np, g_np, out, int(B), int(D_in), int(G), int(k))
    return out


def compute_adaptive_grid(
    x: np.ndarray | mx.array,
    G: int,
    k: int,
    grid_eps: float = 0.02,
    margin: float = 0.01,
) -> mx.array:
    """Compute adaptive quantile+uniform B-spline knot grid [D_in, G + 2*k + 1] in C."""
    if G < 1 or k < 1 or k > 15:
        raise ValueError(f"G must be >= 1 and k in [1, 15], got G={G}, k={k}.")
    if not (math.isfinite(float(grid_eps)) and 0.0 <= float(grid_eps) <= 1.0):
        raise ValueError(f"grid_eps must be finite and in [0, 1], got {grid_eps}.")
    if not (math.isfinite(float(margin)) and float(margin) >= 0.0):
        raise ValueError(f"margin must be finite and >= 0, got {margin}.")
    x_np = _to_f32_np(x)
    if x_np.ndim < 2:
        raise ValueError(f"x must have ndim >= 2, got shape {x_np.shape}.")
    if x_np.ndim > 2:
        x_np = x_np.reshape(-1, x_np.shape[-1])
    B, D_in = x_np.shape
    if B < 1 or D_in < 1:
        raise ValueError(f"x must be non-empty with B >= 1 and D_in >= 1, got shape {x_np.shape}.")
    out_grid = np.empty((D_in, G + 2 * k + 1), dtype=np.float32)
    _mlx_kans_c.compute_adaptive_grid(
        x_np, out_grid, int(B), int(D_in), int(G), int(k), float(grid_eps), float(margin)
    )
    return mx.array(out_grid)


def fit_bspline_coeffs(
    x: np.ndarray | mx.array,
    y_spline: np.ndarray | mx.array,
    new_grid: np.ndarray | mx.array,
    G_new: int,
    k: int,
    ridge_lambda: float = 1e-5,
) -> mx.array:
    """Refit B-spline coefficients [D_out, D_in, G_new + k] via fp64 Cholesky in C."""
    if G_new < 1 or k < 1 or k > 15:
        raise ValueError(f"G_new must be >= 1 and k in [1, 15], got G_new={G_new}, k={k}.")
    if not (math.isfinite(float(ridge_lambda)) and float(ridge_lambda) >= 0.0):
        raise ValueError(f"ridge_lambda must be finite and >= 0, got {ridge_lambda}.")
    x_np = _to_f32_np(x)
    if x_np.ndim < 2:
        raise ValueError(f"x must have ndim >= 2, got shape {x_np.shape}.")
    if x_np.ndim > 2:
        x_np = x_np.reshape(-1, x_np.shape[-1])
    y_np = _to_f32_np(y_spline)
    if y_np.ndim < 3:
        raise ValueError(f"y_spline must have ndim >= 3, got shape {y_np.shape}.")
    if y_np.ndim > 3:
        y_np = y_np.reshape(-1, y_np.shape[-2], y_np.shape[-1])
    g_np = _to_f32_np(new_grid)
    B, D_in = x_np.shape
    if B < 1 or D_in < 1:
        raise ValueError(f"x must be non-empty with B >= 1 and D_in >= 1, got shape {x_np.shape}.")
    if y_np.shape[0] != B or y_np.shape[1] != D_in or y_np.shape[2] < 1:
        raise ValueError(f"y_spline shape {y_np.shape} incompatible with x shape {x_np.shape}.")
    _validate_bspline_grid_np(g_np, D_in, G_new, k)
    D_out = y_np.shape[-1]
    out_coef = np.empty((D_out, D_in, G_new + k), dtype=np.float32)
    _mlx_kans_c.fit_bspline_coeffs(
        x_np, y_np, g_np, out_coef,
        int(B), int(D_in), int(D_out), int(G_new), int(k), float(ridge_lambda)
    )
    return mx.array(out_coef)


def fit_symbolic_1d(
    x: np.ndarray | mx.array,
    y: np.ndarray | mx.array,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Fit top-k analytic symbolic functions y ~= a * f(b*x + c) + d in C."""
    x_np = _to_f32_np(x).reshape(-1)
    y_np = _to_f32_np(y).reshape(-1)
    if x_np.shape != y_np.shape:
        raise ValueError(f"x and y must have identical lengths, got {x_np.shape} and {y_np.shape}.")
    return _mlx_kans_c.fit_symbolic_1d(x_np, y_np, int(top_k))


def edge_importance(y_edges: np.ndarray | mx.array) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-edge L1 and L2 importance norms [D_out, D_in] using ARM64 NEON."""
    ye = _to_f32_np(y_edges)
    if ye.ndim != 3:
        raise ValueError(f"y_edges must be 3D [B, D_out, D_in], got shape {ye.shape}.")
    B, D_out, D_in = ye.shape
    if B < 1 or D_out < 1 or D_in < 1:
        raise ValueError(f"edge_importance: dimensions must be positive, got shape {ye.shape}.")
    l1 = np.empty((D_out, D_in), dtype=np.float32)
    l2 = np.empty((D_out, D_in), dtype=np.float32)
    _mlx_kans_c.edge_importance(ye, l1, l2, int(B), int(D_out), int(D_in))
    return l1, l2


def lut_eval_cpu(
    x: np.ndarray | mx.array,
    lut: np.ndarray | mx.array,
    bias: np.ndarray | mx.array | None,
    x_min: float,
    x_max: float,
) -> np.ndarray:
    """Evaluate baked piecewise-linear LUT on CPU.

    Uses output-major Direct C layout: ``lut`` has shape ``[D_out, D_in, lut_size]``
    (transpose of AMX/MLX ``[D_in, lut_size, D_out]`` via ``lut.transpose(2, 0, 1)``).
    """
    x_np = _to_f32_np(x)
    lut_np = _to_f32_np(lut)
    b_np = _to_f32_np(bias) if bias is not None else None
    if x_np.ndim != 2 or lut_np.ndim != 3:
        raise ValueError(f"Expected 2D x and 3D lut, got {x_np.shape} and {lut_np.shape}.")
    B, D_in = x_np.shape
    D_out, lut_in, lut_size = lut_np.shape
    if D_in < 1 or D_out < 1:
        raise ValueError(f"D_in and D_out must be >= 1, got D_in={D_in}, D_out={D_out}.")
    if lut_in != D_in:
        raise ValueError(f"lut dim 1 ({lut_in}) != x dim 1 ({D_in}).")
    if b_np is not None and b_np.shape != (D_out,):
        raise ValueError(f"bias shape {b_np.shape} expected ({D_out},).")
    _validate_lut_f32_range(x_min, x_max, lut_size)
    if B == 0:
        return np.empty((0, D_out), dtype=np.float32)
    y = np.empty((B, D_out), dtype=np.float32)
    _mlx_kans_c.lut_eval_cpu(
        x_np, lut_np, b_np, y, int(B), int(D_in), int(D_out), int(lut_size),
        float(x_min), float(x_max)
    )
    return y


def metal_bspline_forward(
    x: np.ndarray | mx.array,
    grid: np.ndarray | mx.array,
    w_spl: np.ndarray | mx.array,
    w_base: np.ndarray | mx.array | None,
    bias: np.ndarray | mx.array | None,
    G: int,
    k: int,
    base_act: str | None = "silu",
) -> np.ndarray:
    """Direct Objective-C/Metal GPU execution of B-spline KAN forward.

    Uses output-major Direct Metal layout: ``w_spl`` has shape ``[D_out, D_in, G + k]``
    and ``w_base`` has shape ``[D_out, D_in]`` (as opposed to AMX/MLX ``[D_in, K, D_out]``).
    """
    if G < 1 or k < 1 or k > 15:
        raise ValueError(f"G must be >= 1 and k in [1, 15], got G={G}, k={k}.")
    act_id_val = _act_id(base_act)
    x_np = _to_f32_np(x)
    g_np = _to_f32_np(grid)
    ws_np = _to_f32_np(w_spl)
    wb_np = _to_f32_np(w_base) if w_base is not None else None
    b_np = _to_f32_np(bias) if bias is not None else None
    if x_np.ndim != 2 or ws_np.ndim != 3:
        raise ValueError(f"Expected 2D x and 3D w_spl, got {x_np.shape} and {ws_np.shape}.")
    B, D_in = x_np.shape
    D_out = ws_np.shape[0]
    if D_in < 1 or D_out < 1:
        raise ValueError(f"D_in and D_out must be >= 1, got D_in={D_in}, D_out={D_out}.")
    if ws_np.shape != (D_out, D_in, G + k):
        raise ValueError(f"w_spl shape {ws_np.shape} expected ({D_out}, {D_in}, {G + k}).")
    _validate_bspline_grid_np(g_np, D_in, G, k)
    if wb_np is not None and wb_np.shape != (D_out, D_in):
        raise ValueError(f"w_base shape {wb_np.shape} expected ({D_out}, {D_in}).")
    if b_np is not None and b_np.shape != (D_out,):
        raise ValueError(f"bias shape {b_np.shape} expected ({D_out},).")
    if B == 0:
        _mlx_kans_c.metal_device_info()
        return np.empty((0, D_out), dtype=np.float32)
    y = np.empty((B, D_out), dtype=np.float32)
    act_id = act_id_val if wb_np is not None else 0
    _mlx_kans_c.metal_bspline_forward(
        x_np, g_np, ws_np, wb_np, b_np, y,
        int(B), int(D_in), int(D_out), int(G), int(k), int(act_id)
    )
    return y


def metal_lut_forward(
    x: np.ndarray | mx.array,
    lut: np.ndarray | mx.array,
    bias: np.ndarray | mx.array | None,
    x_min: float,
    x_max: float,
) -> np.ndarray:
    """Direct Objective-C/Metal GPU execution of Baked-LUT KAN forward.

    Uses output-major Direct Metal layout: ``lut`` has shape ``[D_out, D_in, lut_size]``
    (transpose of AMX/MLX ``[D_in, lut_size, D_out]``).
    """
    x_np = _to_f32_np(x)
    lut_np = _to_f32_np(lut)
    b_np = _to_f32_np(bias) if bias is not None else None
    if x_np.ndim != 2 or lut_np.ndim != 3:
        raise ValueError(f"Expected 2D x and 3D lut, got {x_np.shape} and {lut_np.shape}.")
    B, D_in = x_np.shape
    D_out, lut_in, lut_size = lut_np.shape
    if D_in < 1 or D_out < 1:
        raise ValueError(f"D_in and D_out must be >= 1, got D_in={D_in}, D_out={D_out}.")
    if lut_in != D_in:
        raise ValueError(f"lut dim 1 ({lut_in}) != x dim 1 ({D_in}).")
    if b_np is not None and b_np.shape != (D_out,):
        raise ValueError(f"bias shape {b_np.shape} expected ({D_out},).")
    _validate_lut_f32_range(x_min, x_max, lut_size)
    if B == 0:
        _mlx_kans_c.metal_device_info()
        return np.empty((0, D_out), dtype=np.float32)
    y = np.empty((B, D_out), dtype=np.float32)
    _mlx_kans_c.metal_lut_forward(
        x_np, lut_np, b_np, y, int(B), int(D_in), int(D_out), int(lut_size),
        float(x_min), float(x_max)
    )
    return y


def metal_cheby_forward(
    x: np.ndarray | mx.array,
    coef: np.ndarray | mx.array,
    bias: np.ndarray | mx.array | None,
    kind: int = 1,
) -> np.ndarray:
    """Direct Objective-C/Metal GPU execution of Chebyshev KAN forward.

    Uses output-major Direct Metal layout: ``coef`` has shape ``[D_out, D_in, degree + 1]``
    (as opposed to AMX/MLX ``[D_in, degree + 1, D_out]``).
    """
    if kind not in (1, 2):
        raise ValueError(f"kind must be 1 or 2, got {kind}.")
    x_np = _to_f32_np(x)
    c_np = _to_f32_np(coef)
    b_np = _to_f32_np(bias) if bias is not None else None
    if x_np.ndim != 2 or c_np.ndim != 3:
        raise ValueError(f"Expected 2D x and 3D coef, got {x_np.shape} and {c_np.shape}.")
    B, D_in = x_np.shape
    D_out, c_in, K = c_np.shape
    if D_in < 1 or D_out < 1:
        raise ValueError(f"D_in and D_out must be >= 1, got D_in={D_in}, D_out={D_out}.")
    if c_in != D_in or K < 2:
        raise ValueError(f"coef shape {c_np.shape} incompatible with input dim {D_in}.")
    if b_np is not None and b_np.shape != (D_out,):
        raise ValueError(f"bias shape {b_np.shape} expected ({D_out},).")
    degree = K - 1
    if degree > 64:
        raise ValueError(f"degree must be in [1, 64], got {degree}.")
    if B == 0:
        _mlx_kans_c.metal_device_info()
        return np.empty((0, D_out), dtype=np.float32)
    y = np.empty((B, D_out), dtype=np.float32)
    _mlx_kans_c.metal_cheby_forward(
        x_np, c_np, b_np, y, int(B), int(D_in), int(D_out), int(degree), int(kind)
    )
    return y


def amx_bspline_forward(
    x: np.ndarray | mx.array,
    grid: np.ndarray | mx.array,
    w_spl: np.ndarray | mx.array,
    w_base: np.ndarray | mx.array | None,
    bias: np.ndarray | mx.array | None,
    G: int,
    k: int,
    base_act: str | None = "silu",
) -> np.ndarray:
    """B-Spline KAN forward via ARM64 NEON sparse Cox-de Boor + Apple AMX cblas_sgemm."""
    x_np, orig = _flatten_x_np(x)
    g_np = _fast_f32_np(grid)
    ws_np = _fast_f32_np(w_spl)
    wb_np = _fast_f32_np(w_base) if w_base is not None else None
    b_np = _fast_f32_np(bias) if bias is not None else None
    B, D_in = x_np.shape
    if D_in < 1:
        raise ValueError(f"Input feature dim must be >= 1, got {D_in}.")
    if G < 1 or k < 1 or k > 15:
        raise ValueError(f"G must be >= 1 and k in [1, 15], got G={G}, k={k}.")
    if ws_np.ndim != 3 or ws_np.shape[0] != D_in or ws_np.shape[1] != G + k or ws_np.shape[2] < 1:
        raise ValueError(f"w_spl shape {ws_np.shape} expected ({D_in}, {G + k}, D_out>=1).")
    D_out = ws_np.shape[2]
    _validate_bspline_grid_np(g_np, D_in, G, k)
    if wb_np is not None and wb_np.shape != (D_in, D_out):
        raise ValueError(f"w_base shape {wb_np.shape} expected ({D_in}, {D_out}).")
    if b_np is not None and b_np.shape != (D_out,):
        raise ValueError(f"bias shape {b_np.shape} expected ({D_out},).")
    act_id_val = _act_id(base_act)
    act_id = act_id_val if wb_np is not None else 0
    if B == 0:
        y = np.empty((0, D_out), dtype=np.float32)
        return y if len(orig) == 2 else y.reshape(*orig[:-1], D_out)
    y = np.empty((B, D_out), dtype=np.float32)
    _mlx_kans_c.amx_bspline_forward(
        x_np, g_np, ws_np, wb_np, b_np, y,
        int(B), int(D_in), int(D_out), int(G), int(k), int(act_id)
    )
    return y if len(orig) == 2 else y.reshape(*orig[:-1], D_out)


def amx_rbf_forward(
    x: np.ndarray | mx.array,
    centers: np.ndarray | mx.array,
    inv_scale: np.ndarray | mx.array,
    w_rbf: np.ndarray | mx.array,
    w_base: np.ndarray | mx.array | None,
    bias: np.ndarray | mx.array | None,
    mode: str = "gaussian",
    base_act: str | None = "silu",
) -> np.ndarray:
    """FastKAN (Gaussian RBF) / FasterKAN (RSWAF) forward via Apple vForce + AMX."""
    if mode not in ("gaussian", "rswaf"):
        raise ValueError(f"Unknown RBF mode '{mode}'. Use 'gaussian' or 'rswaf'.")
    x_np, orig = _flatten_x_np(x)
    c_np = _fast_f32_np(centers)
    s_np = _fast_f32_np(inv_scale)
    wr_np = _fast_f32_np(w_rbf)
    wb_np = _fast_f32_np(w_base) if w_base is not None else None
    b_np = _fast_f32_np(bias) if bias is not None else None
    B, D_in = x_np.shape
    if D_in < 1:
        raise ValueError(f"Input feature dim must be >= 1, got {D_in}.")
    if wr_np.ndim != 3 or wr_np.shape[0] != D_in:
        raise ValueError(f"w_rbf shape {wr_np.shape} incompatible with input dim {D_in}.")
    G = wr_np.shape[1]
    D_out = wr_np.shape[2]
    if G < 1 or D_out < 1:
        raise ValueError(f"w_rbf shape {wr_np.shape} must have positive G and D_out.")
    per_in = 1 if c_np.ndim == 2 else 0
    expected_c = (D_in, G) if per_in else (G,)
    if c_np.shape != expected_c or s_np.shape != expected_c:
        raise ValueError(f"centers/inv_scale shape expected {expected_c}, got {c_np.shape}/{s_np.shape}.")
    if wb_np is not None and wb_np.shape != (D_in, D_out):
        raise ValueError(f"w_base shape {wb_np.shape} expected ({D_in}, {D_out}).")
    if b_np is not None and b_np.shape != (D_out,):
        raise ValueError(f"bias shape {b_np.shape} expected ({D_out},).")
    mode_id = 0 if mode == "gaussian" else 1
    act_id_val = _act_id(base_act)
    act_id = act_id_val if wb_np is not None else 0
    if B == 0:
        y = np.empty((0, D_out), dtype=np.float32)
        return y if len(orig) == 2 else y.reshape(*orig[:-1], D_out)
    y = np.empty((B, D_out), dtype=np.float32)
    _mlx_kans_c.amx_rbf_forward(
        x_np, c_np.reshape(-1), s_np.reshape(-1), wr_np, wb_np, b_np, y,
        int(B), int(D_in), int(D_out), int(G), int(mode_id), int(per_in), int(act_id)
    )
    return y if len(orig) == 2 else y.reshape(*orig[:-1], D_out)


def amx_relukan_forward(
    x: np.ndarray | mx.array,
    w_relu: np.ndarray | mx.array,
    w_base: np.ndarray | mx.array | None,
    bias: np.ndarray | mx.array | None,
    G: int,
    k: int,
    x_min: float = -1.0,
    x_max: float = 1.0,
    base_act: str | None = "silu",
) -> np.ndarray:
    """Sparse ReLU-KAN forward via NEON + Apple AMX cblas_sgemm."""
    x_np, orig = _flatten_x_np(x)
    wr_np = _fast_f32_np(w_relu)
    wb_np = _fast_f32_np(w_base) if w_base is not None else None
    b_np = _fast_f32_np(bias) if bias is not None else None
    B, D_in = x_np.shape
    if D_in < 1:
        raise ValueError(f"Input feature dim must be >= 1, got {D_in}.")
    if G < 1 or k < 1 or G + k >= (1 << 24):
        raise ValueError(f"ReLU-KAN requires G >= 1, k >= 1, and G + k < {1 << 24}, got G={G}, k={k}.")
    if not (math.isfinite(float(x_min)) and math.isfinite(float(x_max)) and float(x_max) > float(x_min)):
        raise ValueError(f"x_min ({x_min}) and x_max ({x_max}) must be finite with x_max > x_min.")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        lo32, hi32 = float(np.float32(float(x_min))), float(np.float32(float(x_max)))
        h_d = (hi32 - lo32) / float(G) if hi32 > lo32 else 0.0
        h32 = float(np.float32(h_d))
        inv_h32 = float(np.float32(1.0 / h_d)) if h_d > 0.0 else float("inf")
        inv_w32 = float(np.float32(1.0 / ((k + 1) * h_d))) if h_d > 0.0 else float("inf")
    if not (
        math.isfinite(lo32) and math.isfinite(hi32) and hi32 > lo32
        and math.isfinite(h32) and h32 >= _F32_TINY
        and math.isfinite(inv_h32) and inv_h32 >= _F32_TINY
        and math.isfinite(inv_w32) and inv_w32 >= _F32_TINY
    ):
        raise ValueError(f"ReLU-KAN grid range ({x_min}, {x_max}) with G={G}, k={k} is not representable in float32.")
    if wr_np.ndim != 3 or wr_np.shape[0] != D_in or wr_np.shape[1] != G + k or wr_np.shape[2] < 1:
        raise ValueError(f"w_relu shape {wr_np.shape} expected ({D_in}, {G + k}, D_out>=1).")
    D_out = wr_np.shape[2]
    if wb_np is not None and wb_np.shape != (D_in, D_out):
        raise ValueError(f"w_base shape {wb_np.shape} expected ({D_in}, {D_out}).")
    if b_np is not None and b_np.shape != (D_out,):
        raise ValueError(f"bias shape {b_np.shape} expected ({D_out},).")
    act_id_val = _act_id(base_act)
    act_id = act_id_val if wb_np is not None else 0
    if B == 0:
        y = np.empty((0, D_out), dtype=np.float32)
        return y if len(orig) == 2 else y.reshape(*orig[:-1], D_out)
    y = np.empty((B, D_out), dtype=np.float32)
    _mlx_kans_c.amx_relukan_forward(
        x_np, wr_np, wb_np, b_np, y,
        int(B), int(D_in), int(D_out), int(G), int(k), float(x_min), float(x_max), int(act_id)
    )
    return y if len(orig) == 2 else y.reshape(*orig[:-1], D_out)


def amx_poly_forward(
    x: np.ndarray | mx.array,
    w_poly: np.ndarray | mx.array,
    w_base: np.ndarray | mx.array | None,
    bias: np.ndarray | mx.array | None,
    poly_type: str = "cheby1",
    alpha: float = 0.0,
    beta: float = 0.0,
    normalize: bool = True,
    base_act: str | None = None,
) -> np.ndarray:
    """Orthogonal/Classical Polynomial KAN forward via Apple vForce + AMX."""
    if poly_type not in POLY_NAME_TO_ID:
        raise ValueError(f"Unknown poly_type '{poly_type}'.")
    x_np, orig = _flatten_x_np(x)
    wp_np = _fast_f32_np(w_poly)
    wb_np = _fast_f32_np(w_base) if w_base is not None else None
    b_np = _fast_f32_np(bias) if bias is not None else None
    B, D_in = x_np.shape
    if D_in < 1:
        raise ValueError(f"Input feature dim must be >= 1, got {D_in}.")
    if wp_np.ndim != 3 or wp_np.shape[0] != D_in or wp_np.shape[1] < 2 or wp_np.shape[2] < 1:
        raise ValueError(f"w_poly shape {wp_np.shape} incompatible with input dim {D_in}.")
    degree = wp_np.shape[1] - 1
    if degree < 1 or degree > 32:
        raise ValueError(f"Polynomial degree {degree} must be in [1, 32].")
    D_out = wp_np.shape[2]
    if wb_np is not None and wb_np.shape != (D_in, D_out):
        raise ValueError(f"w_base shape {wb_np.shape} expected ({D_in}, {D_out}).")
    if b_np is not None and b_np.shape != (D_out,):
        raise ValueError(f"bias shape {b_np.shape} expected ({D_out},).")
    pt_id = POLY_NAME_TO_ID[poly_type]
    if poly_type == "legendre":
        alpha, beta = 0.0, 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        a32 = np.float32(float(alpha))
        b32 = np.float32(float(beta))
        a_f = float(a32)
        b_f = float(b32)
    if not (math.isfinite(a_f) and math.isfinite(b_f)):
        raise ValueError(f"alpha ({alpha}) and beta ({beta}) must be finite in float32.")
    if pt_id == 2:
        with np.errstate(over="ignore", invalid="ignore"):
            ap1 = np.float32(a32 + np.float32(1.0))
            bp1 = np.float32(b32 + np.float32(1.0))
            ab_sum = float(np.float32(ap1 + bp1 + np.float32(64.0)))
            ab_diff = float(np.float32(a32 - b32))
        if not (a_f > -1.0 and b_f > -1.0 and math.isfinite(ab_sum) and math.isfinite(ab_diff)):
            raise ValueError(
                f"Jacobi parameters must satisfy float32 alpha > -1, beta > -1 without overflow, got ({alpha}, {beta})."
            )
    if pt_id == 5 and not (a_f > -1.0):
        raise ValueError(f"Laguerre parameter must satisfy float32 alpha > -1, got {alpha}.")
    if pt_id == 7:
        with np.errstate(over="ignore", invalid="ignore"):
            two_lam = float(np.float32(np.float32(2.0) * a32 + np.float32(64.0)))
        if not (a_f > -0.5 and a_f != 0.0 and math.isfinite(two_lam)):
            raise ValueError(
                f"Gegenbauer parameter lam must satisfy float32 lam > -0.5 and lam != 0.0 without overflow, got {alpha}."
            )
    act_id_val = _act_id(base_act)
    act_id = act_id_val if wb_np is not None else 0
    if B == 0:
        y = np.empty((0, D_out), dtype=np.float32)
        return y if len(orig) == 2 else y.reshape(*orig[:-1], D_out)
    y = np.empty((B, D_out), dtype=np.float32)
    _mlx_kans_c.amx_poly_forward(
        x_np, wp_np, wb_np, b_np, y,
        int(B), int(D_in), int(D_out), int(degree), int(pt_id),
        float(alpha), float(beta), int(normalize), int(act_id)
    )
    return y if len(orig) == 2 else y.reshape(*orig[:-1], D_out)


def amx_fourier_forward(
    x: np.ndarray | mx.array,
    w_fourier: np.ndarray | mx.array,
    w_base: np.ndarray | mx.array | None,
    bias: np.ndarray | mx.array | None,
    base_act: str | None = None,
) -> np.ndarray:
    """FourierKAN forward via single-sincos recurrence + Apple AMX."""
    x_np, orig = _flatten_x_np(x)
    wf_np = _fast_f32_np(w_fourier)
    wb_np = _fast_f32_np(w_base) if w_base is not None else None
    b_np = _fast_f32_np(bias) if bias is not None else None
    B, D_in = x_np.shape
    if D_in < 1:
        raise ValueError(f"Input feature dim must be >= 1, got {D_in}.")
    if wf_np.ndim != 3 or wf_np.shape[0] != D_in or wf_np.shape[1] < 2 or (wf_np.shape[1] % 2) != 0 or wf_np.shape[2] < 1:
        raise ValueError(f"w_fourier shape {wf_np.shape} expected ({D_in}, 2*G, D_out>=1).")
    G = wf_np.shape[1] // 2
    D_out = wf_np.shape[2]
    if wb_np is not None and wb_np.shape != (D_in, D_out):
        raise ValueError(f"w_base shape {wb_np.shape} expected ({D_in}, {D_out}).")
    if b_np is not None and b_np.shape != (D_out,):
        raise ValueError(f"bias shape {b_np.shape} expected ({D_out},).")
    act_id_val = _act_id(base_act)
    act_id = act_id_val if wb_np is not None else 0
    if B == 0:
        y = np.empty((0, D_out), dtype=np.float32)
        return y if len(orig) == 2 else y.reshape(*orig[:-1], D_out)
    y = np.empty((B, D_out), dtype=np.float32)
    _mlx_kans_c.amx_fourier_forward(
        x_np, wf_np, wb_np, b_np, y,
        int(B), int(D_in), int(D_out), int(G), int(act_id)
    )
    return y if len(orig) == 2 else y.reshape(*orig[:-1], D_out)


def amx_rational_forward(
    x: np.ndarray | mx.array,
    a: np.ndarray | mx.array,
    b: np.ndarray | mx.array,
    weight: np.ndarray | mx.array,
    bias: np.ndarray | mx.array | None,
) -> np.ndarray:
    """Safe Pade Rational Group-KAN (KAT / GRKAN) forward via Horner + Apple AMX."""
    x_np, orig = _flatten_x_np(x)
    a_np = _fast_f32_np(a)
    b_np = _fast_f32_np(b)
    w_np = _fast_f32_np(weight)
    bi_np = _fast_f32_np(bias) if bias is not None else None
    B, D_in = x_np.shape
    if D_in < 1:
        raise ValueError(f"Input feature dim must be >= 1, got {D_in}.")
    if w_np.ndim != 2 or w_np.shape[0] != D_in or w_np.shape[1] < 1:
        raise ValueError(f"weight shape {w_np.shape} incompatible with input dim {D_in}.")
    if a_np.ndim != 2 or b_np.ndim != 2 or a_np.shape[0] != b_np.shape[0]:
        raise ValueError(f"a ({a_np.shape}) and b ({b_np.shape}) must be 2D with matching num_groups.")
    D_out = w_np.shape[1]
    num_groups = a_np.shape[0]
    m_deg = a_np.shape[1] - 1
    n_deg = b_np.shape[1]
    if num_groups < 1 or num_groups > D_in or m_deg < 1 or n_deg < 1:
        raise ValueError(
            f"Invalid rational parameters: num_groups={num_groups}, D_in={D_in}, m_deg={m_deg}, n_deg={n_deg}."
        )
    if bi_np is not None and bi_np.shape != (D_out,):
        raise ValueError(f"bias shape {bi_np.shape} expected ({D_out},).")
    if B == 0:
        y = np.empty((0, D_out), dtype=np.float32)
        return y if len(orig) == 2 else y.reshape(*orig[:-1], D_out)
    y = np.empty((B, D_out), dtype=np.float32)
    _mlx_kans_c.amx_rational_forward(
        x_np, a_np, b_np, w_np, bi_np, y,
        int(B), int(D_in), int(D_out), int(num_groups), int(m_deg), int(n_deg)
    )
    return y if len(orig) == 2 else y.reshape(*orig[:-1], D_out)


def amx_lut_forward(
    x: np.ndarray | mx.array,
    lut: np.ndarray | mx.array,
    bias: np.ndarray | mx.array | None,
    x_min: float,
    x_max: float,
    interp: str = "linear",
) -> np.ndarray:
    """Universal Baked-LUT forward via ARM64 NEON 4-wide coalesced lookup."""
    if interp not in ("linear", "cubic"):
        raise ValueError(f"Unknown interp '{interp}'. Use 'linear' or 'cubic'.")
    x_np, orig = _flatten_x_np(x)
    lut_np = _fast_f32_np(lut)
    b_np = _fast_f32_np(bias) if bias is not None else None
    B, D_in = x_np.shape
    if D_in < 1:
        raise ValueError(f"Input feature dim must be >= 1, got {D_in}.")
    if lut_np.ndim != 3 or lut_np.shape[0] != D_in or lut_np.shape[1] < 2 or lut_np.shape[2] < 1:
        raise ValueError(f"lut shape {lut_np.shape} expected ({D_in}, L>=2, D_out>=1).")
    lut_size = lut_np.shape[1]
    _validate_lut_f32_range(x_min, x_max, lut_size)
    D_out = lut_np.shape[2]
    if b_np is not None and b_np.shape != (D_out,):
        raise ValueError(f"bias shape {b_np.shape} expected ({D_out},).")
    interp_id = 1 if interp == "cubic" else 0
    if B == 0:
        y = np.empty((0, D_out), dtype=np.float32)
        return y if len(orig) == 2 else y.reshape(*orig[:-1], D_out)
    y = np.empty((B, D_out), dtype=np.float32)
    _mlx_kans_c.amx_lut_forward(
        x_np, lut_np, b_np, y,
        int(B), int(D_in), int(D_out), int(lut_size),
        float(x_min), float(x_max), int(interp_id)
    )
    return y if len(orig) == 2 else y.reshape(*orig[:-1], D_out)


def amx_wav_forward(
    x: np.ndarray | mx.array,
    w_wav: np.ndarray | mx.array,
    mu: np.ndarray | mx.array,
    scale: np.ndarray | mx.array,
    w_base: np.ndarray | mx.array | None,
    bias: np.ndarray | mx.array | None,
    wavelet: str = "mexican_hat",
    base_act: str | None = "silu",
) -> np.ndarray:
    """Wavelet KAN forward on CPU (with AMX for base branch)."""
    if wavelet not in WAVELET_NAME_TO_ID:
        raise ValueError(f"Unknown wavelet '{wavelet}'.")
    x_np, orig = _flatten_x_np(x)
    ww_np = _fast_f32_np(w_wav)
    mu_np = _fast_f32_np(mu)
    sc_np = _fast_f32_np(scale)
    wb_np = _fast_f32_np(w_base) if w_base is not None else None
    b_np = _fast_f32_np(bias) if bias is not None else None
    B, D_in = x_np.shape
    if D_in < 1:
        raise ValueError(f"Input feature dim must be >= 1, got {D_in}.")
    if ww_np.ndim != 2 or ww_np.shape[0] != D_in or ww_np.shape[1] < 1:
        raise ValueError(f"w_wav shape {ww_np.shape} incompatible with input dim {D_in}.")
    D_out = ww_np.shape[1]
    if mu_np.shape != (D_in, D_out) or sc_np.shape != (D_in, D_out):
        raise ValueError(f"mu/scale shape expected ({D_in}, {D_out}).")
    if wb_np is not None and wb_np.shape != (D_in, D_out):
        raise ValueError(f"w_base shape {wb_np.shape} expected ({D_in}, {D_out}).")
    if b_np is not None and b_np.shape != (D_out,):
        raise ValueError(f"bias shape {b_np.shape} expected ({D_out},).")
    wtype_id = WAVELET_NAME_TO_ID[wavelet]
    act_id_val = _act_id(base_act)
    act_id = act_id_val if wb_np is not None else 0
    if B == 0:
        y = np.empty((0, D_out), dtype=np.float32)
        return y if len(orig) == 2 else y.reshape(*orig[:-1], D_out)
    y = np.empty((B, D_out), dtype=np.float32)
    _mlx_kans_c.amx_wav_forward(
        x_np, ww_np, mu_np, sc_np, wb_np, b_np, y,
        int(B), int(D_in), int(D_out), int(wtype_id), int(act_id)
    )
    return y if len(orig) == 2 else y.reshape(*orig[:-1], D_out)
