"""Functional API for mlx_kans Metal kernels with custom MLX VJPs.

Execution paths:
- Default (backend='auto' or 'gemm'): Metal basis kernel + analytical Metal VJP
  + MLX matmul/addmm (reuses forward basis during backward without recomputation).
- Optional (backend='fused'): fused Metal forward kernels without intermediate
  basis materialization.
- WavKAN and RationalKAN (KAT): fused Metal forward and backward kernels.
"""

from __future__ import annotations

import math
from functools import lru_cache

import mlx.core as mx
import numpy as np
from mlx import nn

from ._loader import choose_tg_2d, choose_tg_3d, get_metal_kernel

ACT_MAP = {
    None: 0,
    "none": 0,
    "silu": 1,
    "gelu": 2,
    "tanh": 3,
    "relu": 4,
    "identity": 5,
}

POLY_TYPE_MAP = {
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

WAVELET_TYPE_MAP = {
    "mexican_hat": 0,
    "ricker": 0,
    "morlet": 1,
    "dog": 2,
    "shannon": 3,
}


def _apply_base_act_mlx(x: mx.array, act_id: int) -> mx.array:
    if x.size == 0:
        return x
    if act_id == 1:
        neg_sat = x < -40.0
        pos_sat = x > 40.0
        zeros = mx.zeros_like(x)
        safe_x = mx.where(neg_sat | pos_sat, zeros, x)
        return mx.where(neg_sat, zeros, mx.where(pos_sat, x, nn.silu(safe_x)))
    if act_id == 2:
        neg_sat = x < -20.0
        pos_sat = x > 20.0
        zeros = mx.zeros_like(x)
        safe_x = mx.where(neg_sat | pos_sat, zeros, x)
        return mx.where(neg_sat, zeros, mx.where(pos_sat, x, nn.gelu_approx(safe_x)))
    if act_id == 3:
        return mx.tanh(x)
    if act_id == 4:
        # Guard safe_nan so x=NaN preserves NaN in both forward & backward (2*NaN=NaN),
        # while x=±inf avoids 0 * grad(x*x) = 0 * (±inf) = NaN in MLX where-VJP.
        is_nan = mx.isnan(x)
        safe_nan = mx.where(is_nan, x, mx.zeros_like(x))
        return mx.where(is_nan, safe_nan * safe_nan, nn.relu(x))
    if act_id == 5:
        return x
    return mx.zeros_like(x)


def _linear_combine_act(
    basis_2d: mx.array,
    w_basis_2d: mx.array,
    act_x: mx.array | None,
    w_base: mx.array | None,
    bias: mx.array | None,
) -> mx.array:
    """Fused GEMM + precomputed base activation residual + bias via Apple GPU addmm epilogue."""
    if bias is not None:
        y = mx.addmm(bias, basis_2d, w_basis_2d)
    else:
        y = mx.matmul(basis_2d, w_basis_2d)
    if act_x is not None and w_base is not None:
        y = mx.addmm(y, act_x, w_base)
    return y


def _linear_combine(
    basis_2d: mx.array,
    w_basis_2d: mx.array,
    x2: mx.array,
    w_base: mx.array | None,
    bias: mx.array | None,
    act_id: int,
) -> mx.array:
    """Fused GEMM + optional base activation residual + bias via Apple GPU addmm epilogue."""
    act_x = _apply_base_act_mlx(x2, act_id) if (act_id > 0 and w_base is not None) else None
    return _linear_combine_act(basis_2d, w_basis_2d, act_x, w_base, bias)


_F32_TINY = float(np.finfo(np.float32).tiny)
_F32_MAX = float(np.finfo(np.float32).max)


def _anchor_params(x_min: float, x_max: float, span: float) -> tuple[float, float]:
    """Choose exact float32 x_min anchor when (hi32 - lo32) fits in float32, else midpoint anchor."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        lo32 = np.float32(x_min)
        hi32 = np.float32(x_max)
        diff32 = float(np.float32(hi32 - lo32))
    if math.isfinite(diff32):
        return float(lo32), 0.0
    return float(np.float32(0.5 * (float(lo32) + float(hi32)))), float(np.float32(0.5 * span))


def _relu_anchor_params(x_min: float, x_max: float, G: int, k: int) -> tuple[float, float]:
    """Choose float32 x_min anchor only when the full ReLU-KAN active support fits in float32 without overflow."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        lo32 = np.float32(float(x_min))
        hi32 = np.float32(float(x_max))
        lo32_f = float(lo32)
        hi32_f = float(hi32)
        h = (hi32_f - lo32_f) / float(G)
        supp_lo = max(-_F32_MAX, lo32_f - float(k) * h)
        supp_hi = min(_F32_MAX, hi32_f + float(k) * h)
        hi_diff = float(np.float32(np.float32(supp_hi) - lo32))
        lo_diff = float(np.float32(lo32 - np.float32(supp_lo)))
    if math.isfinite(hi_diff) and math.isfinite(lo_diff):
        return lo32_f, 0.0
    return float(np.float32(0.5 * (lo32_f + hi32_f))), float(np.float32(0.5 * float(G)))


@lru_cache(maxsize=128)
def _cached_relu_params(x_min: float, x_max: float, G: int, k: int) -> mx.array:
    K = G + k
    lo32 = float(np.float32(float(x_min)))
    hi32 = float(np.float32(float(x_max)))
    x_anchor, u_anchor = _relu_anchor_params(lo32, hi32, G, k)
    h = (hi32 - lo32) / float(G)
    inv_W = 1.0 / ((k + 1) * h)
    return mx.array([x_anchor, u_anchor, 1.0 / h, inv_W, float(K)], dtype=mx.float32)


@lru_cache(maxsize=128)
def _cached_poly_params(alpha: float, beta: float, K: int) -> mx.array:
    return mx.array([float(alpha), float(beta), float(K)], dtype=mx.float32)


@lru_cache(maxsize=128)
def _cached_im2col_2d_fwd_cfg(H_out: int, W_out: int, kh: int, kw: int, sh: int, sw: int, ph: int, pw: int, dh: int, dw: int) -> mx.array:
    return mx.array([H_out, W_out, kh, kw, sh, sw, ph, pw, dh, dw], dtype=mx.int32)


@lru_cache(maxsize=128)
def _cached_im2col_2d_bwd_cfg(H: int, W: int, H_out: int, W_out: int, kh: int, kw: int, sh: int, sw: int, ph: int, pw: int, dh: int, dw: int, N: int, C: int) -> mx.array:
    return mx.array([H, W, H_out, W_out, kh, kw, sh, sw, ph, pw, dh, dw, N, C], dtype=mx.int32)


@lru_cache(maxsize=128)
def _cached_im2col_1d_fwd_cfg(L_out: int, k: int, stride: int, pad: int, dilation: int) -> mx.array:
    return mx.array([L_out, k, stride, pad, dilation], dtype=mx.int32)


@lru_cache(maxsize=128)
def _cached_im2col_1d_bwd_cfg(L: int, L_out: int, k: int, stride: int, pad: int, dilation: int, N: int, C: int) -> mx.array:
    return mx.array([L, L_out, k, stride, pad, dilation, N, C], dtype=mx.int32)


@lru_cache(maxsize=128)
def _cached_lut_params(x_min: float, x_max: float, L: int) -> mx.array:
    lo32 = float(np.float32(float(x_min)))
    hi32 = float(np.float32(float(x_max)))
    x_anchor, u_anchor = _anchor_params(lo32, hi32, float(L - 1))
    scale = float(L - 1) / (hi32 - lo32)
    return mx.array([x_anchor, scale, u_anchor], dtype=mx.float32)


@lru_cache(maxsize=256)
def _validate_f32_relu_range(x_min: float, x_max: float, G: int, k: int) -> None:
    if G < 1 or k < 1 or G + k >= (1 << 24):
        raise ValueError(f"ReLU-KAN requires G >= 1, k >= 1, and G + k < {1 << 24}, got G={G}, k={k}.")
    lo, hi = float(x_min), float(x_max)
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        raise ValueError(f"x_min ({x_min}) and x_max ({x_max}) must be finite with x_max > x_min.")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        lo32 = float(np.float32(lo))
        hi32 = float(np.float32(hi))
        h_d = (hi32 - lo32) / float(G) if hi32 > lo32 else 0.0
        h32 = float(np.float32(h_d))
        inv_h32 = float(np.float32(1.0 / h_d)) if h_d > 0.0 else float("inf")
        inv_w32 = float(np.float32(1.0 / ((k + 1) * h_d))) if h_d > 0.0 else float("inf")
    if not (
        math.isfinite(lo32)
        and math.isfinite(hi32)
        and hi32 > lo32
        and math.isfinite(h32)
        and h32 >= _F32_TINY
        and math.isfinite(inv_h32)
        and inv_h32 >= _F32_TINY
        and math.isfinite(inv_w32)
        and inv_w32 >= _F32_TINY
    ):
        raise ValueError(
            f"ReLU-KAN grid range ({x_min}, {x_max}) with G={G}, k={k} is not representable in float32."
        )


@lru_cache(maxsize=256)
def _validate_f32_lut_range(x_min: float, x_max: float, L: int) -> None:
    if L < 2 or L > (1 << 24) + 1:
        raise ValueError(f"LUT size must be in [2, {(1 << 24) + 1}], got {L}.")
    lo, hi = float(x_min), float(x_max)
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        raise ValueError(f"x_min ({x_min}) and x_max ({x_max}) must be finite with x_max > x_min.")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        lo32 = float(np.float32(lo))
        hi32 = float(np.float32(hi))
        x_mid32 = float(np.float32(0.5 * (lo32 + hi32)))
        scale32 = float(np.float32(float(L - 1) / (hi32 - lo32))) if hi32 > lo32 else float("inf")
    if not (
        math.isfinite(lo32)
        and math.isfinite(hi32)
        and hi32 > lo32
        and math.isfinite(x_mid32)
        and math.isfinite(scale32)
        and scale32 >= _F32_TINY
    ):
        raise ValueError(
            f"LUT range ({x_min}, {x_max}) with L={L} is not representable in float32."
        )


@lru_cache(maxsize=256)
def _validate_f32_poly_params(poly_id: int, alpha: float, beta: float) -> None:
    with np.errstate(over="ignore", invalid="ignore"):
        a32 = np.float32(float(alpha))
        b32 = np.float32(float(beta))
        a_f = float(a32)
        b_f = float(b32)
    if not (math.isfinite(a_f) and math.isfinite(b_f)):
        raise ValueError(f"alpha ({alpha}) and beta ({beta}) must be finite in float32.")
    if poly_id == 2:
        with np.errstate(over="ignore", invalid="ignore"):
            ap1 = float(np.float32(a32 + np.float32(1.0)))
            bp1 = float(np.float32(b32 + np.float32(1.0)))
            ab_sum = float(np.float32(np.float32(ap1) + np.float32(bp1) + np.float32(64.0)))
            ab_diff = float(np.float32(a32 - b32))
        if not (a_f > -1.0 and b_f > -1.0 and math.isfinite(ab_sum) and math.isfinite(ab_diff)):
            raise ValueError(
                f"Jacobi parameters must satisfy float32 alpha > -1, beta > -1 without overflow, got ({alpha}, {beta})."
            )
    if poly_id == 5 and not (a_f > -1.0):
        raise ValueError(f"Laguerre parameter must satisfy float32 alpha > -1, got {alpha}.")
    if poly_id == 7:
        with np.errstate(over="ignore", invalid="ignore"):
            two_lam = float(np.float32(np.float32(2.0) * a32 + np.float32(64.0)))
        if not (a_f > -0.5 and a_f != 0.0 and math.isfinite(two_lam)):
            raise ValueError(
                f"Gegenbauer parameter lam must satisfy float32 lam > -0.5 and lam != 0.0 without overflow, got {alpha}."
            )


def _to_mx(x: mx.array | np.ndarray) -> mx.array:
    if isinstance(x, mx.array):
        return x
    if isinstance(x, np.ndarray):
        if not x.dtype.isnative:
            x = np.ascontiguousarray(x, dtype=x.dtype.newbyteorder("="))
        elif any(s < 0 for s in x.strides):
            x = np.ascontiguousarray(x)
    return mx.array(x)


def _flatten_leading(x: mx.array | np.ndarray):
    x = _to_mx(x)
    if x.ndim < 1:
        raise ValueError(f"Expected input tensor with ndim >= 1, got shape {x.shape}.")
    if not mx.issubdtype(x.dtype, mx.floating):
        x = x.astype(mx.float32)
    orig_shape = x.shape
    if orig_shape[-1] < 1:
        raise ValueError(f"Input feature dim must be >= 1, got {orig_shape[-1]}.")
    if x.ndim == 2:
        return x, orig_shape
    return x.reshape(-1, orig_shape[-1]), orig_shape


def _restore_leading(y: mx.array, orig_shape: tuple):
    if len(orig_shape) == 2:
        return y
    return y.reshape(*orig_shape[:-1], y.shape[-1])


def _promoted_dtype(*arrays: mx.array | None) -> mx.Dtype:
    dt = None
    for a in arrays:
        if a is not None:
            dt = a.dtype if dt is None else mx.result_type(dt, a.dtype)
    return dt if dt is not None else mx.float32


def _validate_base_act(base_act: str | None) -> int:
    if base_act not in ACT_MAP:
        raise ValueError(f"Unknown base_act '{base_act}'. Valid: {sorted(k for k in ACT_MAP if k is not None)}.")
    return ACT_MAP[base_act]


def _validate_backend(backend: str) -> None:
    if backend not in ("auto", "metal", "gemm", "fused"):
        raise ValueError(f"Unknown kernel backend '{backend}'. Valid: 'auto', 'metal', 'gemm', 'fused'.")


@lru_cache(maxsize=32)
def _make_bspline_basis_op(k: int):
    k_fwd = get_metal_kernel("bspline.metal", "bspline_basis_fwd", ("x", "grid"), ("basis",))
    k_bwd = get_metal_kernel("bspline.metal", "bspline_basis_bwd_dx", ("x", "grid", "dbasis"), ("dx",))

    @mx.custom_function
    def _op(x: mx.array, grid: mx.array) -> mx.array:
        B, D_in = x.shape
        grid_f32 = grid if grid.dtype == mx.float32 else grid.astype(mx.float32)
        G = grid_f32.shape[1] - 2 * k - 1
        K = G + k
        return k_fwd(
            inputs=[x, grid_f32],
            template=[("T", x.dtype), ("K_DEG", k)],
            grid=(D_in, B, 1),
            threadgroup=choose_tg_2d(D_in, B),
            output_shapes=[(B, D_in, K)],
            output_dtypes=[x.dtype],
        )[0]

    @_op.vjp
    def _vjp(primals, cotangent, output):
        x, grid = primals
        B, D_in = x.shape
        grid_f32 = grid if grid.dtype == mx.float32 else grid.astype(mx.float32)
        dx = k_bwd(
            inputs=[x, grid_f32, cotangent],
            template=[("T", x.dtype), ("K_DEG", k)],
            grid=(D_in, B, 1),
            threadgroup=choose_tg_2d(D_in, B),
            output_shapes=[(B, D_in)],
            output_dtypes=[x.dtype],
        )[0]
        return dx, mx.zeros_like(grid)

    return _op


@lru_cache(maxsize=64)
def _make_bspline_basis_act_op(k: int, act_id: int):
    k_fwd = get_metal_kernel("bspline.metal", "bspline_basis_act_fwd", ("x", "grid"), ("basis", "act_x"))
    k_bwd = get_metal_kernel(
        "bspline.metal", "bspline_basis_act_bwd_dx", ("x", "grid", "dbasis", "dact_x"), ("dx",)
    )

    @mx.custom_function
    def _op(x: mx.array, grid: mx.array):
        B, D_in = x.shape
        grid_f32 = grid if grid.dtype == mx.float32 else grid.astype(mx.float32)
        G = grid_f32.shape[1] - 2 * k - 1
        K = G + k
        basis, act_x = k_fwd(
            inputs=[x, grid_f32],
            template=[("T", x.dtype), ("K_DEG", k), ("ACT", act_id)],
            grid=(D_in, B, 1),
            threadgroup=choose_tg_2d(D_in, B),
            output_shapes=[(B, D_in, K), (B, D_in)],
            output_dtypes=[x.dtype, x.dtype],
        )
        return basis, act_x

    @_op.vjp
    def _vjp(primals, cotangents, outputs):
        x, grid = primals
        dbasis, dact_x = cotangents
        B, D_in = x.shape
        grid_f32 = grid if grid.dtype == mx.float32 else grid.astype(mx.float32)
        dx = k_bwd(
            inputs=[x, grid_f32, dbasis, dact_x],
            template=[("T", x.dtype), ("K_DEG", k), ("ACT", act_id)],
            grid=(D_in, B, 1),
            threadgroup=choose_tg_2d(D_in, B),
            output_shapes=[(B, D_in)],
            output_dtypes=[x.dtype],
        )[0]
        return dx, mx.zeros_like(grid)

    return _op


def bspline_basis(x: mx.array | np.ndarray, grid: mx.array, k: int = 3) -> mx.array:
    """Compute B-spline basis [..., D_in, G + k] in one sparse Metal kernel with custom VJP."""
    if k < 1 or k > 15:
        raise ValueError(f"spline order k must be in [1, 15], got {k}.")
    x2, orig = _flatten_leading(x)
    B, D_in = x2.shape
    if D_in < 1:
        raise ValueError(f"Input feature dim must be >= 1, got {D_in}.")
    if grid.ndim != 2 or grid.shape[0] != D_in:
        raise ValueError(f"grid shape {grid.shape} incompatible with input dim {D_in}.")
    G = grid.shape[1] - 2 * k - 1
    if G < 1:
        raise ValueError(f"grid length {grid.shape[1]} too small for spline order k={k}.")
    K = G + k
    if B == 0:
        out = mx.zeros((0, D_in, K), dtype=x2.dtype)
    else:
        out = _make_bspline_basis_op(k)(x2, grid)
    if len(orig) == 2:
        return out
    return out.reshape(*orig[:-1], out.shape[1], out.shape[2])


@lru_cache(maxsize=64)
def _make_bspline_fused_op(k: int, act_id: int, has_bias: bool):
    k_fwd = get_metal_kernel(
        "bspline.metal", "bspline_fwd_fused",
        ("x", "grid", "w_spl", "w_base", "bias"), ("y",),
    )
    k_bwd_dx = get_metal_kernel(
        "bspline.metal", "bspline_bwd_dx",
        ("x", "grid", "w_spl", "w_base", "dy"), ("dx",),
    )
    k_bwd_dw = get_metal_kernel(
        "bspline.metal", "bspline_bwd_dw",
        ("x", "grid", "dy"), ("dw_spl",),
        atomic_outputs=True,
    )

    @mx.custom_function
    def _op(x, grid, w_spl, w_base, bias):
        B, _ = x.shape
        D_out = w_spl.shape[2]
        dtype = _promoted_dtype(x, w_spl, w_base if act_id > 0 else None, bias if has_bias else None)
        grid_f32 = grid if grid.dtype == mx.float32 else grid.astype(mx.float32)
        gx = (D_out + 3) // 4
        return k_fwd(
            inputs=[x, grid_f32, w_spl, w_base, bias],
            template=[("T", dtype), ("K_DEG", k), ("ACT", act_id), ("HAS_BIAS", int(has_bias))],
            grid=(gx, B, 1),
            threadgroup=choose_tg_2d(gx, B),
            output_shapes=[(B, D_out)],
            output_dtypes=[dtype],
        )[0]

    @_op.vjp
    def _vjp(primals, cotangent, output):
        x, grid, w_spl, w_base, bias = primals
        dy = cotangent
        B, D_in = x.shape
        K = w_spl.shape[1]
        D_out = w_spl.shape[2]
        grid_f32 = grid if grid.dtype == mx.float32 else grid.astype(mx.float32)

        tg_y = min(8, max(1, B))
        dx = k_bwd_dx(
            inputs=[x, grid_f32, w_spl, w_base, dy],
            template=[("T", x.dtype), ("K_DEG", k), ("ACT", act_id)],
            grid=(32 * D_in, B, 1),
            threadgroup=(32, tg_y, 1),
            output_shapes=[(B, D_in)],
            output_dtypes=[x.dtype],
        )[0]

        chunk_b = 32 if B >= 64 else 16
        num_chunks = (B + chunk_b - 1) // chunk_b
        dw_spl_f32 = k_bwd_dw(
            inputs=[x, grid_f32, dy],
            template=[("T", x.dtype), ("K_DEG", k), ("CHUNK_B", chunk_b)],
            grid=(D_out, D_in, num_chunks),
            threadgroup=choose_tg_3d(D_out, D_in, num_chunks),
            output_shapes=[(D_in, K, D_out)],
            output_dtypes=[mx.float32],
            init_value=0.0,
        )[0]
        dw_spl = dw_spl_f32.astype(w_spl.dtype)
        dw_base = mx.matmul(_apply_base_act_mlx(x, act_id).T, dy).astype(w_base.dtype) if act_id > 0 else mx.zeros_like(w_base)
        dbias = mx.sum(dy, axis=0).astype(bias.dtype) if has_bias else mx.zeros_like(bias)
        return dx, mx.zeros_like(grid), dw_spl, dw_base, dbias

    return _op


def bspline_kan(
    x: mx.array | np.ndarray,
    grid: mx.array,
    w_spl: mx.array,
    w_base: mx.array | None = None,
    bias: mx.array | None = None,
    k: int = 3,
    base_act: str | None = "silu",
    backend: str = "auto",
) -> mx.array:
    """Metal B-Spline KAN op with unrolled sparse kernels and exact analytical VJP."""
    _validate_backend(backend)
    if k < 1 or k > 15:
        raise ValueError(f"spline order k must be in [1, 15], got {k}.")
    x2, orig = _flatten_leading(x)
    B, D_in = x2.shape
    if D_in < 1:
        raise ValueError(f"Input feature dim must be >= 1, got {D_in}.")
    if w_spl.ndim != 3 or w_spl.shape[0] != D_in:
        raise ValueError(f"w_spl shape {w_spl.shape} incompatible with input dim {D_in}.")
    K = w_spl.shape[1]
    D_out = w_spl.shape[2]
    if D_out < 1:
        raise ValueError(f"Output feature dim must be >= 1, got {D_out}.")
    G = K - k
    if G < 1 or grid.ndim != 2 or grid.shape != (D_in, G + 2 * k + 1):
        raise ValueError(f"grid shape {grid.shape} expected ({D_in}, {G + 2 * k + 1}).")
    if w_base is not None and w_base.shape != (D_in, D_out):
        raise ValueError(f"w_base shape {w_base.shape} expected ({D_in}, {D_out}).")
    if bias is not None and bias.shape != (D_out,):
        raise ValueError(f"bias shape {bias.shape} expected ({D_out},).")
    act_id_val = _validate_base_act(base_act)
    act_id = act_id_val if w_base is not None else 0
    has_bias = bias is not None
    if B == 0:
        out_dt = _promoted_dtype(x2, w_spl, w_base if act_id > 0 else None, bias if has_bias else None)
        return _restore_leading(mx.zeros((0, D_out), dtype=out_dt), orig)

    use_fused = (backend == "fused")
    if use_fused:
        wb = w_base if w_base is not None else mx.zeros((1,), dtype=x2.dtype)
        b = bias if bias is not None else mx.zeros((1,), dtype=x2.dtype)
        y = _make_bspline_fused_op(k, act_id, has_bias)(x2, grid, w_spl, wb, b)
    elif act_id in (1, 2, 3, 4) and w_base is not None:
        basis, act_x = _make_bspline_basis_act_op(k, act_id)(x2, grid)
        y = _linear_combine_act(
            basis.reshape(B, D_in * K), w_spl.reshape(D_in * K, D_out),
            act_x, w_base, bias,
        )
    else:
        basis = _make_bspline_basis_op(k)(x2, grid)
        y = _linear_combine_act(
            basis.reshape(B, D_in * K), w_spl.reshape(D_in * K, D_out),
            x2 if (act_id == 5 and w_base is not None) else None, w_base, bias,
        )
    return _restore_leading(y, orig)


@lru_cache(maxsize=64)
def _make_rbf_basis_op(mode_id: int, per_in: bool, learn_grid: bool):
    k_fwd = get_metal_kernel("rbf.metal", "rbf_basis_fwd", ("x", "centers", "inv_scale"), ("basis",))
    k_bwd_dx = get_metal_kernel("rbf.metal", "rbf_basis_bwd_dx", ("x", "centers", "inv_scale", "dbasis"), ("dx",))
    k_bwd_params = get_metal_kernel(
        "rbf.metal", "rbf_basis_bwd_params",
        ("x", "centers", "inv_scale", "dbasis"), ("dcenters", "dinv_scale"),
        atomic_outputs=True,
    )

    @mx.custom_function
    def _op(x, centers, inv_scale):
        B, D_in = x.shape
        G = (centers.shape[0] // D_in) if per_in else centers.shape[0]
        basis_dt = _promoted_dtype(x, centers, inv_scale)
        return k_fwd(
            inputs=[x, centers, inv_scale],
            template=[("T", basis_dt), ("MODE", mode_id), ("PER_IN", int(per_in))],
            grid=(D_in, B, 1),
            threadgroup=choose_tg_2d(D_in, B),
            output_shapes=[(B, D_in, G)],
            output_dtypes=[basis_dt],
        )[0]

    @_op.vjp
    def _vjp(primals, cotangent, output):
        x, centers, inv_scale = primals
        dbasis = cotangent
        B, D_in = x.shape
        G = dbasis.shape[2]
        dtype = x.dtype

        dx = k_bwd_dx(
            inputs=[x, centers, inv_scale, dbasis],
            template=[("T", dtype), ("MODE", mode_id), ("PER_IN", int(per_in))],
            grid=(D_in, B, 1),
            threadgroup=choose_tg_2d(D_in, B),
            output_shapes=[(B, D_in)],
            output_dtypes=[dtype],
        )[0]

        if learn_grid:
            chunk_b = 32 if B >= 64 else 16
            num_chunks = (B + chunk_b - 1) // chunk_b
            dc_f32, ds_f32 = k_bwd_params(
                inputs=[x, centers, inv_scale, dbasis],
                template=[("T", dtype), ("MODE", mode_id), ("PER_IN", int(per_in)), ("CHUNK_B", chunk_b)],
                grid=(G, D_in, num_chunks),
                threadgroup=choose_tg_3d(G, D_in, num_chunks),
                output_shapes=[centers.shape, inv_scale.shape],
                output_dtypes=[mx.float32, mx.float32],
                init_value=0.0,
            )
            return dx, dc_f32.astype(centers.dtype), ds_f32.astype(inv_scale.dtype)
        return dx, mx.zeros_like(centers), mx.zeros_like(inv_scale)

    return _op


@lru_cache(maxsize=128)
def _make_rbf_basis_act_op(mode_id: int, per_in: bool, learn_grid: bool, act_id: int):
    k_fwd = get_metal_kernel("rbf.metal", "rbf_basis_act_fwd", ("x", "centers", "inv_scale"), ("basis", "act_x"))
    k_bwd_dx = get_metal_kernel(
        "rbf.metal", "rbf_basis_act_bwd_dx", ("x", "centers", "inv_scale", "dbasis", "dact_x"), ("dx",)
    )
    k_bwd_params = get_metal_kernel(
        "rbf.metal", "rbf_basis_bwd_params",
        ("x", "centers", "inv_scale", "dbasis"), ("dcenters", "dinv_scale"),
        atomic_outputs=True,
    )

    @mx.custom_function
    def _op(x, centers, inv_scale):
        B, D_in = x.shape
        G = (centers.shape[0] // D_in) if per_in else centers.shape[0]
        basis_dt = _promoted_dtype(x, centers, inv_scale)
        basis, act_x = k_fwd(
            inputs=[x, centers, inv_scale],
            template=[("T", basis_dt), ("MODE", mode_id), ("PER_IN", int(per_in)), ("ACT", act_id)],
            grid=(D_in, B, 1),
            threadgroup=choose_tg_2d(D_in, B),
            output_shapes=[(B, D_in, G), (B, D_in)],
            output_dtypes=[basis_dt, basis_dt],
        )
        return basis, act_x

    @_op.vjp
    def _vjp(primals, cotangents, outputs):
        x, centers, inv_scale = primals
        dbasis, dact_x = cotangents
        B, D_in = x.shape
        G = dbasis.shape[2]
        dtype = x.dtype

        dx = k_bwd_dx(
            inputs=[x, centers, inv_scale, dbasis, dact_x],
            template=[("T", dtype), ("MODE", mode_id), ("PER_IN", int(per_in)), ("ACT", act_id)],
            grid=(D_in, B, 1),
            threadgroup=choose_tg_2d(D_in, B),
            output_shapes=[(B, D_in)],
            output_dtypes=[dtype],
        )[0]

        if learn_grid:
            chunk_b = 32 if B >= 64 else 16
            num_chunks = (B + chunk_b - 1) // chunk_b
            dc_f32, ds_f32 = k_bwd_params(
                inputs=[x, centers, inv_scale, dbasis],
                template=[("T", dtype), ("MODE", mode_id), ("PER_IN", int(per_in)), ("CHUNK_B", chunk_b)],
                grid=(G, D_in, num_chunks),
                threadgroup=choose_tg_3d(G, D_in, num_chunks),
                output_shapes=[centers.shape, inv_scale.shape],
                output_dtypes=[mx.float32, mx.float32],
                init_value=0.0,
            )
            return dx, dc_f32.astype(centers.dtype), ds_f32.astype(inv_scale.dtype)
        return dx, mx.zeros_like(centers), mx.zeros_like(inv_scale)

    return _op


@lru_cache(maxsize=64)
def _make_rbf_fused_op(mode_id: int, act_id: int, has_bias: bool, per_in: bool, learn_grid: bool):
    k_fwd = get_metal_kernel(
        "rbf.metal", "rbf_fwd_fused",
        ("x", "centers", "inv_scale", "w_rbf", "w_base", "bias"), ("y",),
    )
    basis_op = _make_rbf_basis_op(mode_id, per_in, learn_grid)

    @mx.custom_function
    def _op(x, centers, inv_scale, w_rbf, w_base, bias):
        B, _ = x.shape
        D_out = w_rbf.shape[2]
        out_dt = _promoted_dtype(
            x, centers, inv_scale, w_rbf, w_base if act_id > 0 else None, bias if has_bias else None
        )
        gx = (D_out + 3) // 4
        return k_fwd(
            inputs=[x, centers, inv_scale, w_rbf, w_base, bias],
            template=[
                ("T", out_dt), ("MODE", mode_id), ("ACT", act_id),
                ("HAS_BIAS", int(has_bias)), ("PER_IN", int(per_in)),
            ],
            grid=(gx, B, 1),
            threadgroup=choose_tg_2d(gx, B),
            output_shapes=[(B, D_out)],
            output_dtypes=[out_dt],
        )[0]

    @_op.vjp
    def _vjp(primals, cotangent, output):
        x, _centers, _inv_scale, w_rbf, _w_base, _bias = primals
        # Delegate backward through exact basis op
        B, D_in = x.shape
        G = w_rbf.shape[1]
        D_out = w_rbf.shape[2]

        def _graph(x_, c_, s_, wr_, wb_, b_):
            bas = basis_op(x_, c_, s_)
            y = mx.matmul(bas.reshape(B, D_in * G), wr_.reshape(D_in * G, D_out))
            if act_id > 0:
                y = y + mx.matmul(_apply_base_act_mlx(x_, act_id), wb_)
            if has_bias:
                y = y + b_
            return y

        _, vjps = mx.vjp(_graph, list(primals), [cotangent])
        return tuple(vjps)

    return _op


def rbf_kan(
    x: mx.array | np.ndarray,
    centers: mx.array,
    inv_scale: mx.array,
    w_rbf: mx.array,
    w_base: mx.array | None = None,
    bias: mx.array | None = None,
    mode: str = "gaussian",
    base_act: str | None = "silu",
    learn_grid: bool = False,
    backend: str = "auto",
) -> mx.array:
    """FastKAN (Gaussian RBF) or FasterKAN (RSWAF sech^2) Metal kernel op."""
    _validate_backend(backend)
    if mode not in ("gaussian", "rswaf"):
        raise ValueError(f"Unknown RBF mode '{mode}'. Use 'gaussian' or 'rswaf'.")
    x2, orig = _flatten_leading(x)
    B, D_in = x2.shape
    if D_in < 1:
        raise ValueError(f"Input feature dim must be >= 1, got {D_in}.")
    if w_rbf.ndim != 3 or w_rbf.shape[0] != D_in:
        raise ValueError(f"w_rbf shape {w_rbf.shape} incompatible with input dim {D_in}.")
    G = w_rbf.shape[1]
    D_out = w_rbf.shape[2]
    if G < 1 or D_out < 1:
        raise ValueError(f"w_rbf grid dim ({G}) and output dim ({D_out}) must be >= 1.")
    per_in = (centers.ndim == 2)
    expected_c_shape = (D_in, G) if per_in else (G,)
    if centers.shape != expected_c_shape or inv_scale.shape != expected_c_shape:
        raise ValueError(f"centers/inv_scale shape expected {expected_c_shape}, got {centers.shape}/{inv_scale.shape}.")
    if w_base is not None and w_base.shape != (D_in, D_out):
        raise ValueError(f"w_base shape {w_base.shape} expected ({D_in}, {D_out}).")
    if bias is not None and bias.shape != (D_out,):
        raise ValueError(f"bias shape {bias.shape} expected ({D_out},).")
    mode_id = 0 if mode == "gaussian" else 1
    act_id_val = _validate_base_act(base_act)
    act_id = act_id_val if w_base is not None else 0
    has_bias = bias is not None
    if B == 0:
        out_dt = _promoted_dtype(
            x2, centers, inv_scale, w_rbf, w_base if act_id > 0 else None, bias if has_bias else None
        )
        return _restore_leading(mx.zeros((0, D_out), dtype=out_dt), orig)
    c_flat = centers.reshape(-1)
    s_flat = inv_scale.reshape(-1)

    use_fused = (backend == "fused")
    if use_fused:
        wb = w_base if w_base is not None else mx.zeros((1,), dtype=x2.dtype)
        b = bias if bias is not None else mx.zeros((1,), dtype=x2.dtype)
        y = _make_rbf_fused_op(mode_id, act_id, has_bias, per_in, learn_grid)(x2, c_flat, s_flat, w_rbf, wb, b)
    elif act_id in (1, 2, 3, 4) and w_base is not None:
        basis, act_x = _make_rbf_basis_act_op(mode_id, per_in, learn_grid, act_id)(x2, c_flat, s_flat)
        y = _linear_combine_act(
            basis.reshape(B, D_in * G), w_rbf.reshape(D_in * G, D_out),
            act_x, w_base, bias,
        )
    else:
        basis = _make_rbf_basis_op(mode_id, per_in, learn_grid)(x2, c_flat, s_flat)
        y = _linear_combine_act(
            basis.reshape(B, D_in * G), w_rbf.reshape(D_in * G, D_out),
            x2 if (act_id == 5 and w_base is not None) else None, w_base, bias,
        )
    return _restore_leading(y, orig)


@lru_cache(maxsize=64)
def _make_relukan_fused_op(k: int, K: int, act_id: int, has_bias: bool):
    k_fwd = get_metal_kernel(
        "relukan.metal", "relukan_fwd_fused",
        ("x", "w_relu", "w_base", "bias", "params"), ("y",),
    )
    basis_op = _make_relukan_basis_op_k(k, K)

    @mx.custom_function
    def _op(x, w_relu, w_base, bias, params):
        B, _ = x.shape
        D_out = w_relu.shape[2]
        out_dt = _promoted_dtype(x, w_relu, w_base if act_id > 0 else None, bias if has_bias else None)
        gx = (D_out + 3) // 4
        return k_fwd(
            inputs=[x, w_relu, w_base, bias, params],
            template=[("T", out_dt), ("K_PHASE", k), ("ACT", act_id), ("HAS_BIAS", int(has_bias))],
            grid=(gx, B, 1),
            threadgroup=choose_tg_2d(gx, B),
            output_shapes=[(B, D_out)],
            output_dtypes=[out_dt],
        )[0]

    @_op.vjp
    def _vjp(primals, cotangent, output):
        x, w_relu, _w_base, _bias, _params = primals
        B, D_in = x.shape
        D_out = w_relu.shape[2]

        def _graph(x_, wr_, wb_, b_, p_):
            bas = basis_op(x_, p_)
            y = _linear_combine(
                bas.reshape(B, D_in * K), wr_.reshape(D_in * K, D_out),
                x_, wb_ if act_id > 0 else None, b_ if has_bias else None, act_id,
            )
            return y

        _, vjps = mx.vjp(_graph, list(primals), [cotangent])
        return tuple(vjps)

    return _op


def relu_kan(
    x: mx.array | np.ndarray,
    w_relu: mx.array,
    w_base: mx.array | None = None,
    bias: mx.array | None = None,
    x_min: float = -1.0,
    x_max: float = 1.0,
    k: int = 3,
    base_act: str | None = "silu",
    backend: str = "auto",
) -> mx.array:
    """Sparse-support ReLU-KAN Metal kernel op with exact analytical VJP."""
    _validate_backend(backend)
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    x2, orig = _flatten_leading(x)
    B, D_in = x2.shape
    if D_in < 1:
        raise ValueError(f"Input feature dim must be >= 1, got {D_in}.")
    if w_relu.ndim != 3 or w_relu.shape[0] != D_in:
        raise ValueError(f"w_relu shape {w_relu.shape} incompatible with input dim {D_in}.")
    K = w_relu.shape[1]
    D_out = w_relu.shape[2]
    if D_out < 1:
        raise ValueError(f"Output feature dim must be >= 1, got {D_out}.")
    G = K - k
    if G < 1:
        raise ValueError(f"w_relu basis dim ({K}) must exceed k ({k}).")
    _validate_f32_relu_range(x_min, x_max, G, k)
    if w_base is not None and w_base.shape != (D_in, D_out):
        raise ValueError(f"w_base shape {w_base.shape} expected ({D_in}, {D_out}).")
    if bias is not None and bias.shape != (D_out,):
        raise ValueError(f"bias shape {bias.shape} expected ({D_out},).")
    act_id_val = _validate_base_act(base_act)
    act_id = act_id_val if w_base is not None else 0
    has_bias = bias is not None
    if B == 0:
        out_dt = _promoted_dtype(x2, w_relu, w_base if act_id > 0 else None, bias if has_bias else None)
        return _restore_leading(mx.zeros((0, D_out), dtype=out_dt), orig)
    params = _cached_relu_params(float(x_min), float(x_max), G, k)

    use_fused = (backend == "fused")
    if use_fused:
        wb = w_base if w_base is not None else mx.zeros((1,), dtype=x2.dtype)
        b = bias if bias is not None else mx.zeros((1,), dtype=x2.dtype)
        y = _make_relukan_fused_op(k, K, act_id, has_bias)(x2, w_relu, wb, b, params)
    elif act_id in (1, 2, 3, 4) and w_base is not None:
        basis, act_x = _make_relukan_basis_act_op_k(k, K, act_id)(x2, params)
        y = _linear_combine_act(
            basis.reshape(B, D_in * K), w_relu.reshape(D_in * K, D_out),
            act_x, w_base, bias,
        )
    else:
        basis = _make_relukan_basis_op_k(k, K)(x2, params)
        y = _linear_combine_act(
            basis.reshape(B, D_in * K), w_relu.reshape(D_in * K, D_out),
            x2 if (act_id == 5 and w_base is not None) else None, w_base, bias,
        )
    return _restore_leading(y, orig)


@lru_cache(maxsize=64)
def _make_relukan_basis_op_k(k: int, K: int):
    k_fwd = get_metal_kernel("relukan.metal", "relukan_basis_fwd", ("x", "params"), ("basis",))
    k_bwd = get_metal_kernel("relukan.metal", "relukan_basis_bwd_dx", ("x", "dbasis", "params"), ("dx",))

    @mx.custom_function
    def _op(x, params):
        B, D_in = x.shape
        return k_fwd(
            inputs=[x, params],
            template=[("T", x.dtype), ("K_PHASE", k)],
            grid=(D_in, B, 1),
            threadgroup=choose_tg_2d(D_in, B),
            output_shapes=[(B, D_in, K)],
            output_dtypes=[x.dtype],
        )[0]

    @_op.vjp
    def _vjp(primals, cotangent, output):
        x, params = primals
        B, D_in = x.shape
        dx = k_bwd(
            inputs=[x, cotangent, params],
            template=[("T", x.dtype), ("K_PHASE", k)],
            grid=(D_in, B, 1),
            threadgroup=choose_tg_2d(D_in, B),
            output_shapes=[(B, D_in)],
            output_dtypes=[x.dtype],
        )[0]
        return dx, mx.zeros_like(params)

    return _op


@lru_cache(maxsize=128)
def _make_relukan_basis_act_op_k(k: int, K: int, act_id: int):
    k_fwd = get_metal_kernel("relukan.metal", "relukan_basis_act_fwd", ("x", "params"), ("basis", "act_x"))
    k_bwd = get_metal_kernel(
        "relukan.metal", "relukan_basis_act_bwd_dx", ("x", "dbasis", "dact_x", "params"), ("dx",)
    )

    @mx.custom_function
    def _op(x, params):
        B, D_in = x.shape
        basis, act_x = k_fwd(
            inputs=[x, params],
            template=[("T", x.dtype), ("K_PHASE", k), ("ACT", act_id)],
            grid=(D_in, B, 1),
            threadgroup=choose_tg_2d(D_in, B),
            output_shapes=[(B, D_in, K), (B, D_in)],
            output_dtypes=[x.dtype, x.dtype],
        )
        return basis, act_x

    @_op.vjp
    def _vjp(primals, cotangents, outputs):
        x, params = primals
        dbasis, dact_x = cotangents
        B, D_in = x.shape
        dx = k_bwd(
            inputs=[x, dbasis, dact_x, params],
            template=[("T", x.dtype), ("K_PHASE", k), ("ACT", act_id)],
            grid=(D_in, B, 1),
            threadgroup=choose_tg_2d(D_in, B),
            output_shapes=[(B, D_in)],
            output_dtypes=[x.dtype],
        )[0]
        return dx, mx.zeros_like(params)

    return _op


@lru_cache(maxsize=128)
def _make_poly_basis_op(poly_id: int, normalize: int, K: int):
    k_fwd = get_metal_kernel("polynomial.metal", "poly_basis_fwd", ("x", "params"), ("basis",))
    k_bwd = get_metal_kernel("polynomial.metal", "poly_basis_bwd_dx", ("x", "dbasis", "params"), ("dx",))

    @mx.custom_function
    def _op(x, params):
        B, D_in = x.shape
        return k_fwd(
            inputs=[x, params],
            template=[("T", x.dtype), ("POLY_TYPE", poly_id), ("NORMALIZE", normalize)],
            grid=(D_in, B, 1),
            threadgroup=choose_tg_2d(D_in, B),
            output_shapes=[(B, D_in, K)],
            output_dtypes=[x.dtype],
        )[0]

    @_op.vjp
    def _vjp(primals, cotangent, output):
        x, params = primals
        B, D_in = x.shape
        dx = k_bwd(
            inputs=[x, cotangent, params],
            template=[("T", x.dtype), ("POLY_TYPE", poly_id), ("NORMALIZE", normalize)],
            grid=(D_in, B, 1),
            threadgroup=choose_tg_2d(D_in, B),
            output_shapes=[(B, D_in)],
            output_dtypes=[x.dtype],
        )[0]
        return dx, mx.zeros_like(params)

    return _op


@lru_cache(maxsize=128)
def _make_poly_basis_act_op(poly_id: int, normalize: int, K: int, act_id: int):
    k_fwd = get_metal_kernel("polynomial.metal", "poly_basis_act_fwd", ("x", "params"), ("basis", "act_x"))
    k_bwd = get_metal_kernel(
        "polynomial.metal", "poly_basis_act_bwd_dx", ("x", "dbasis", "dact_x", "params"), ("dx",)
    )

    @mx.custom_function
    def _op(x, params):
        B, D_in = x.shape
        basis, act_x = k_fwd(
            inputs=[x, params],
            template=[("T", x.dtype), ("POLY_TYPE", poly_id), ("NORMALIZE", normalize), ("ACT", act_id)],
            grid=(D_in, B, 1),
            threadgroup=choose_tg_2d(D_in, B),
            output_shapes=[(B, D_in, K), (B, D_in)],
            output_dtypes=[x.dtype, x.dtype],
        )
        return basis, act_x

    @_op.vjp
    def _vjp(primals, cotangents, outputs):
        x, params = primals
        dbasis, dact_x = cotangents
        B, D_in = x.shape
        dx = k_bwd(
            inputs=[x, dbasis, dact_x, params],
            template=[("T", x.dtype), ("POLY_TYPE", poly_id), ("NORMALIZE", normalize), ("ACT", act_id)],
            grid=(D_in, B, 1),
            threadgroup=choose_tg_2d(D_in, B),
            output_shapes=[(B, D_in)],
            output_dtypes=[x.dtype],
        )[0]
        return dx, mx.zeros_like(params)

    return _op


@lru_cache(maxsize=128)
def _make_poly_fused_op(poly_id: int, normalize: int, act_id: int, has_bias: bool, K: int):
    k_fwd = get_metal_kernel(
        "polynomial.metal", "poly_fwd_fused",
        ("x", "w_poly", "w_base", "bias", "params"), ("y",),
    )
    basis_op = _make_poly_basis_op(poly_id, normalize, K)

    @mx.custom_function
    def _op(x, w_poly, w_base, bias, params):
        B, _ = x.shape
        D_out = w_poly.shape[2]
        out_dt = _promoted_dtype(x, w_poly, w_base if act_id > 0 else None, bias if has_bias else None)
        gx = (D_out + 3) // 4
        return k_fwd(
            inputs=[x, w_poly, w_base, bias, params],
            template=[
                ("T", out_dt), ("POLY_TYPE", poly_id), ("NORMALIZE", normalize),
                ("ACT", act_id), ("HAS_BIAS", int(has_bias)),
            ],
            grid=(gx, B, 1),
            threadgroup=choose_tg_2d(gx, B),
            output_shapes=[(B, D_out)],
            output_dtypes=[out_dt],
        )[0]

    @_op.vjp
    def _vjp(primals, cotangent, output):
        x, w_poly, _w_base, _bias, _params = primals
        B, D_in = x.shape
        D_out = w_poly.shape[2]

        def _graph(x_, wp_, wb_, b_, p_):
            bas = basis_op(x_, p_)
            y = mx.matmul(bas.reshape(B, D_in * K), wp_.reshape(D_in * K, D_out))
            if act_id > 0:
                y = y + mx.matmul(_apply_base_act_mlx(x_, act_id), wb_)
            if has_bias:
                y = y + b_
            return y

        _, vjps = mx.vjp(_graph, list(primals), [cotangent])
        return tuple(vjps)

    return _op


def poly_kan(
    x: mx.array | np.ndarray,
    w_poly: mx.array,
    w_base: mx.array | None = None,
    bias: mx.array | None = None,
    poly_type: str = "cheby1",
    alpha: float = 0.0,
    beta: float = 0.0,
    normalize: bool = True,
    base_act: str | None = None,
    backend: str = "auto",
) -> mx.array:
    """Zero-spill Orthogonal/Classical Polynomial KAN Metal kernel op."""
    _validate_backend(backend)
    if poly_type not in POLY_TYPE_MAP:
        raise ValueError(f"Unknown poly_type '{poly_type}'. Valid: {sorted(POLY_TYPE_MAP)}.")
    x2, orig = _flatten_leading(x)
    B, D_in = x2.shape
    if D_in < 1:
        raise ValueError(f"Input feature dim must be >= 1, got {D_in}.")
    if w_poly.ndim != 3 or w_poly.shape[0] != D_in:
        raise ValueError(f"w_poly shape {w_poly.shape} incompatible with input dim {D_in}.")
    K = w_poly.shape[1]
    D_out = w_poly.shape[2]
    if D_out < 1:
        raise ValueError(f"Output feature dim must be >= 1, got {D_out}.")
    if K < 2 or K - 1 > 32:
        raise ValueError(f"Polynomial degree {K - 1} must be in [1, 32].")
    if w_base is not None and w_base.shape != (D_in, D_out):
        raise ValueError(f"w_base shape {w_base.shape} expected ({D_in}, {D_out}).")
    if bias is not None and bias.shape != (D_out,):
        raise ValueError(f"bias shape {bias.shape} expected ({D_out},).")
    poly_id = POLY_TYPE_MAP[poly_type]
    if poly_type == "legendre":
        alpha, beta = 0.0, 0.0
    _validate_f32_poly_params(poly_id, alpha, beta)
    act_id_val = _validate_base_act(base_act)
    act_id = act_id_val if w_base is not None else 0
    has_bias = bias is not None
    if B == 0:
        out_dt = _promoted_dtype(x2, w_poly, w_base if act_id > 0 else None, bias if has_bias else None)
        return _restore_leading(mx.zeros((0, D_out), dtype=out_dt), orig)
    params = _cached_poly_params(float(alpha), float(beta), K)

    use_fused = (backend == "fused")
    if use_fused:
        wb = w_base if w_base is not None else mx.zeros((1,), dtype=x2.dtype)
        b = bias if bias is not None else mx.zeros((1,), dtype=x2.dtype)
        y = _make_poly_fused_op(poly_id, int(normalize), act_id, has_bias, K)(x2, w_poly, wb, b, params)
    else:
        if w_base is not None and 1 <= act_id <= 4:
            basis, act_x = _make_poly_basis_act_op(poly_id, int(normalize), K, act_id)(x2, params)
            y = _linear_combine_act(
                basis.reshape(B, D_in * K), w_poly.reshape(D_in * K, D_out),
                act_x, w_base, bias,
            )
        else:
            basis = _make_poly_basis_op(poly_id, int(normalize), K)(x2, params)
            y = _linear_combine(
                basis.reshape(B, D_in * K), w_poly.reshape(D_in * K, D_out),
                x2, w_base, bias, act_id,
            )
    return _restore_leading(y, orig)


@lru_cache(maxsize=64)
def _make_fourier_basis_op(G: int):
    k_fwd = get_metal_kernel("fourier.metal", "fourier_basis_fwd", ("x",), ("basis",))
    k_bwd = get_metal_kernel("fourier.metal", "fourier_basis_bwd_dx", ("x", "dbasis"), ("dx",))
    twoG = 2 * G

    @mx.custom_function
    def _op(x):
        B, D_in = x.shape
        return k_fwd(
            inputs=[x],
            template=[("T", x.dtype), ("G_FREQ", G)],
            grid=(D_in, B, 1),
            threadgroup=choose_tg_2d(D_in, B),
            output_shapes=[(B, D_in, twoG)],
            output_dtypes=[x.dtype],
        )[0]

    @_op.vjp
    def _vjp(primals, cotangent, output):
        x = primals[0] if isinstance(primals, tuple) else primals
        B, D_in = x.shape
        dx = k_bwd(
            inputs=[x, cotangent],
            template=[("T", x.dtype), ("G_FREQ", G)],
            grid=(D_in, B, 1),
            threadgroup=choose_tg_2d(D_in, B),
            output_shapes=[(B, D_in)],
            output_dtypes=[x.dtype],
        )[0]
        return (dx,) if isinstance(primals, tuple) else dx

    return _op


@lru_cache(maxsize=128)
def _make_fourier_basis_act_op(G: int, act_id: int):
    k_fwd = get_metal_kernel("fourier.metal", "fourier_basis_act_fwd", ("x",), ("basis", "act_x"))
    k_bwd = get_metal_kernel("fourier.metal", "fourier_basis_act_bwd_dx", ("x", "dbasis", "dact_x"), ("dx",))
    twoG = 2 * G

    @mx.custom_function
    def _op(x):
        B, D_in = x.shape
        basis, act_x = k_fwd(
            inputs=[x],
            template=[("T", x.dtype), ("G_FREQ", G), ("ACT", act_id)],
            grid=(D_in, B, 1),
            threadgroup=choose_tg_2d(D_in, B),
            output_shapes=[(B, D_in, twoG), (B, D_in)],
            output_dtypes=[x.dtype, x.dtype],
        )
        return basis, act_x

    @_op.vjp
    def _vjp(primals, cotangents, outputs):
        x = primals[0] if isinstance(primals, tuple) else primals
        dbasis, dact_x = cotangents
        B, D_in = x.shape
        dx = k_bwd(
            inputs=[x, dbasis, dact_x],
            template=[("T", x.dtype), ("G_FREQ", G), ("ACT", act_id)],
            grid=(D_in, B, 1),
            threadgroup=choose_tg_2d(D_in, B),
            output_shapes=[(B, D_in)],
            output_dtypes=[x.dtype],
        )[0]
        return (dx,) if isinstance(primals, tuple) else dx

    return _op


@lru_cache(maxsize=64)
def _make_fourier_fused_op(G: int, act_id: int, has_bias: bool):
    k_fwd = get_metal_kernel(
        "fourier.metal", "fourier_fwd_fused",
        ("x", "w_fourier", "w_base", "bias"), ("y",),
    )
    basis_op = _make_fourier_basis_op(G)
    twoG = 2 * G

    @mx.custom_function
    def _op(x, w_fourier, w_base, bias):
        B, _ = x.shape
        D_out = w_fourier.shape[2]
        out_dt = _promoted_dtype(x, w_fourier, w_base if act_id > 0 else None, bias if has_bias else None)
        gx = (D_out + 3) // 4
        return k_fwd(
            inputs=[x, w_fourier, w_base, bias],
            template=[("T", out_dt), ("ACT", act_id), ("HAS_BIAS", int(has_bias))],
            grid=(gx, B, 1),
            threadgroup=choose_tg_2d(gx, B),
            output_shapes=[(B, D_out)],
            output_dtypes=[out_dt],
        )[0]

    @_op.vjp
    def _vjp(primals, cotangent, output):
        x, w_fourier, _w_base, _bias = primals
        B, D_in = x.shape
        D_out = w_fourier.shape[2]

        def _graph(x_, wf_, wb_, b_):
            bas = basis_op(x_)
            y = mx.matmul(bas.reshape(B, D_in * twoG), wf_.reshape(D_in * twoG, D_out))
            if act_id > 0:
                y = y + mx.matmul(_apply_base_act_mlx(x_, act_id), wb_)
            if has_bias:
                y = y + b_
            return y

        _, vjps = mx.vjp(_graph, list(primals), [cotangent])
        return tuple(vjps)

    return _op


def fourier_kan(
    x: mx.array | np.ndarray,
    w_fourier: mx.array,
    w_base: mx.array | None = None,
    bias: mx.array | None = None,
    base_act: str | None = None,
    backend: str = "auto",
) -> mx.array:
    """FourierKAN Metal kernel op with single-sincos recurrence & custom VJP."""
    _validate_backend(backend)
    x2, orig = _flatten_leading(x)
    B, D_in = x2.shape
    if D_in < 1:
        raise ValueError(f"Input feature dim must be >= 1, got {D_in}.")
    if w_fourier.ndim != 3 or w_fourier.shape[0] != D_in or w_fourier.shape[1] < 2 or (w_fourier.shape[1] % 2) != 0:
        raise ValueError(f"w_fourier shape {w_fourier.shape} expected ({D_in}, 2*G, D_out) with G >= 1.")
    twoG = w_fourier.shape[1]
    G = twoG // 2
    D_out = w_fourier.shape[2]
    if D_out < 1:
        raise ValueError(f"Output feature dim must be >= 1, got {D_out}.")
    if w_base is not None and w_base.shape != (D_in, D_out):
        raise ValueError(f"w_base shape {w_base.shape} expected ({D_in}, {D_out}).")
    if bias is not None and bias.shape != (D_out,):
        raise ValueError(f"bias shape {bias.shape} expected ({D_out},).")
    act_id_val = _validate_base_act(base_act)
    act_id = act_id_val if w_base is not None else 0
    has_bias = bias is not None
    if B == 0:
        out_dt = _promoted_dtype(x2, w_fourier, w_base if act_id > 0 else None, bias if has_bias else None)
        return _restore_leading(mx.zeros((0, D_out), dtype=out_dt), orig)

    use_fused = (backend == "fused")
    if use_fused:
        wb = w_base if w_base is not None else mx.zeros((1,), dtype=x2.dtype)
        b = bias if bias is not None else mx.zeros((1,), dtype=x2.dtype)
        y = _make_fourier_fused_op(G, act_id, has_bias)(x2, w_fourier, wb, b)
    elif act_id in (1, 2, 3, 4) and w_base is not None:
        basis, act_x = _make_fourier_basis_act_op(G, act_id)(x2)
        y = _linear_combine_act(
            basis.reshape(B, D_in * twoG), w_fourier.reshape(D_in * twoG, D_out),
            act_x, w_base, bias,
        )
    else:
        basis = _make_fourier_basis_op(G)(x2)
        y = _linear_combine_act(
            basis.reshape(B, D_in * twoG), w_fourier.reshape(D_in * twoG, D_out),
            x2 if (act_id == 5 and w_base is not None) else None, w_base, bias,
        )
    return _restore_leading(y, orig)


@lru_cache(maxsize=64)
def _make_wavkan_op(wtype_id: int, act_id: int, has_bias: bool):
    k_fwd = get_metal_kernel(
        "wavelet.metal", "wavkan_fwd_fused",
        ("x", "w_wav", "mu", "scale", "w_base", "bias"), ("y",),
    )
    k_bwd_dx = get_metal_kernel(
        "wavelet.metal", "wavkan_bwd_dx",
        ("x", "w_wav", "mu", "scale", "w_base", "dy"), ("dx",),
    )
    k_bwd_params = get_metal_kernel(
        "wavelet.metal", "wavkan_bwd_params",
        ("x", "w_wav", "mu", "scale", "dy"),
        ("dw_wav", "dmu", "dscale"),
    )

    @mx.custom_function
    def _op(x, w_wav, mu, scale, w_base, bias):
        B, _ = x.shape
        D_out = w_wav.shape[1]
        out_dt = _promoted_dtype(x, w_wav, mu, scale, w_base if act_id > 0 else None, bias if has_bias else None)
        gx = (D_out + 3) // 4
        tile_b = 4 if B >= 32 else (2 if B >= 8 else 1)
        gy = (B + tile_b - 1) // tile_b
        return k_fwd(
            inputs=[x, w_wav, mu, scale, w_base, bias],
            template=[
                ("T", out_dt), ("WTYPE", wtype_id), ("ACT", act_id),
                ("HAS_BIAS", int(has_bias)), ("TILE_B", tile_b),
            ],
            grid=(gx, gy, 1),
            threadgroup=choose_tg_2d(gx, gy),
            output_shapes=[(B, D_out)],
            output_dtypes=[out_dt],
        )[0]

    @_op.vjp
    def _vjp(primals, cotangent, output):
        x, w_wav, mu, scale, w_base, bias = primals
        dy = cotangent
        B, D_in = x.shape
        D_out = w_wav.shape[1]

        gy_dx = (B + 3) // 4
        tg_y = min(8, max(1, gy_dx))
        dx = k_bwd_dx(
            inputs=[x, w_wav, mu, scale, w_base, dy],
            template=[("T", x.dtype), ("WTYPE", wtype_id), ("ACT", act_id)],
            grid=(32 * D_in, gy_dx, 1),
            threadgroup=(32, tg_y, 1),
            output_shapes=[(B, D_in)],
            output_dtypes=[x.dtype],
        )[0]

        gx_p = (D_out + 3) // 4
        dw_wav_f32, dmu_f32, dscale_f32 = k_bwd_params(
            inputs=[x, w_wav, mu, scale, dy],
            template=[("T", mx.float32), ("WTYPE", wtype_id)],
            grid=(gx_p, D_in, 1),
            threadgroup=choose_tg_2d(gx_p, D_in),
            output_shapes=[(D_in, D_out)] * 3,
            output_dtypes=[mx.float32] * 3,
        )
        dw_base = mx.matmul(_apply_base_act_mlx(x, act_id).T, dy).astype(w_base.dtype) if act_id > 0 else mx.zeros_like(w_base)
        dbias = mx.sum(dy, axis=0).astype(bias.dtype) if has_bias else mx.zeros_like(bias)
        return dx, dw_wav_f32.astype(w_wav.dtype), dmu_f32.astype(mu.dtype), dscale_f32.astype(scale.dtype), dw_base, dbias

    return _op


def wav_kan(
    x: mx.array | np.ndarray,
    w_wav: mx.array,
    mu: mx.array,
    scale: mx.array,
    w_base: mx.array | None = None,
    bias: mx.array | None = None,
    wavelet: str = "mexican_hat",
    base_act: str | None = "silu",
) -> mx.array:
    """Zero-3D-allocation WavKAN Metal kernel op with custom VJP."""
    if wavelet not in WAVELET_TYPE_MAP:
        raise ValueError(f"Unknown wavelet '{wavelet}'. Valid: {sorted(WAVELET_TYPE_MAP)}.")
    x2, orig = _flatten_leading(x)
    B, D_in = x2.shape
    if D_in < 1:
        raise ValueError(f"Input feature dim must be >= 1, got {D_in}.")
    if w_wav.ndim != 2 or w_wav.shape[0] != D_in:
        raise ValueError(f"w_wav shape {w_wav.shape} incompatible with input dim {D_in}.")
    D_out = w_wav.shape[1]
    if D_out < 1:
        raise ValueError(f"Output feature dim must be >= 1, got {D_out}.")
    if mu.shape != (D_in, D_out) or scale.shape != (D_in, D_out):
        raise ValueError(f"mu/scale shape expected ({D_in}, {D_out}), got {mu.shape}/{scale.shape}.")
    if w_base is not None and w_base.shape != (D_in, D_out):
        raise ValueError(f"w_base shape {w_base.shape} expected ({D_in}, {D_out}).")
    if bias is not None and bias.shape != (D_out,):
        raise ValueError(f"bias shape {bias.shape} expected ({D_out},).")
    wtype_id = WAVELET_TYPE_MAP[wavelet]
    act_id_val = _validate_base_act(base_act)
    act_id = act_id_val if w_base is not None else 0
    has_bias = bias is not None
    if B == 0:
        out_dt = _promoted_dtype(x2, w_wav, mu, scale, w_base if act_id > 0 else None, bias if has_bias else None)
        return _restore_leading(mx.zeros((0, D_out), dtype=out_dt), orig)
    wb = w_base if w_base is not None else mx.zeros((1,), dtype=x2.dtype)
    b = bias if bias is not None else mx.zeros((1,), dtype=x2.dtype)
    op = _make_wavkan_op(wtype_id, act_id, has_bias)
    y = op(x2, w_wav, mu, scale, wb, b)
    return _restore_leading(y, orig)


@lru_cache(maxsize=64)
def _make_rational_op(m_deg: int, n_deg: int):
    k_fwd = get_metal_kernel("rational.metal", "rational_fwd", ("x", "a", "b"), ("y",))
    k_bwd_dx = get_metal_kernel("rational.metal", "rational_bwd_dx", ("x", "a", "b", "dy"), ("dx",))
    k_bwd_ab = get_metal_kernel(
        "rational.metal", "rational_bwd_ab",
        ("x", "a", "b", "dy"), ("da", "db"),
        atomic_outputs=True,
    )

    @mx.custom_function
    def _op(x, a, b):
        B, D = x.shape
        out_dt = _promoted_dtype(x, a, b)
        gx = (D + 3) // 4
        return k_fwd(
            inputs=[x, a, b],
            template=[("T", out_dt), ("M_DEG", m_deg), ("N_DEG", n_deg)],
            grid=(gx, B, 1),
            threadgroup=choose_tg_2d(gx, B),
            output_shapes=[(B, D)],
            output_dtypes=[out_dt],
        )[0]

    @_op.vjp
    def _vjp(primals, cotangent, output):
        x, a, b = primals
        dy = cotangent
        B, D = x.shape
        gx = (D + 3) // 4

        dx = k_bwd_dx(
            inputs=[x, a, b, dy],
            template=[("T", x.dtype), ("M_DEG", m_deg), ("N_DEG", n_deg)],
            grid=(gx, B, 1),
            threadgroup=choose_tg_2d(gx, B),
            output_shapes=[(B, D)],
            output_dtypes=[x.dtype],
        )[0]

        chunk_b = 32 if B >= 64 else 16
        num_chunks = (B + chunk_b - 1) // chunk_b
        da_f32, db_f32 = k_bwd_ab(
            inputs=[x, a, b, dy],
            template=[("T", x.dtype), ("M_DEG", m_deg), ("N_DEG", n_deg), ("CHUNK_B", chunk_b)],
            grid=(D, num_chunks, 1),
            threadgroup=choose_tg_2d(D, num_chunks),
            output_shapes=[a.shape, b.shape],
            output_dtypes=[mx.float32, mx.float32],
            init_value=0.0,
        )
        return dx, da_f32.astype(a.dtype), db_f32.astype(b.dtype)

    return _op


def rational_activation(x: mx.array | np.ndarray, a: mx.array, b: mx.array) -> mx.array:
    """Group-wise Safe Pade Rational activation (KAT / GRKAN) with custom VJP."""
    x2, orig = _flatten_leading(x)
    B, D = x2.shape
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[0]:
        raise ValueError(f"a ({a.shape}) and b ({b.shape}) must be 2D with matching num_groups.")
    G = a.shape[0]
    if G < 1 or G > D:
        raise ValueError(f"num_groups ({G}) must satisfy 1 <= num_groups <= input dim ({D}).")
    m_deg = a.shape[1] - 1
    n_deg = b.shape[1]
    if m_deg < 1 or n_deg < 1 or m_deg > 64 or n_deg > 64:
        raise ValueError(f"Rational degrees m ({m_deg}) and n ({n_deg}) must be in [1, 64].")
    if B == 0:
        out_dt = _promoted_dtype(x2, a, b)
        return _restore_leading(mx.zeros((0, D), dtype=out_dt), orig)
    op = _make_rational_op(m_deg, n_deg)
    y = op(x2, a, b)
    return _restore_leading(y, orig)


@lru_cache(maxsize=64)
def _make_im2col_2d_op(kh: int, kw: int, sh: int, sw: int, ph: int, pw: int, dh: int, dw: int):
    k_fwd = get_metal_kernel("conv_kan.metal", "im2col_2d_nhwc", ("x", "cfg"), ("cols",))
    k_bwd = get_metal_kernel("conv_kan.metal", "col2im_2d_nhwc", ("dcols", "cfg"), ("dx",))

    @mx.custom_function
    def _op(x):
        N, H, W, C = x.shape
        H_out = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        W_out = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        cfg = _cached_im2col_2d_fwd_cfg(H_out, W_out, kh, kw, sh, sw, ph, pw, dh, dw)
        patch_dim = kh * kw * C
        hw_out = H_out * W_out
        return k_fwd(
            inputs=[x, cfg],
            template=[("T", x.dtype)],
            grid=(patch_dim, hw_out, N),
            threadgroup=choose_tg_3d(patch_dim, hw_out, N),
            output_shapes=[(N * hw_out, patch_dim)],
            output_dtypes=[x.dtype],
        )[0]

    @_op.vjp
    def _vjp(primals, cotangent, output):
        x = primals[0] if isinstance(primals, tuple) else primals
        N, H, W, C = x.shape
        H_out = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        W_out = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        cfg = _cached_im2col_2d_bwd_cfg(H, W, H_out, W_out, kh, kw, sh, sw, ph, pw, dh, dw, N, C)
        dx = k_bwd(
            inputs=[cotangent, cfg],
            template=[("T", x.dtype)],
            grid=(C, H * W, N),
            threadgroup=choose_tg_3d(C, H * W, N),
            output_shapes=[(N, H, W, C)],
            output_dtypes=[x.dtype],
        )[0]
        return (dx,) if isinstance(primals, tuple) else dx

    return _op


def im2col_2d(
    x: mx.array | np.ndarray,
    kernel_size: tuple[int, int],
    stride: tuple[int, int] = (1, 1),
    padding: tuple[int, int] = (0, 0),
    dilation: tuple[int, int] = (1, 1),
) -> mx.array:
    """NHWC 2D im2col Metal op with zero-atomic gather col2im VJP."""
    x = _to_mx(x)
    if x.ndim != 4:
        raise ValueError(f"im2col_2d expects 4D NHWC tensor, got shape {x.shape}.")
    kh, kw = int(kernel_size[0]), int(kernel_size[1])
    sh, sw = int(stride[0]), int(stride[1])
    ph, pw = int(padding[0]), int(padding[1])
    dh, dw = int(dilation[0]), int(dilation[1])
    if kh < 1 or kw < 1 or sh < 1 or sw < 1 or dh < 1 or dw < 1 or ph < 0 or pw < 0:
        raise ValueError("kernel_size, stride, dilation must be >= 1 and padding must be >= 0.")
    N, H, W, C = x.shape
    if H <= 0 or W <= 0 or C <= 0:
        raise ValueError(f"im2col_2d requires H, W, C >= 1, got shape {x.shape}.")
    H_out = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    W_out = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    if H_out <= 0 or W_out <= 0:
        raise ValueError(f"Invalid output spatial size ({H_out}, {W_out}) for input ({H}, {W}).")
    if N == 0:
        return mx.zeros((0, kh * kw * C), dtype=x.dtype)
    op = _make_im2col_2d_op(kh, kw, sh, sw, ph, pw, dh, dw)
    return op(x)


@lru_cache(maxsize=64)
def _make_im2col_1d_op(k: int, stride: int, pad: int, dilation: int):
    k_fwd = get_metal_kernel("conv_kan.metal", "im2col_1d_nlc", ("x", "cfg"), ("cols",))
    k_bwd = get_metal_kernel("conv_kan.metal", "col2im_1d_nlc", ("dcols", "cfg"), ("dx",))

    @mx.custom_function
    def _op(x):
        N, L, C = x.shape
        L_out = (L + 2 * pad - dilation * (k - 1) - 1) // stride + 1
        cfg = _cached_im2col_1d_fwd_cfg(L_out, k, stride, pad, dilation)
        patch_dim = k * C
        return k_fwd(
            inputs=[x, cfg],
            template=[("T", x.dtype)],
            grid=(patch_dim, L_out, N),
            threadgroup=choose_tg_3d(patch_dim, L_out, N),
            output_shapes=[(N * L_out, patch_dim)],
            output_dtypes=[x.dtype],
        )[0]

    @_op.vjp
    def _vjp(primals, cotangent, output):
        x = primals[0] if isinstance(primals, tuple) else primals
        N, L, C = x.shape
        L_out = (L + 2 * pad - dilation * (k - 1) - 1) // stride + 1
        cfg = _cached_im2col_1d_bwd_cfg(L, L_out, k, stride, pad, dilation, N, C)
        dx = k_bwd(
            inputs=[cotangent, cfg],
            template=[("T", x.dtype)],
            grid=(C, L, N),
            threadgroup=choose_tg_3d(C, L, N),
            output_shapes=[(N, L, C)],
            output_dtypes=[x.dtype],
        )[0]
        return (dx,) if isinstance(primals, tuple) else dx

    return _op


def im2col_1d(
    x: mx.array | np.ndarray,
    kernel_size: int,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
) -> mx.array:
    """NLC 1D im2col Metal op with zero-atomic gather col2im VJP."""
    x = _to_mx(x)
    if x.ndim != 3:
        raise ValueError(f"im2col_1d expects 3D NLC tensor, got shape {x.shape}.")
    k, s, p, d = int(kernel_size), int(stride), int(padding), int(dilation)
    if k < 1 or s < 1 or d < 1 or p < 0:
        raise ValueError("kernel_size, stride, dilation must be >= 1 and padding must be >= 0.")
    N, L, C = x.shape
    if L <= 0 or C <= 0:
        raise ValueError(f"im2col_1d requires L, C >= 1, got shape {x.shape}.")
    L_out = (L + 2 * p - d * (k - 1) - 1) // s + 1
    if L_out <= 0:
        raise ValueError(f"Invalid output length {L_out} for input length {L}.")
    if N == 0:
        return mx.zeros((0, k * C), dtype=x.dtype)
    op = _make_im2col_1d_op(k, s, p, d)
    return op(x)


def baked_lut_kan(
    x: mx.array | np.ndarray,
    lut: mx.array,
    bias: mx.array | None = None,
    x_min: float = -3.0,
    x_max: float = 3.0,
    interp: str = "linear",
) -> mx.array:
    """Baked-LUT Metal inference kernel (linear or Catmull-Rom cubic interpolation)."""
    if interp not in ("linear", "cubic"):
        raise ValueError(f"Unknown interp '{interp}'. Use 'linear' or 'cubic'.")
    x2, orig = _flatten_leading(x)
    B, D_in = x2.shape
    if D_in < 1:
        raise ValueError(f"Input feature dim must be >= 1, got {D_in}.")
    if lut.ndim != 3 or lut.shape[0] != D_in or lut.shape[1] < 2 or lut.shape[2] < 1:
        raise ValueError(f"lut shape {lut.shape} expected ({D_in}, L>=2, D_out>=1).")
    L = lut.shape[1]
    D_out = lut.shape[2]
    _validate_f32_lut_range(x_min, x_max, L)
    if bias is not None and bias.shape != (D_out,):
        raise ValueError(f"bias shape {bias.shape} expected ({D_out},).")
    out_dt = _promoted_dtype(x2, lut, bias)
    if B == 0:
        return _restore_leading(mx.zeros((0, D_out), dtype=out_dt), orig)
    params = _cached_lut_params(float(x_min), float(x_max), L)

    interp_id = 1 if interp == "cubic" else 0
    has_bias = bias is not None
    b = bias if bias is not None else mx.zeros((1,), dtype=out_dt)

    kern = get_metal_kernel(
        "inference.metal", "lut_fwd_fused",
        ("x", "lut", "bias", "params"), ("y",),
    )
    gx = (D_out + 3) // 4
    y = kern(
        inputs=[x2, lut, b, params],
        template=[("T", out_dt), ("INTERP", interp_id), ("HAS_BIAS", int(has_bias))],
        grid=(gx, B, 1),
        threadgroup=choose_tg_2d(gx, B),
        output_shapes=[(B, D_out)],
        output_dtypes=[out_dt],
    )[0]
    return _restore_leading(y, orig)
