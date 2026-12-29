"""High-level mlx.nn.Module layers for all Kolmogorov-Arnold Network (KAN) variants."""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable
from typing import Any, cast

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten

from . import native
from .kernels import (
    ACT_MAP,
    baked_lut_kan,
    bspline_basis,
    bspline_kan,
    fourier_kan,
    poly_kan,
    rational_activation,
    rbf_kan,
    relu_kan,
    wav_kan,
)
from .kernels.functional import (
    _F32_TINY,
    POLY_TYPE_MAP,
    _apply_base_act_mlx,
    _promoted_dtype,
    _relu_anchor_params,
    _validate_f32_lut_range,
    _validate_f32_poly_params,
    _validate_f32_relu_range,
)


def _require_int(v: Any, name: str) -> int:
    if isinstance(v, bool) or not isinstance(v, numbers.Integral):
        raise ValueError(f"{name} must be an int, got {type(v).__name__}.")  # noqa: TRY004
    return int(v)


def _ensure_mx(x: mx.array | np.ndarray) -> mx.array:
    if isinstance(x, np.ndarray):
        if not x.dtype.isnative:
            x = np.ascontiguousarray(x, dtype=x.dtype.newbyteorder("="))
        elif any(s < 0 for s in x.strides):
            x = np.ascontiguousarray(x)
        return mx.array(x)
    return x


def _infer_layer_dtype(module: nn.Module) -> mx.Dtype:
    for tree in (module.trainable_parameters(), module.parameters()):
        flat_params: Any = tree_flatten(tree)
        for name, param in flat_params:
            if name == "grid" or name.endswith(".grid"):
                continue
            if isinstance(param, mx.array) and mx.issubdtype(param.dtype, mx.floating):
                return param.dtype
    return mx.float32


def _set_dtype_preserving_bspline_grids(
    module: nn.Module,
    dtype: mx.Dtype,
    predicate: Callable[[Any], bool] | None = None,
) -> None:
    saved_grids: list[tuple[Any, mx.array]] = []
    for _, sub in module.named_modules():
        if isinstance(sub, BSplineKANLayer):
            saved_grids.append((sub, sub.grid))
    nn.Module.set_dtype(module, dtype, predicate=predicate)
    for sub, orig_grid in saved_grids:
        sub.grid = orig_grid
        sub.freeze(keys=["grid"], recurse=False)


def _unfreeze_preserving_frozen_buffers(
    module: nn.Module,
    keys: str | list[str] | None = None,
    strict: bool = False,
    recurse: bool = True,
) -> nn.Module:
    nn.Module.unfreeze(module, keys=keys, strict=strict, recurse=recurse)
    mods = module.named_modules() if recurse else [("", module)]
    for _, sub in mods:
        if isinstance(sub, BSplineKANLayer):
            sub.freeze(keys=["grid"], recurse=False)
        elif isinstance(sub, FastKANLayer) and not sub.learn_grid:
            sub.freeze(keys=["centers", "inv_scale"], recurse=False)
        elif isinstance(sub, BakedLUTKANLayer):
            sub.freeze(recurse=True)
    return module


def _opt_f32_nps(*arrs: mx.array | None) -> list[Any]:
    to_eval = []
    casted: list[mx.array | None] = []
    for a in arrs:
        if a is None:
            casted.append(None)
        elif isinstance(a, mx.array):
            a32 = a if a.dtype == mx.float32 else a.astype(mx.float32, stream=mx.cpu)
            casted.append(a32)
            to_eval.append(a32)
        else:
            casted.append(a)
    if to_eval:
        try:
            mx.eval(*to_eval)
        except Exception as exc:
            if native._is_transform_eval_error(exc):
                raise RuntimeError(
                    "AMX / native C backend is inference-only and cannot be used inside "
                    "MLX autograd transformations (grad / value_and_grad). "
                    "Use backend='auto' or 'metal' for training."
                ) from exc
            raise
    out: list[np.ndarray | None] = []
    for a in casted:
        if a is None:
            out.append(None)
        else:
            np_a = np.asarray(a, dtype=np.float32)
            out.append(
                np_a
                if (np_a.dtype == np.float32 and np_a.flags.c_contiguous and np_a.flags.aligned)
                else np.array(np_a, dtype=np.float32, order="C", copy=True)
            )
    return out


_F32_FTZ_SCALE = 1.8446744073709552e19  # 2^64 (prevents Metal GPU subnormal FTZ)
_F32_FTZ_INV_SCALE = 5.421010862427522e-20  # 2^-64
_F32_SUB_P64 = 2.5849394142282115e-26  # 2^(-149 + 64)


def _scale_p64_mlx(v: mx.array) -> mx.array:
    bits = v.view(mx.uint32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    is_sub = (exp == 0) & (mant != 0)
    mag = mant.astype(mx.float32) * _F32_SUB_P64
    sub_scaled = mx.where((bits & 0x80000000) != 0, -mag, mag)
    return mx.where(is_sub, sub_scaled, v * _F32_FTZ_SCALE)


def _rbf_scaled_diff_mlx(x: mx.array, centers: mx.array, inv_scale: mx.array) -> mx.array:
    out_dt = _promoted_dtype(x, centers, inv_scale)
    x32 = x.astype(mx.float32)
    c32 = centers.astype(mx.float32)
    s32 = inv_scale.astype(mx.float32)
    pre = (mx.abs(s32) > 1e20) & (mx.abs(c32) < 1e15)
    u_std = (x32 - c32) * s32
    u_pre = (_scale_p64_mlx(x32) - _scale_p64_mlx(c32)) * (s32 * _F32_FTZ_INV_SCALE)
    return mx.where(pre, u_pre, u_std).astype(out_dt)


def _make_uniform_grid(
    in_features: int,
    grid_size: int,
    spline_order: int,
    grid_range: tuple[float, float] = (-1.0, 1.0),
) -> mx.array:
    lo, hi = float(grid_range[0]), float(grid_range[1])
    h = (hi - lo) / float(grid_size)
    ext_lo = lo - spline_order * h
    ext_hi = hi + spline_order * h
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        ext_lo32 = float(np.float32(ext_lo))
        ext_hi32 = float(np.float32(ext_hi))
        h32 = float(np.float32(h))
    if not (math.isfinite(ext_lo32) and math.isfinite(ext_hi32) and math.isfinite(h32) and h32 >= _F32_TINY):
        raise ValueError(
            f"BSpline grid_range ({lo}, {hi}) with grid_size={grid_size}, spline_order={spline_order} "
            f"overflows or underflows float32."
        )
    knots_np = np.linspace(ext_lo, ext_hi, grid_size + 2 * spline_order + 1, dtype=np.float64).astype(np.float32)
    if not (np.all(np.isfinite(knots_np)) and np.all(knots_np[1:] > knots_np[:-1])):
        raise ValueError(
            f"BSpline grid_range ({lo}, {hi}) with grid_size={grid_size}, spline_order={spline_order} "
            f"cannot form strictly increasing float32 knots."
        )
    knots = mx.array(knots_np)
    return mx.array(mx.broadcast_to(knots[None, :], (in_features, knots.shape[0])))


def _kaiming_init(shape: tuple[int, ...], fan_in: int, scale: float = 1.0, dtype=mx.float32) -> mx.array:
    std = scale / math.sqrt(max(1, fan_in))
    return (mx.random.normal(shape) * std).astype(dtype)


@mx.custom_function
def _amx_no_grad_barrier(x: mx.array, param: mx.array, y: mx.array) -> mx.array:
    """Identity in forward; raises a clear error if differentiated via MLX autograd."""
    return y


@_amx_no_grad_barrier.vjp
def _amx_no_grad_barrier_vjp(primals, cotangent, output):
    raise RuntimeError(
        "AMX backend is inference-only and does not support MLX autograd. "
        "Use backend='auto' or 'metal' for training."
    )


def _amx_return_with_barrier(
    x: mx.array | np.ndarray,
    param: mx.array,
    y_np: np.ndarray,
    *extra_params: mx.array | None,
) -> mx.array | np.ndarray:
    if isinstance(x, np.ndarray):
        return y_np
    x_mx = _ensure_mx(x)
    x_dt = x_mx if mx.issubdtype(x_mx.dtype, mx.floating) else mx.array(0.0, dtype=mx.float32)
    out_dt = _promoted_dtype(x_dt, param, *extra_params)
    x_barrier = x_mx.astype(mx.float32, stream=mx.cpu) if x_mx.dtype == mx.float64 else x_mx
    p0 = param.reshape(-1)[:1]
    anchor = mx.sum(p0.astype(mx.float32, stream=mx.cpu) if param.dtype == mx.float64 else p0.astype(mx.float32))
    for p in extra_params:
        if isinstance(p, mx.array):
            p1 = p.reshape(-1)[:1]
            p32 = p1.astype(mx.float32, stream=mx.cpu) if p.dtype == mx.float64 else p1.astype(mx.float32)
            anchor = anchor + mx.sum(p32)
    if out_dt == mx.float64:
        out32 = cast(mx.array, _amx_no_grad_barrier(x_barrier, anchor, mx.array(y_np, dtype=mx.float32)))
        return out32.astype(mx.float64, stream=mx.cpu)
    return cast(mx.array, _amx_no_grad_barrier(x_barrier, anchor, mx.array(y_np, dtype=out_dt)))


_VALID_LAYER_BACKENDS = ("auto", "metal", "gemm", "fused", "amx")


def _validate_layer_args(base_activation: str | None, backend: str) -> None:
    if base_activation not in ACT_MAP:
        raise ValueError(f"Unknown base_activation '{base_activation}'.")
    if backend not in _VALID_LAYER_BACKENDS:
        raise ValueError(f"Unknown backend '{backend}'. Valid: {_VALID_LAYER_BACKENDS}.")


def _clone_norm(norm: nn.Module | None, dtype: mx.Dtype | None = None) -> nn.Module | None:
    if norm is None:
        return None
    if isinstance(norm, nn.LayerNorm):
        weight = getattr(norm, "weight", None)
        bias = getattr(norm, "bias", None)
        dims = weight.shape[0] if weight is not None else norm.dims
        cloned = nn.LayerNorm(
            dims=dims,
            eps=norm.eps,
            affine=weight is not None,
            bias=bias is not None,
        )
        if weight is not None:
            cloned.weight = mx.array(weight)
        if bias is not None:
            cloned.bias = mx.array(bias)
        if dtype is not None:
            cloned.set_dtype(dtype)
        return cloned
    if isinstance(norm, nn.RMSNorm):
        weight = getattr(norm, "weight", None)
        dims = weight.shape[0] if weight is not None else norm.dims
        cloned_rms = nn.RMSNorm(dims=dims, eps=norm.eps)
        if weight is not None:
            cloned_rms.weight = mx.array(weight)
        if dtype is not None:
            cloned_rms.set_dtype(dtype)
        return cloned_rms
    return norm


class KANLayerBase(nn.Module):
    """Abstract base class for all mlx_kans KAN layers."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        in_f = _require_int(in_features, "in_features")
        out_f = _require_int(out_features, "out_features")
        if in_f < 1 or out_f < 1:
            raise ValueError(
                f"in_features and out_features must be >= 1, got ({in_features}, {out_features})."
            )
        self.in_features = in_f
        self.out_features = out_f

    def _amx_return(
        self,
        x: mx.array | np.ndarray,
        param: mx.array,
        y_np: np.ndarray,
        *extra_params: mx.array | None,
    ):
        return _amx_return_with_barrier(x, param, y_np, *extra_params)

    def _prepare_edges_input(self, x: mx.array | np.ndarray) -> tuple[mx.array, tuple[int, ...]]:
        x = _ensure_mx(x)
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError(f"Expected x last dim == {self.in_features}, got shape {x.shape}.")
        if not mx.issubdtype(x.dtype, mx.floating):
            x = x.astype(mx.float32)
        orig = x.shape
        x2 = x if x.ndim == 2 else x.reshape(-1, self.in_features)
        return x2, orig

    def _restore_edges_output(self, out_b_out_in: mx.array, orig: tuple[int, ...]) -> mx.array:
        if len(orig) == 2:
            return out_b_out_in
        return out_b_out_in.reshape(*orig[:-1], self.out_features, self.in_features)

    def set_dtype(self, dtype: mx.Dtype, predicate: Callable[[Any], bool] | None = None) -> None:
        _set_dtype_preserving_bspline_grids(self, dtype, predicate=predicate)

    def unfreeze(
        self,
        keys: str | list[str] | None = None,
        strict: bool = False,
        recurse: bool = True,
    ) -> nn.Module:
        return _unfreeze_preserving_frozen_buffers(self, keys=keys, strict=strict, recurse=recurse)

    def forward_amx(self, x: np.ndarray | mx.array) -> np.ndarray:
        """Run inference on CPU using Apple Accelerate (AMX) and ARM64 NEON."""
        raise NotImplementedError(f"{type(self).__name__} does not implement forward_amx().")

    def regularization_loss(self, l1_weight: float = 1.0, entropy_weight: float = 0.0) -> mx.array:
        """Compute L1 + entropy sparsity regularization over trainable edge weights."""
        _non_edge_suffixes = (
            "bias", "norm.weight", "scale", "mu", "centers", "inv_scale", "rational.a", "rational.b"
        )
        total = mx.array(0.0, dtype=mx.float32)
        flat_params: Any = tree_flatten(self.trainable_parameters())
        for name, param in flat_params:
            if not isinstance(param, mx.array):
                continue
            if any(name == s or name.endswith("." + s) for s in _non_edge_suffixes):
                continue
            abs_p = mx.abs(param.astype(mx.float32))
            l1 = mx.mean(abs_p)
            total = total + l1_weight * l1
            if entropy_weight > 0.0:
                s = mx.sum(abs_p)
                safe_s = mx.where(s > 0.0, s, mx.array(1.0, dtype=mx.float32))
                p = mx.where(s > 0.0, abs_p / safe_s, mx.zeros_like(abs_p))
                safe_p = mx.where(p > 0.0, p, mx.ones_like(p))
                ent = -mx.sum(mx.where(p > 0.0, p * mx.log(safe_p), mx.zeros_like(p)))
                total = total + entropy_weight * ent
        return total

    def _prepare_edge_grid_input(self, t: mx.array | np.ndarray) -> mx.array:
        t = _ensure_mx(t)
        if t.ndim != 1:
            raise ValueError(f"Expected 1D grid t [L], got shape {t.shape}.")
        if not mx.issubdtype(t.dtype, mx.floating):
            t = t.astype(mx.float32)
        return t

    def eval_edge_grid(self, t: mx.array | np.ndarray) -> mx.array:
        """Evaluate every univariate edge phi_{d, o}(t_l) on 1D grid t [L].

        Returns array of shape [D_in, L, D_out] (WITHOUT bias).
        Subclasses may override for analytical speed; default probes one input at a time.
        """
        t = self._prepare_edge_grid_input(t)
        if t.shape[0] == 0:
            z0 = mx.zeros((0, self.in_features), dtype=t.dtype)
            out_dt = self(z0).dtype
            return mx.zeros((self.in_features, 0, self.out_features), dtype=out_dt)
        z0 = mx.zeros((1, self.in_features), dtype=t.dtype)
        edges = []
        y0 = self(z0)[0]
        bias = getattr(self, "bias", None)
        origin_offset = (y0 - bias) / float(self.in_features) if bias is not None else (y0 / float(self.in_features))
        for d in range(self.in_features):
            mask = (mx.arange(self.in_features) == d)[None, :]
            x_probe = mx.where(mask, t[:, None], mx.zeros((t.shape[0], self.in_features), dtype=t.dtype))
            yd = self(x_probe) - y0[None, :] + origin_offset[None, :]
            edges.append(yd)
        return mx.stack(edges, axis=0)

    def bake_lut(
        self,
        lut_size: int = 256,
        x_range: tuple[float, float] = (-3.0, 3.0),
        interp: str = "linear",
        dtype: mx.Dtype | None = None,
        backend: str | None = None,
    ) -> BakedLUTKANLayer:
        """Sample edge functions into a uniform lookup table for inference."""
        lut_size = _require_int(lut_size, "lut_size")
        if lut_size < 2 or lut_size > (1 << 24) + 1:
            raise ValueError(f"lut_size must be in [2, {(1 << 24) + 1}], got {lut_size}.")
        x_min, x_max = float(x_range[0]), float(x_range[1])
        _validate_f32_lut_range(x_min, x_max, lut_size)
        if interp not in ("linear", "cubic"):
            raise ValueError(f"Unknown interp '{interp}'. Use 'linear' or 'cubic'.")
        if backend is None:
            backend = "amx" if getattr(self, "backend", None) == "amx" else "metal"
        if backend not in ("metal", "auto", "amx"):
            raise ValueError(f"Unknown backend '{backend}'. Use 'metal', 'auto', or 'amx'.")
        target_dtype = dtype if dtype is not None else _infer_layer_dtype(self)
        lo32 = float(np.float32(x_min))
        hi32 = float(np.float32(x_max))
        t = mx.array(np.linspace(lo32, hi32, lut_size, dtype=np.float64).astype(np.float32))
        lut = self.eval_edge_grid(t).astype(target_dtype)  # [D_in, L, D_out]
        bias = getattr(self, "bias", None)
        norm = _clone_norm(getattr(self, "norm", None), dtype=target_dtype)
        if bias is not None:
            bias = mx.array(bias).astype(target_dtype)
        return BakedLUTKANLayer(
            lut=lut,
            bias=bias,
            x_min=x_min,
            x_max=x_max,
            interp=interp,
            backend=backend,
            norm=norm,
        )

    def suggest_symbolic(
        self,
        in_idx: int,
        out_idx: int,
        x_range: tuple[float, float] = (-2.0, 2.0),
        n_samples: int = 200,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Fit top-k analytic symbolic expressions to edge (in_idx -> out_idx) in C."""
        in_idx = _require_int(in_idx, "in_idx")
        out_idx = _require_int(out_idx, "out_idx")
        n_samples = _require_int(n_samples, "n_samples")
        top_k = _require_int(top_k, "top_k")
        if not (0 <= in_idx < self.in_features):
            raise IndexError(f"in_idx ({in_idx}) out of range [0, {self.in_features}).")
        if not (0 <= out_idx < self.out_features):
            raise IndexError(f"out_idx ({out_idx}) out of range [0, {self.out_features}).")
        lo, hi = float(x_range[0]), float(x_range[1])
        if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
            raise ValueError(f"x_range must be finite with hi > lo, got {x_range}.")
        if n_samples < 4:
            raise ValueError(f"n_samples must be >= 4, got {n_samples}.")
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}.")
        t = mx.array(np.linspace(lo, hi, n_samples, dtype=np.float64).astype(np.float32))
        edges = self.eval_edge_grid(t)
        y_edge = edges[in_idx, :, out_idx]
        mx.eval(t, y_edge)
        return native.fit_symbolic_1d(t, y_edge, top_k=top_k)

    def edge_scores(self, x: mx.array | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute ARM64 NEON L1 and L2 edge importance matrices [D_out, D_in]."""
        x = _ensure_mx(x)
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError(f"Expected x last dim == {self.in_features}, got shape {x.shape}.")
        x2 = x.reshape(-1, self.in_features)
        if x2.shape[0] == 0:
            raise ValueError("edge_scores requires at least 1 sample (got empty batch).")
        y_edges = self.eval_edges_batch(x2)
        mx.eval(y_edges)
        return native.edge_importance(y_edges)

    def eval_edges_batch(self, x: mx.array) -> mx.array:
        """Evaluate edge outputs [..., D_out, D_in] for batch x [..., D_in]."""
        x2, orig = self._prepare_edges_input(x)
        z0 = mx.zeros((1, self.in_features), dtype=x2.dtype)
        y0 = self(z0)[0]
        bias = getattr(self, "bias", None)
        origin_offset = (y0 - bias) / float(self.in_features) if bias is not None else (y0 / float(self.in_features))
        cols = []
        zeros = mx.zeros_like(x2)
        for d in range(self.in_features):
            mask = (mx.arange(self.in_features) == d)[None, :]
            cols.append(self(mx.where(mask, x2, zeros)) - y0[None, :] + origin_offset[None, :])
        return self._restore_edges_output(mx.stack(cols, axis=2), orig)


class BSplineKANLayer(KANLayerBase):
    """B-Spline Kolmogorov-Arnold Network layer (Liu et al., 2024).

    Uses fused sparse-support Cox-de Boor Metal kernels (only k+1 active basis
    functions evaluated per input!) and C fp64 Cholesky solver for adaptive grid
    updates and grid extension/refinement.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: tuple[float, float] = (-1.0, 1.0),
        base_activation: str | None = "silu",
        use_bias: bool = True,
        scale_noise: float = 0.1,
        scale_base: float = 1.0,
        scale_spline: float = 1.0,
        backend: str = "auto",
        dtype: mx.Dtype = mx.float32,
    ):
        super().__init__(in_features, out_features)
        _validate_layer_args(base_activation, backend)
        grid_size = _require_int(grid_size, "grid_size")
        spline_order = _require_int(spline_order, "spline_order")
        if grid_size < 1:
            raise ValueError(f"grid_size must be >= 1, got {grid_size}.")
        if spline_order < 1 or spline_order > 15:
            raise ValueError(f"spline_order must be in [1, 15], got {spline_order}.")
        lo, hi = float(grid_range[0]), float(grid_range[1])
        if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
            raise ValueError(f"grid_range must be finite with hi > lo, got {grid_range}.")
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.grid_range = grid_range
        self.base_activation = base_activation
        self.use_bias = bool(use_bias)
        self.backend = backend

        K = self.grid_size + self.spline_order
        self.grid = _make_uniform_grid(in_features, self.grid_size, self.spline_order, grid_range)
        self.freeze(keys=["grid"], recurse=False)

        self.w_spl = _kaiming_init(
            (in_features, K, out_features),
            fan_in=in_features * K,
            scale=scale_spline * scale_noise,
            dtype=dtype,
        )
        self.w_base: mx.array | None
        if base_activation is not None and base_activation != "none":
            self.w_base = _kaiming_init((in_features, out_features), fan_in=in_features, scale=scale_base, dtype=dtype)
        else:
            self.w_base = None
        self.bias = mx.zeros((out_features,), dtype=dtype) if use_bias else None

    def set_dtype(self, dtype: mx.Dtype, predicate: Callable[[Any], bool] | None = None) -> None:
        """Cast module parameters to `dtype`, preserving the float32 spline knot `grid`."""
        orig_grid = self.grid
        super().set_dtype(dtype, predicate=predicate)
        self.grid = orig_grid
        self.freeze(keys=["grid"], recurse=False)

    def __call__(self, x: mx.array | np.ndarray) -> mx.array:
        if self.backend == "amx":
            return self._amx_return(x, self.w_spl, self.forward_amx(x), self.w_base, self.bias)
        return bspline_kan(
            x=x,
            grid=self.grid,
            w_spl=self.w_spl,
            w_base=self.w_base,
            bias=self.bias,
            k=self.spline_order,
            base_act=self.base_activation,
            backend=self.backend,
        )

    def forward_amx(self, x: np.ndarray | mx.array) -> np.ndarray:
        """Run B-Spline KAN on Apple Silicon AMX (Accelerate cblas_sgemm) + ARM64 NEON."""
        grid, w_spl, w_base, bias = _opt_f32_nps(self.grid, self.w_spl, self.w_base, self.bias)
        return native.amx_bspline_forward(
            x, grid, w_spl, w_base, bias,
            G=self.grid_size,
            k=self.spline_order,
            base_act=self.base_activation,
        )

    def _eval_basis(self, x2: mx.array) -> mx.array:
        if self.backend == "amx" or not mx.metal.is_available():
            basis_np = native.bspline_basis_cpu(x2, self.grid, G=self.grid_size, k=self.spline_order)
            return mx.array(basis_np, dtype=x2.dtype)
        return bspline_basis(x2, self.grid, k=self.spline_order)

    def eval_edge_grid(self, t: mx.array | np.ndarray) -> mx.array:
        t = self._prepare_edge_grid_input(t)
        L = t.shape[0]
        if L == 0:
            out_dt = _promoted_dtype(t, self.w_spl, self.w_base)
            return mx.zeros((self.in_features, 0, self.out_features), dtype=out_dt)
        x_in = mx.broadcast_to(t[:, None], (L, self.in_features))
        basis = self._eval_basis(x_in)
        out = mx.matmul(mx.transpose(basis, (1, 0, 2)), self.w_spl)
        if self.w_base is not None and self.base_activation not in (None, "none"):
            act_t = _apply_base_act_mlx(t, ACT_MAP[self.base_activation])
            out = out + act_t[None, :, None] * self.w_base[:, None, :]
        return out

    def eval_edges_batch(self, x: mx.array) -> mx.array:
        x2, orig = self._prepare_edges_input(x)
        basis = self._eval_basis(x2)
        spl = mx.matmul(mx.transpose(basis, (1, 0, 2)), self.w_spl)
        if self.w_base is not None and self.base_activation not in (None, "none"):
            act_x = _apply_base_act_mlx(x2, ACT_MAP[self.base_activation])
            spl = spl + act_x.T[:, :, None] * self.w_base[:, None, :]
        return self._restore_edges_output(mx.transpose(spl, (1, 2, 0)), orig)

    def update_grid(
        self,
        x: mx.array | np.ndarray,
        grid_eps: float = 0.02,
        margin: float = 0.01,
        ridge_lambda: float = 1e-5,
    ) -> None:
        """Adapt knot grid to input distribution x and preserve learned spline via C Cholesky solver."""
        x = _ensure_mx(x)
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError(f"Expected x last dim == {self.in_features}, got shape {x.shape}.")
        x2 = x.reshape(-1, self.in_features).astype(mx.float32)
        if x2.shape[0] == 0:
            raise ValueError("update_grid requires at least 1 sample (got empty batch).")
        if not (
            math.isfinite(float(grid_eps))
            and 0.0 <= float(grid_eps) <= 1.0
            and math.isfinite(float(margin))
            and float(margin) >= 0.0
            and math.isfinite(float(ridge_lambda))
            and float(ridge_lambda) >= 0.0
        ):
            raise ValueError(
                f"grid_eps ({grid_eps}) must be in [0, 1], margin ({margin}) >= 0, "
                f"and ridge_lambda ({ridge_lambda}) >= 0 (all finite)."
            )
        old_basis = self._eval_basis(x2)
        y_spl = mx.transpose(mx.matmul(mx.transpose(old_basis, (1, 0, 2)), self.w_spl.astype(mx.float32)), (1, 0, 2))
        mx.eval(x2, y_spl)

        new_grid = native.compute_adaptive_grid(
            x2, G=self.grid_size, k=self.spline_order, grid_eps=grid_eps, margin=margin
        )
        new_coef_odk = native.fit_bspline_coeffs(
            x2, y_spl, new_grid, G_new=self.grid_size, k=self.spline_order, ridge_lambda=ridge_lambda
        )
        self.grid = new_grid
        self.w_spl = mx.transpose(new_coef_odk, (1, 2, 0)).astype(self.w_spl.dtype)

    def extend_grid(
        self,
        new_grid_size: int,
        x: mx.array | None = None,
        grid_eps: float = 0.02,
        margin: float = 0.01,
        ridge_lambda: float = 1e-5,
    ) -> None:
        """Refine B-spline grid to higher resolution (coarse-to-fine KAN training!)."""
        new_grid_size = _require_int(new_grid_size, "new_grid_size")
        if new_grid_size <= self.grid_size:
            raise ValueError(f"new_grid_size ({new_grid_size}) must exceed current grid_size ({self.grid_size}).")
        if not (
            math.isfinite(float(grid_eps))
            and 0.0 <= float(grid_eps) <= 1.0
            and math.isfinite(float(margin))
            and float(margin) >= 0.0
            and math.isfinite(float(ridge_lambda))
            and float(ridge_lambda) >= 0.0
        ):
            raise ValueError(
                f"grid_eps ({grid_eps}) must be in [0, 1], margin ({margin}) >= 0, "
                f"and ridge_lambda ({ridge_lambda}) >= 0 (all finite)."
            )
        if x is None:
            k = self.spline_order
            G = self.grid_size
            mx.eval(self.grid)
            grid_np = np.asarray(self.grid, dtype=np.float32)
            lo64 = grid_np[:, k].astype(np.float64)
            hi64 = grid_np[:, G + k].astype(np.float64)
            n_pts = max(128, new_grid_size * 16)
            u64 = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)[:, None]
            x2_np = (lo64[None, :] * (1.0 - u64) + hi64[None, :] * u64).astype(np.float32)
            x2_np[0] = grid_np[:, k]
            x2_np[-1] = grid_np[:, G + k]
            x2 = mx.array(x2_np)
            grid_eps = 1.0
            margin = 0.0
        else:
            x = _ensure_mx(x)
            if x.ndim < 1 or x.shape[-1] != self.in_features:
                raise ValueError(f"Expected x last dim == {self.in_features}, got shape {x.shape}.")
            x2 = x.reshape(-1, self.in_features).astype(mx.float32)
            if x2.shape[0] == 0:
                raise ValueError("extend_grid requires at least 1 sample when x is provided (got empty batch).")

        old_basis = self._eval_basis(x2)
        y_spl = mx.transpose(mx.matmul(mx.transpose(old_basis, (1, 0, 2)), self.w_spl.astype(mx.float32)), (1, 0, 2))
        mx.eval(x2, y_spl)

        new_grid = native.compute_adaptive_grid(
            x2, G=new_grid_size, k=self.spline_order, grid_eps=grid_eps, margin=margin
        )
        new_coef_odk = native.fit_bspline_coeffs(
            x2, y_spl, new_grid, G_new=new_grid_size, k=self.spline_order, ridge_lambda=ridge_lambda
        )
        self.grid_size = int(new_grid_size)
        self.grid = new_grid
        self.w_spl = mx.transpose(new_coef_odk, (1, 2, 0)).astype(self.w_spl.dtype)


class FastKANLayer(KANLayerBase):
    """FastKAN (Li, 2024): Gaussian RBF approximation to B-spline KAN.

    Supports both fixed and learnable RBF centers & bandwidths, shared or per-input
    grids, and optional LayerNorm input conditioning.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_grids: int = 8,
        grid_range: tuple[float, float] = (-2.0, 2.0),
        base_activation: str | None = "silu",
        use_layernorm: bool = False,
        learn_grid: bool = False,
        per_input_grid: bool = False,
        use_bias: bool = True,
        backend: str = "auto",
        dtype: mx.Dtype = mx.float32,
    ):
        super().__init__(in_features, out_features)
        _validate_layer_args(base_activation, backend)
        num_grids = _require_int(num_grids, "num_grids")
        if num_grids < 1:
            raise ValueError(f"num_grids must be >= 1, got {num_grids}.")
        lo, hi = float(grid_range[0]), float(grid_range[1])
        if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
            raise ValueError(f"grid_range must be finite with hi > lo, got {grid_range}.")
        self.num_grids = num_grids
        self.base_activation = base_activation
        self.learn_grid = bool(learn_grid)
        self.per_input_grid = bool(per_input_grid)
        self.backend = backend
        self._mode = "gaussian"

        lo, hi = float(grid_range[0]), float(grid_range[1])
        h = (hi - lo) / max(1, num_grids - 1)
        inv_h = 1.0 / h
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            inv_h32 = float(np.float32(inv_h))
        if not (math.isfinite(inv_h32) and inv_h32 >= _F32_TINY):
            raise ValueError(f"FastKAN grid_range ({lo}, {hi}) with num_grids={num_grids} overflows or underflows normal float32.")
        if num_grids == 1:
            c1d = mx.array([0.5 * (lo + hi)], dtype=dtype)
        else:
            c1d_np = np.linspace(lo, hi, num_grids, dtype=np.float64).astype(np.float32)
            c1d = mx.array(c1d_np).astype(dtype)
        s1d = mx.full((num_grids,), inv_h, dtype=dtype)
        if not bool(mx.all(mx.isfinite(c1d)).item() and mx.all(mx.isfinite(s1d)).item()):
            raise ValueError(f"FastKAN grid_range ({lo}, {hi}) with num_grids={num_grids} overflows dtype {dtype}.")
        if num_grids > 1:
            c_chk = np.asarray(c1d if c1d.dtype == mx.float32 else c1d.astype(mx.float32))
            if not bool(np.all(c_chk[1:] > c_chk[:-1])):
                raise ValueError(
                    f"FastKAN grid_range ({lo}, {hi}) with num_grids={num_grids} "
                    f"cannot form strictly increasing centers in dtype {dtype}."
                )
        if per_input_grid:
            self.centers = mx.array(mx.broadcast_to(c1d[None, :], (in_features, num_grids)))
            self.inv_scale = mx.array(mx.broadcast_to(s1d[None, :], (in_features, num_grids)))
        else:
            self.centers = c1d
            self.inv_scale = s1d

        if not learn_grid:
            self.freeze(keys=["centers", "inv_scale"], recurse=False)

        self.norm = nn.LayerNorm(in_features) if use_layernorm else None
        if self.norm is not None:
            self.norm.set_dtype(dtype)
        self.w_rbf = _kaiming_init((in_features, num_grids, out_features), in_features * num_grids, 0.5, dtype)
        self.w_base = (
            _kaiming_init((in_features, out_features), in_features, 1.0, dtype)
            if base_activation not in (None, "none")
            else None
        )
        self.bias = mx.zeros((out_features,), dtype=dtype) if use_bias else None

    def __call__(self, x: mx.array | np.ndarray) -> mx.array:
        if self.backend == "amx":
            norm_w = getattr(self.norm, "weight", None) if self.norm is not None else None
            norm_b = getattr(self.norm, "bias", None) if self.norm is not None else None
            return self._amx_return(
                x, self.w_rbf, self.forward_amx(x),
                self.centers, self.inv_scale, self.w_base, self.bias, norm_w, norm_b,
            )
        x = _ensure_mx(x)
        if self.norm is not None:
            if not mx.issubdtype(x.dtype, mx.floating):
                x = x.astype(mx.float32)
            x = self.norm(x)
        return rbf_kan(
            x=x,
            centers=self.centers,
            inv_scale=self.inv_scale,
            w_rbf=self.w_rbf,
            w_base=self.w_base,
            bias=self.bias,
            mode=self._mode,
            base_act=self.base_activation,
            learn_grid=self.learn_grid,
            backend=self.backend,
        )

    def forward_amx(self, x: np.ndarray | mx.array) -> np.ndarray:
        """Run FastKAN / FasterKAN on Apple Silicon AMX + vForce."""
        if self.norm is not None:
            x_mx = _ensure_mx(x)
            if x_mx.dtype != mx.float32:
                x_mx = x_mx.astype(mx.float32, stream=mx.cpu)
            x = self.norm(x_mx)
            try:
                mx.eval(x)
            except Exception as exc:
                if native._is_transform_eval_error(exc):
                    raise RuntimeError(
                        "AMX / native C backend is inference-only and cannot be used inside "
                        "MLX autograd transformations (grad / value_and_grad). "
                        "Use backend='auto' or 'metal' for training."
                    ) from exc
                raise
        centers, inv_scale, w_rbf, w_base, bias = _opt_f32_nps(
            self.centers, self.inv_scale, self.w_rbf, self.w_base, self.bias
        )
        return native.amx_rbf_forward(
            x, centers, inv_scale, w_rbf, w_base, bias,
            mode=self._mode,
            base_act=self.base_activation,
        )

    def eval_edge_grid(self, t: mx.array | np.ndarray) -> mx.array:
        t = self._prepare_edge_grid_input(t)
        L = t.shape[0]
        if L == 0:
            out_dt = _promoted_dtype(t, self.centers, self.inv_scale, self.w_rbf, self.w_base)
            return mx.zeros((self.in_features, 0, self.out_features), dtype=out_dt)
        if self.per_input_grid:
            u = _rbf_scaled_diff_mlx(t[None, :, None], self.centers[:, None, :], self.inv_scale[:, None, :])  # [D_in, L, G]
        else:
            u = _rbf_scaled_diff_mlx(t[:, None], self.centers[None, :], self.inv_scale[None, :])  # [L, G]
            u = mx.broadcast_to(u[None, :, :], (self.in_features, L, self.num_grids))
        if self._mode == "gaussian":
            phi = mx.where(mx.isnan(u), u, mx.exp(-mx.minimum(u * u, 88.0)))
        else:
            uc = mx.where(mx.isnan(u), u, mx.clip(u, -20.0, 20.0))
            phi = 1.0 - mx.tanh(uc) ** 2
        out = mx.matmul(phi, self.w_rbf)  # [D_in, L, D_out]
        if self.w_base is not None and self.base_activation not in (None, "none"):
            act_t = _apply_base_act_mlx(t, ACT_MAP[self.base_activation])
            out = out + act_t[None, :, None] * self.w_base[:, None, :]
        return out

    def eval_edges_batch(self, x: mx.array) -> mx.array:
        x2, orig = self._prepare_edges_input(x)
        if x2.shape[0] == 0:
            norm_w = getattr(self.norm, "weight", None) if self.norm is not None else None
            norm_b = getattr(self.norm, "bias", None) if self.norm is not None else None
            out_dt = _promoted_dtype(x2, self.centers, self.inv_scale, self.w_rbf, self.w_base, norm_w, norm_b)
            return self._restore_edges_output(
                mx.zeros((0, self.out_features, self.in_features), dtype=out_dt), orig
            )
        x_in = self.norm(x2) if self.norm is not None else x2
        if self.per_input_grid:
            u = _rbf_scaled_diff_mlx(x_in[:, :, None], self.centers[None, :, :], self.inv_scale[None, :, :])
        else:
            u = _rbf_scaled_diff_mlx(x_in[:, :, None], self.centers[None, None, :], self.inv_scale[None, None, :])
        if self._mode == "gaussian":
            phi = mx.where(mx.isnan(u), u, mx.exp(-mx.minimum(u * u, 88.0)))
        else:
            uc = mx.where(mx.isnan(u), u, mx.clip(u, -20.0, 20.0))
            phi = 1.0 - mx.tanh(uc) ** 2
        out = mx.matmul(mx.transpose(phi, (1, 0, 2)), self.w_rbf)  # [D_in, B, D_out]
        if self.w_base is not None and self.base_activation not in (None, "none"):
            act_x = _apply_base_act_mlx(x_in, ACT_MAP[self.base_activation])
            out = out + act_x.T[:, :, None] * self.w_base[:, None, :]
        return self._restore_edges_output(mx.transpose(out, (1, 2, 0)), orig)


class FasterKANLayer(FastKANLayer):
    """FasterKAN (Delis, 2024): Reflectional Switch Activation Function sech^2((x-c)/h)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mode = "rswaf"


class ReLUKANLayer(KANLayerBase):
    """ReLU-KAN (Qiu et al., 2024): Sparse compact-support squared-ReLU basis."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        k: int = 3,
        grid_range: tuple[float, float] = (-1.0, 1.0),
        base_activation: str | None = "silu",
        use_bias: bool = True,
        backend: str = "auto",
        dtype: mx.Dtype = mx.float32,
    ):
        super().__init__(in_features, out_features)
        _validate_layer_args(base_activation, backend)
        grid_size = _require_int(grid_size, "grid_size")
        k = _require_int(k, "k")
        if grid_size < 1:
            raise ValueError(f"grid_size must be >= 1, got {grid_size}.")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}.")
        lo, hi = float(grid_range[0]), float(grid_range[1])
        _validate_f32_relu_range(lo, hi, grid_size, k)
        self.grid_size = grid_size
        self.k = k
        self.grid_range = grid_range
        self.base_activation = base_activation
        self.backend = backend
        K = self.grid_size + self.k
        self.w_relu = _kaiming_init((in_features, K, out_features), in_features * K, 0.5, dtype)
        self.w_base = (
            _kaiming_init((in_features, out_features), in_features, 1.0, dtype)
            if base_activation not in (None, "none")
            else None
        )
        self.bias = mx.zeros((out_features,), dtype=dtype) if use_bias else None

    def __call__(self, x: mx.array | np.ndarray) -> mx.array:
        if self.backend == "amx":
            return self._amx_return(x, self.w_relu, self.forward_amx(x), self.w_base, self.bias)
        return relu_kan(
            x=x,
            w_relu=self.w_relu,
            w_base=self.w_base,
            bias=self.bias,
            x_min=self.grid_range[0],
            x_max=self.grid_range[1],
            k=self.k,
            base_act=self.base_activation,
            backend=self.backend,
        )

    def forward_amx(self, x: np.ndarray | mx.array) -> np.ndarray:
        """Run ReLU-KAN on Apple Silicon AMX + ARM64 NEON."""
        w_relu, w_base, bias = _opt_f32_nps(self.w_relu, self.w_base, self.bias)
        return native.amx_relukan_forward(
            x, w_relu, w_base, bias,
            G=self.grid_size,
            k=self.k,
            x_min=self.grid_range[0],
            x_max=self.grid_range[1],
            base_act=self.base_activation,
        )

    def eval_edge_grid(self, t: mx.array | np.ndarray) -> mx.array:
        t = self._prepare_edge_grid_input(t)
        L = t.shape[0]
        out_dt = _promoted_dtype(t, self.w_relu, self.w_base)
        if L == 0:
            return mx.zeros((self.in_features, 0, self.out_features), dtype=out_dt)
        K = self.grid_size + self.k
        lo32 = float(np.float32(float(self.grid_range[0])))
        hi32 = float(np.float32(float(self.grid_range[1])))
        x_anchor, u_anchor = _relu_anchor_params(lo32, hi32, self.grid_size, self.k)
        inv_h = float(self.grid_size) / (hi32 - lo32)
        inv_kp1 = 1.0 / float(self.k + 1)
        idx = mx.arange(K, dtype=mx.float32)
        t32 = t.astype(mx.float32)
        if inv_h > 1e20 and abs(x_anchor) < 1e15:
            anchor_s = float(np.float32(x_anchor)) * _F32_FTZ_SCALE
            pos = (_scale_p64_mlx(t32) - anchor_s) * (inv_h * _F32_FTZ_INV_SCALE) + u_anchor
        else:
            pos = (t32 - x_anchor) * inv_h + u_anchor
        in_support = (pos > float(-(self.k + 1))) & (pos < float(K + 1))
        pos_safe = mx.where(in_support, pos, 0.0)
        t1 = nn.relu((idx[None, :] + 1.0) - pos_safe[:, None]) * inv_kp1
        t2 = nn.relu(pos_safe[:, None] - (idx[None, :] - self.k)) * inv_kp1
        q = 4.0 * t1 * t2
        R = mx.where(mx.isnan(pos[:, None]), pos[:, None], mx.where(in_support[:, None], q * q, 0.0)).astype(out_dt)  # [L, K]
        R_exp = mx.broadcast_to(R[None, :, :], (self.in_features, L, K))
        out = mx.matmul(R_exp, self.w_relu)
        if self.w_base is not None and self.base_activation not in (None, "none"):
            act_t = _apply_base_act_mlx(t, ACT_MAP[self.base_activation])
            out = out + act_t[None, :, None] * self.w_base[:, None, :]
        return out.astype(out_dt)

    def eval_edges_batch(self, x: mx.array) -> mx.array:
        x2, orig = self._prepare_edges_input(x)
        out_dt = _promoted_dtype(x2, self.w_relu, self.w_base)
        if x2.shape[0] == 0:
            return self._restore_edges_output(
                mx.zeros((0, self.out_features, self.in_features), dtype=out_dt), orig
            )
        K = self.grid_size + self.k
        lo32 = float(np.float32(float(self.grid_range[0])))
        hi32 = float(np.float32(float(self.grid_range[1])))
        x_anchor, u_anchor = _relu_anchor_params(lo32, hi32, self.grid_size, self.k)
        inv_h = float(self.grid_size) / (hi32 - lo32)
        inv_kp1 = 1.0 / float(self.k + 1)
        idx = mx.arange(K, dtype=mx.float32)
        x32 = x2.astype(mx.float32)
        if inv_h > 1e20 and abs(x_anchor) < 1e15:
            anchor_s = float(np.float32(x_anchor)) * _F32_FTZ_SCALE
            pos = (_scale_p64_mlx(x32) - anchor_s) * (inv_h * _F32_FTZ_INV_SCALE) + u_anchor
        else:
            pos = (x32 - x_anchor) * inv_h + u_anchor
        in_support = (pos > float(-(self.k + 1))) & (pos < float(K + 1))
        pos_safe = mx.where(in_support, pos, 0.0)
        t1 = nn.relu((idx[None, None, :] + 1.0) - pos_safe[:, :, None]) * inv_kp1
        t2 = nn.relu(pos_safe[:, :, None] - (idx[None, None, :] - self.k)) * inv_kp1
        q = 4.0 * t1 * t2
        R = mx.where(mx.isnan(pos[:, :, None]), pos[:, :, None], mx.where(in_support[:, :, None], q * q, 0.0)).astype(out_dt)  # [B, D_in, K]
        out = mx.matmul(mx.transpose(R, (1, 0, 2)), self.w_relu)  # [D_in, B, D_out]
        if self.w_base is not None and self.base_activation not in (None, "none"):
            act_x = _apply_base_act_mlx(x2, ACT_MAP[self.base_activation])
            out = out + act_x.T[:, :, None] * self.w_base[:, None, :]
        return self._restore_edges_output(mx.transpose(out.astype(out_dt), (1, 2, 0)), orig)


class _PolyKANBase(KANLayerBase):
    """Shared base for all orthogonal/classical polynomial KAN layers."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        degree: int = 5,
        poly_type: str = "cheby1",
        alpha: float = 0.0,
        beta: float = 0.0,
        normalize: bool = True,
        base_activation: str | None = None,
        use_bias: bool = True,
        backend: str = "auto",
        dtype: mx.Dtype = mx.float32,
    ):
        super().__init__(in_features, out_features)
        _validate_layer_args(base_activation, backend)
        degree = _require_int(degree, "degree")
        if degree < 1 or degree > 32:
            raise ValueError(f"degree must be in [1, 32], got {degree}.")
        if poly_type not in POLY_TYPE_MAP:
            raise ValueError(f"Unknown poly_type '{poly_type}'.")
        poly_id = POLY_TYPE_MAP[poly_type]
        eff_alpha = 0.0 if poly_type == "legendre" else float(alpha)
        eff_beta = 0.0 if poly_type == "legendre" else float(beta)
        _validate_f32_poly_params(poly_id, eff_alpha, eff_beta)
        self.degree = degree
        self.poly_type = poly_type
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.normalize = bool(normalize)
        self.base_activation = base_activation
        self.backend = backend

        K = self.degree + 1
        self.w_poly = _kaiming_init((in_features, K, out_features), in_features * K, 1.0, dtype)
        self.w_base = (
            _kaiming_init((in_features, out_features), in_features, 1.0, dtype)
            if base_activation not in (None, "none")
            else None
        )
        self.bias = mx.zeros((out_features,), dtype=dtype) if use_bias else None

    def __call__(self, x: mx.array | np.ndarray) -> mx.array:
        if self.backend == "amx":
            return self._amx_return(x, self.w_poly, self.forward_amx(x), self.w_base, self.bias)
        return poly_kan(
            x=x,
            w_poly=self.w_poly,
            w_base=self.w_base,
            bias=self.bias,
            poly_type=self.poly_type,
            alpha=self.alpha,
            beta=self.beta,
            normalize=self.normalize,
            base_act=self.base_activation,
            backend=self.backend,
        )

    def forward_amx(self, x: np.ndarray | mx.array) -> np.ndarray:
        """Run Polynomial KAN on Apple Silicon AMX + vForce."""
        w_poly, w_base, bias = _opt_f32_nps(self.w_poly, self.w_base, self.bias)
        return native.amx_poly_forward(
            x, w_poly, w_base, bias,
            poly_type=self.poly_type,
            alpha=self.alpha,
            beta=self.beta,
            normalize=self.normalize,
            base_act=self.base_activation,
        )

    def _eval_basis_cpu(self, x_in: mx.array) -> mx.array:
        """Pure-MLX polynomial basis evaluation for all 8 families (AMX/CPU fallback)."""
        x32 = x_in.astype(mx.float32)
        deg = self.degree
        poly_id = POLY_TYPE_MAP[self.poly_type]
        alpha = 0.0 if self.poly_type == "legendre" else float(self.alpha)
        beta = 0.0 if self.poly_type == "legendre" else float(self.beta)
        ones = mx.ones_like(x32)
        nan_mask = mx.isnan(x32)

        def _safe_tanh(v: mx.array) -> mx.array:
            vc = mx.where(nan_mask, v, mx.clip(v, -20.0, 20.0))
            return mx.tanh(vc)

        if poly_id in (0, 1):
            u = _safe_tanh(x32)
            two_u = 2.0 * u
            p0 = ones
            terms = [p0]
            if deg >= 1:
                p1 = two_u if poly_id == 1 else u
                terms.append(p1)
                for _ in range(2, deg + 1):
                    pn = two_u * p1 - p0
                    terms.append(pn)
                    p0, p1 = p1, pn
        elif poly_id == 2:
            u = _safe_tanh(x32)
            p0 = ones
            terms = [p0]
            if deg >= 1:
                da, db = float(alpha), float(beta)
                dab = da + db
                p1 = float(0.5 * (da - db)) + float(0.5 * (dab + 2.0)) * u
                terms.append(p1)
                for n in range(2, deg + 1):
                    fn = float(n)
                    s2 = 2.0 * fn + dab - 2.0
                    s1 = s2 + 1.0
                    s = s2 + 2.0
                    denom = 2.0 * fn * (fn + dab) * s2
                    a1 = (s1 * (da - db) * dab) / denom if (da != db) else 0.0
                    a2 = (s1 * s * s2) / denom
                    a3 = (2.0 * (fn + da - 1.0) * (fn + db - 1.0) * s) / denom
                    pn = (a2 * u + a1) * p1 - a3 * p0
                    terms.append(pn)
                    p0, p1 = p1, pn
        elif poly_id in (3, 4):
            mul_f = 2.0 if poly_id == 4 else 1.0
            p0 = ones
            terms = [p0]
            if deg >= 1:
                if self.normalize:
                    sq_m = math.sqrt(mul_f)
                    p1 = sq_m * x32
                    terms.append(p1)
                    for n in range(2, deg + 1):
                        fn = float(n)
                        c1 = math.sqrt(mul_f / fn)
                        c2 = math.sqrt((fn - 1.0) / fn)
                        pn = c1 * x32 * p1 - c2 * p0
                        terms.append(pn)
                        p0, p1 = p1, pn
                else:
                    p1 = (2.0 * x32) if poly_id == 4 else x32
                    terms.append(p1)
                    for n in range(2, deg + 1):
                        fn_1 = float(n - 1)
                        pn = (2.0 * x32 * p1 - 2.0 * fn_1 * p0) if poly_id == 4 else (x32 * p1 - fn_1 * p0)
                        terms.append(pn)
                        p0, p1 = p1, pn
        elif poly_id == 5:
            z_clip = mx.where(nan_mask, x32, mx.clip(x32, -40.0, 20.0))
            z = mx.where(x32 > 20.0, x32, mx.log(1.0 + mx.exp(z_clip)))
            damp = mx.where(z > 174.0, mx.zeros_like(z), mx.exp(-0.5 * mx.where(z > 174.0, mx.zeros_like(z), z))) if self.normalize else ones
            p0 = damp
            terms = [p0]
            if deg >= 1:
                p1 = (1.0 + alpha - z) * damp
                terms.append(p1)
                for n in range(2, deg + 1):
                    fn = float(n)
                    pn = ((2.0 * fn - 1.0 + alpha - z) * p1 - (fn - 1.0 + alpha) * p0) / fn
                    terms.append(pn)
                    p0, p1 = p1, pn
            if self.normalize:
                terms = [mx.where(z > 174.0, mx.zeros_like(t_), t_) for t_ in terms]
        elif poly_id == 7:
            u = _safe_tanh(x32)
            p0 = ones
            terms = [p0]
            if deg >= 1:
                two_lam = 2.0 * alpha
                p1 = two_lam * u
                terms.append(p1)
                for n in range(2, deg + 1):
                    fn = float(n)
                    c1 = (2.0 * (fn + alpha - 1.0)) / fn
                    c2 = (fn + two_lam - 2.0) / fn
                    pn = c1 * u * p1 - c2 * p0
                    terms.append(pn)
                    p0, p1 = p1, pn
        else:  # 6 = bernstein
            xc = mx.where(nan_mask, x32, mx.clip(x32, -40.0, 40.0))
            u = mx.sigmoid(xc)
            om = 1.0 - u
            terms = [ones]
            for _ in range(1, deg + 1):
                prev = terms
                nxt = [prev[0] * om]
                for i in range(1, len(prev)):
                    nxt.append(prev[i - 1] * u + prev[i] * om)
                nxt.append(prev[-1] * u)
                terms = nxt
        return mx.stack(terms, axis=-1).astype(x_in.dtype)

    def eval_edge_grid(self, t: mx.array | np.ndarray) -> mx.array:
        from .kernels._loader import choose_tg_2d, get_metal_kernel

        t = self._prepare_edge_grid_input(t)
        L = t.shape[0]
        K = self.degree + 1
        if L == 0:
            out_dt = _promoted_dtype(t, self.w_poly, self.w_base)
            return mx.zeros((self.in_features, 0, self.out_features), dtype=out_dt)
        if self.backend == "amx" or not mx.metal.is_available():
            basis = self._eval_basis_cpu(t)  # [L, K]
        else:
            poly_id = POLY_TYPE_MAP[self.poly_type]
            alpha = 0.0 if self.poly_type == "legendre" else self.alpha
            beta = 0.0 if self.poly_type == "legendre" else self.beta
            params = mx.array([alpha, beta, float(K)], dtype=mx.float32)
            kern = get_metal_kernel("polynomial.metal", "poly_basis_fwd", ("x", "params"), ("basis",))
            basis = kern(
                inputs=[t[:, None], params],
                template=[("T", t.dtype), ("POLY_TYPE", poly_id), ("NORMALIZE", int(self.normalize))],
                grid=(1, L, 1),
                threadgroup=choose_tg_2d(1, L),
                output_shapes=[(L, 1, K)],
                output_dtypes=[t.dtype],
            )[0][:, 0, :]  # [L, K]
        b_exp = mx.broadcast_to(basis[None, :, :], (self.in_features, L, K))
        out = mx.matmul(b_exp, self.w_poly)
        if self.w_base is not None and self.base_activation not in (None, "none"):
            act_t = _apply_base_act_mlx(t, ACT_MAP[self.base_activation])
            out = out + act_t[None, :, None] * self.w_base[:, None, :]
        return out

    def eval_edges_batch(self, x: mx.array) -> mx.array:
        from .kernels.functional import _cached_poly_params, _make_poly_basis_op

        x2, orig = self._prepare_edges_input(x)
        B = x2.shape[0]
        if B == 0:
            out_dt = _promoted_dtype(x2, self.w_poly, self.w_base)
            return self._restore_edges_output(mx.zeros((0, self.out_features, self.in_features), dtype=out_dt), orig)
        if self.backend == "amx" or not mx.metal.is_available():
            basis = self._eval_basis_cpu(x2)  # [B, D_in, K]
        else:
            K = self.degree + 1
            poly_id = POLY_TYPE_MAP[self.poly_type]
            alpha = 0.0 if self.poly_type == "legendre" else self.alpha
            beta = 0.0 if self.poly_type == "legendre" else self.beta
            params = _cached_poly_params(alpha, beta, K)
            basis = _make_poly_basis_op(poly_id, int(self.normalize), K)(x2, params)  # [B, D_in, K]
        out = mx.matmul(mx.transpose(basis, (1, 0, 2)), self.w_poly)  # [D_in, B, D_out]
        if self.w_base is not None and self.base_activation not in (None, "none"):
            act_x = _apply_base_act_mlx(x2, ACT_MAP[self.base_activation])
            out = out + act_x.T[:, :, None] * self.w_base[:, None, :]
        return self._restore_edges_output(mx.transpose(out, (1, 2, 0)), orig)


class ChebyKANLayer(_PolyKANBase):
    """Chebyshev Polynomial KAN (Sidharth, 2024), 1st kind T_n or 2nd kind U_n."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        degree: int = 5,
        kind: int = 1,
        base_activation: str | None = None,
        use_bias: bool = True,
        backend: str = "auto",
        dtype: mx.Dtype = mx.float32,
    ):
        kind = _require_int(kind, "kind")
        if kind not in (1, 2):
            raise ValueError(f"ChebyKANLayer kind must be 1 or 2, got {kind}.")
        poly_type = "cheby1" if kind == 1 else "cheby2"
        super().__init__(
            in_features, out_features, degree=degree, poly_type=poly_type,
            base_activation=base_activation, use_bias=use_bias, backend=backend, dtype=dtype,
        )


class JacobiKANLayer(_PolyKANBase):
    """Jacobi Polynomial KAN P_n^(alpha, beta)(tanh(x)) (Aghaei, 2024)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        degree: int = 5,
        alpha: float = 1.0,
        beta: float = 1.0,
        base_activation: str | None = None,
        use_bias: bool = True,
        backend: str = "auto",
        dtype: mx.Dtype = mx.float32,
    ):
        super().__init__(
            in_features, out_features, degree=degree, poly_type="jacobi",
            alpha=alpha, beta=beta, base_activation=base_activation,
            use_bias=use_bias, backend=backend, dtype=dtype,
        )


class LegendreKANLayer(_PolyKANBase):
    """Legendre Polynomial KAN P_n(tanh(x)) (special case Jacobi alpha=beta=0)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        degree: int = 5,
        base_activation: str | None = None,
        use_bias: bool = True,
        backend: str = "auto",
        dtype: mx.Dtype = mx.float32,
    ):
        super().__init__(
            in_features, out_features, degree=degree, poly_type="legendre",
            alpha=0.0, beta=0.0, base_activation=base_activation,
            use_bias=use_bias, backend=backend, dtype=dtype,
        )


class GegenbauerKANLayer(_PolyKANBase):
    """Gegenbauer (Ultraspherical) Polynomial KAN C_n^(lambda)(tanh(x)).

    Requires float32 ``lam > -0.5`` and ``lam != 0.0`` (for the limiting case
    ``lambda -> 0``, use :class:`ChebyKANLayer`).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        degree: int = 5,
        lam: float = 1.0,
        base_activation: str | None = None,
        use_bias: bool = True,
        backend: str = "auto",
        dtype: mx.Dtype = mx.float32,
    ):
        self.lam = float(lam)
        super().__init__(
            in_features, out_features, degree=degree, poly_type="gegenbauer",
            alpha=self.lam, beta=0.0, base_activation=base_activation,
            use_bias=use_bias, backend=backend, dtype=dtype,
        )


class HermiteKANLayer(_PolyKANBase):
    """Hermite Polynomial KAN (Probabilists' He_n or Physicists' H_n, orthonormalized)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        degree: int = 5,
        physicists: bool = False,
        normalize: bool = True,
        base_activation: str | None = None,
        use_bias: bool = True,
        backend: str = "auto",
        dtype: mx.Dtype = mx.float32,
    ):
        poly_type = "hermite_phys" if physicists else "hermite_prob"
        super().__init__(
            in_features, out_features, degree=degree, poly_type=poly_type,
            normalize=normalize, base_activation=base_activation,
            use_bias=use_bias, backend=backend, dtype=dtype,
        )


class LaguerreKANLayer(_PolyKANBase):
    """Generalized Laguerre Polynomial KAN L_n^(alpha)(softplus(x)) with optional e^(-z/2) damping."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        degree: int = 5,
        alpha: float = 0.0,
        damped: bool = True,
        base_activation: str | None = None,
        use_bias: bool = True,
        backend: str = "auto",
        dtype: mx.Dtype = mx.float32,
    ):
        super().__init__(
            in_features, out_features, degree=degree, poly_type="laguerre",
            alpha=alpha, normalize=damped, base_activation=base_activation,
            use_bias=use_bias, backend=backend, dtype=dtype,
        )


class BernsteinKANLayer(_PolyKANBase):
    """Bernstein / Bezier Polynomial KAN B_{i,deg}(sigmoid(x)) (convex partition of unity)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        degree: int = 5,
        base_activation: str | None = None,
        use_bias: bool = True,
        backend: str = "auto",
        dtype: mx.Dtype = mx.float32,
    ):
        super().__init__(
            in_features, out_features, degree=degree, poly_type="bernstein",
            base_activation=base_activation, use_bias=use_bias, backend=backend, dtype=dtype,
        )


class FourierKANLayer(KANLayerBase):
    """FourierKAN (Xu et al., 2024): Periodic harmonic basis via Metal sincos recurrence."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        base_activation: str | None = None,
        use_bias: bool = True,
        smooth_initialization: bool = True,
        backend: str = "auto",
        dtype: mx.Dtype = mx.float32,
    ):
        super().__init__(in_features, out_features)
        _validate_layer_args(base_activation, backend)
        grid_size = _require_int(grid_size, "grid_size")
        if grid_size < 1:
            raise ValueError(f"grid_size must be >= 1, got {grid_size}.")
        self.grid_size = grid_size
        self.base_activation = base_activation
        self.backend = backend

        twoG = 2 * self.grid_size
        w = mx.random.normal((in_features, twoG, out_features))
        if smooth_initialization:
            # Decay higher harmonics by 1 / k^2 for smooth initial functions
            freqs = mx.arange(1, self.grid_size + 1, dtype=mx.float32)
            decay = 1.0 / (freqs * freqs)
            decay_both = mx.concatenate([decay, decay], axis=0)[None, :, None]
            scale = 1.0 / math.sqrt(max(1, in_features * self.grid_size))
            w = w * decay_both * scale
        else:
            w = w / math.sqrt(max(1, in_features * twoG))
        self.w_fourier = w.astype(dtype)

        self.w_base = (
            _kaiming_init((in_features, out_features), in_features, 1.0, dtype)
            if base_activation not in (None, "none")
            else None
        )
        self.bias = mx.zeros((out_features,), dtype=dtype) if use_bias else None

    def __call__(self, x: mx.array | np.ndarray) -> mx.array:
        if self.backend == "amx":
            return self._amx_return(x, self.w_fourier, self.forward_amx(x), self.w_base, self.bias)
        return fourier_kan(
            x=x,
            w_fourier=self.w_fourier,
            w_base=self.w_base,
            bias=self.bias,
            base_act=self.base_activation,
            backend=self.backend,
        )

    def forward_amx(self, x: np.ndarray | mx.array) -> np.ndarray:
        """Run FourierKAN on Apple Silicon AMX."""
        w_fourier, w_base, bias = _opt_f32_nps(self.w_fourier, self.w_base, self.bias)
        return native.amx_fourier_forward(
            x, w_fourier, w_base, bias,
            base_act=self.base_activation,
        )

    def _eval_fourier_basis(self, x_in: mx.array) -> mx.array:
        """Compute [cos(x)..cos(G*x), sin(x)..sin(G*x)] via recurrence matching Metal/AMX."""
        x32 = x_in.astype(mx.float32)
        c1 = mx.cos(x32)
        s1 = mx.sin(x32)
        cos_terms = [c1]
        sin_terms = [s1]
        cn, sn = c1, s1
        for _ in range(1, self.grid_size):
            cn_next = cn * c1 - sn * s1
            sn_next = sn * c1 + cn * s1
            cn, sn = cn_next, sn_next
            cos_terms.append(cn)
            sin_terms.append(sn)
        return mx.stack(cos_terms + sin_terms, axis=-1).astype(x_in.dtype)

    def eval_edge_grid(self, t: mx.array | np.ndarray) -> mx.array:
        t = self._prepare_edge_grid_input(t)
        L = t.shape[0]
        if L == 0:
            out_dt = _promoted_dtype(t, self.w_fourier, self.w_base)
            return mx.zeros((self.in_features, 0, self.out_features), dtype=out_dt)
        basis = self._eval_fourier_basis(t)  # [L, 2G]
        b_exp = mx.broadcast_to(basis[None, :, :], (self.in_features, L, 2 * self.grid_size))
        out = mx.matmul(b_exp, self.w_fourier)
        if self.w_base is not None and self.base_activation not in (None, "none"):
            act_t = _apply_base_act_mlx(t, ACT_MAP[self.base_activation])
            out = out + act_t[None, :, None] * self.w_base[:, None, :]
        return out

    def eval_edges_batch(self, x: mx.array) -> mx.array:
        x2, orig = self._prepare_edges_input(x)
        basis = self._eval_fourier_basis(x2)  # [B, D_in, 2G]
        out = mx.matmul(mx.transpose(basis, (1, 0, 2)), self.w_fourier)  # [D_in, B, D_out]
        if self.w_base is not None and self.base_activation not in (None, "none"):
            act_x = _apply_base_act_mlx(x2, ACT_MAP[self.base_activation])
            out = out + act_x.T[:, :, None] * self.w_base[:, None, :]
        return self._restore_edges_output(mx.transpose(out, (1, 2, 0)), orig)


class WavKANLayer(KANLayerBase):
    """Wavelet KAN (Bozorgasl & Chen, 2024) with Mexican Hat, Morlet, DoG, or Shannon wavelets.

    Learns per-edge translation (mu), scale (scale), and amplitude (w_wav) without
    ever materializing the O(B * D_in * D_out) 3D tensor.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        wavelet: str = "mexican_hat",
        base_activation: str | None = "silu",
        use_bias: bool = True,
        backend: str = "auto",
        dtype: mx.Dtype = mx.float32,
    ):
        super().__init__(in_features, out_features)
        _validate_layer_args(base_activation, backend)
        if wavelet not in native.WAVELET_NAME_TO_ID:
            raise ValueError(f"Unknown wavelet '{wavelet}'. Available: {sorted(native.WAVELET_NAME_TO_ID)}")
        self.wavelet = wavelet
        self.base_activation = base_activation
        self.backend = backend
        self.w_wav = _kaiming_init((in_features, out_features), in_features, 1.0, dtype)
        self.mu = mx.zeros((in_features, out_features), dtype=dtype)
        self.scale = mx.ones((in_features, out_features), dtype=dtype)
        self.w_base = (
            _kaiming_init((in_features, out_features), in_features, 1.0, dtype)
            if base_activation not in (None, "none")
            else None
        )
        self.bias = mx.zeros((out_features,), dtype=dtype) if use_bias else None

    def __call__(self, x: mx.array | np.ndarray) -> mx.array:
        if self.backend == "amx":
            return self._amx_return(
                x, self.w_wav, self.forward_amx(x), self.mu, self.scale, self.w_base, self.bias
            )
        return wav_kan(
            x=x,
            w_wav=self.w_wav,
            mu=self.mu,
            scale=self.scale,
            w_base=self.w_base,
            bias=self.bias,
            wavelet=self.wavelet,
            base_act=self.base_activation,
        )

    def forward_amx(self, x: np.ndarray | mx.array) -> np.ndarray:
        """Run Wavelet KAN forward on CPU (with AMX for base branch)."""
        w_wav, mu, scale, w_base, bias = _opt_f32_nps(self.w_wav, self.mu, self.scale, self.w_base, self.bias)
        return native.amx_wav_forward(
            x, w_wav, mu, scale, w_base, bias,
            wavelet=self.wavelet,
            base_act=self.base_activation,
        )

    def eval_edge_grid(self, t: mx.array | np.ndarray) -> mx.array:
        t = self._prepare_edge_grid_input(t)
        if t.shape[0] == 0:
            out_dt = _promoted_dtype(t, self.w_wav, self.mu, self.scale, self.w_base)
            return mx.zeros((self.in_features, 0, self.out_features), dtype=out_dt)
        # t: [L] -> [D_in, L, D_out]
        s32 = self.scale.astype(mx.float32)
        s_safe = mx.where(mx.isnan(s32), s32, mx.where(mx.abs(s32) > 1e-5, s32, mx.where(s32 >= 0, 1e-5, -1e-5)))
        z = (t.astype(mx.float32)[None, :, None] - self.mu.astype(mx.float32)[:, None, :]) / s_safe[:, None, :]
        z_clamped = mx.clip(z, -13.5, 13.5)
        small = mx.abs(z) <= 13.5
        if self.wavelet in ("mexican_hat", "ricker"):
            psi = mx.where(mx.isnan(z), z, mx.where(small, (1.0 - z_clamped * z_clamped) * mx.exp(-0.5 * z_clamped * z_clamped), 0.0))
        elif self.wavelet == "morlet":
            psi = mx.where(mx.isnan(z), z, mx.where(small, mx.cos(5.0 * z_clamped) * mx.exp(-0.5 * z_clamped * z_clamped), 0.0))
        elif self.wavelet == "dog":
            psi = mx.where(mx.isnan(z), z, mx.where(small, -z_clamped * mx.exp(-0.5 * z_clamped * z_clamped), 0.0))
        else:
            u = 2.0 * math.pi * z
            u_safe = mx.where(mx.isinf(u) | (mx.abs(u) < 1e-3), 1.0, u)
            psi = mx.where(mx.isinf(u), 0.0, mx.where(mx.abs(u) < 1e-3, 1.0 - (u * u) / 6.0, mx.sin(u_safe) / u_safe))
        out = self.w_wav.astype(mx.float32)[:, None, :] * psi
        if self.w_base is not None and self.base_activation not in (None, "none"):
            act_t = _apply_base_act_mlx(t.astype(mx.float32), ACT_MAP[self.base_activation])
            out = out + act_t[None, :, None] * self.w_base.astype(mx.float32)[:, None, :]
        return out.astype(_promoted_dtype(t, self.w_wav, self.mu, self.scale, self.w_base))

    def eval_edges_batch(self, x: mx.array) -> mx.array:
        x2, orig = self._prepare_edges_input(x)
        s32 = self.scale.astype(mx.float32)
        s_safe = mx.where(mx.isnan(s32), s32, mx.where(mx.abs(s32) > 1e-5, s32, mx.where(s32 >= 0, 1e-5, -1e-5)))
        z = (x2.astype(mx.float32)[:, :, None] - self.mu.astype(mx.float32)[None, :, :]) / s_safe[None, :, :]  # [B, D_in, D_out]
        z_clamped = mx.clip(z, -13.5, 13.5)
        small = mx.abs(z) <= 13.5
        if self.wavelet in ("mexican_hat", "ricker"):
            psi = mx.where(mx.isnan(z), z, mx.where(small, (1.0 - z_clamped * z_clamped) * mx.exp(-0.5 * z_clamped * z_clamped), 0.0))
        elif self.wavelet == "morlet":
            psi = mx.where(mx.isnan(z), z, mx.where(small, mx.cos(5.0 * z_clamped) * mx.exp(-0.5 * z_clamped * z_clamped), 0.0))
        elif self.wavelet == "dog":
            psi = mx.where(mx.isnan(z), z, mx.where(small, -z_clamped * mx.exp(-0.5 * z_clamped * z_clamped), 0.0))
        else:
            u = 2.0 * math.pi * z
            u_safe = mx.where(mx.isinf(u) | (mx.abs(u) < 1e-3), 1.0, u)
            psi = mx.where(mx.isinf(u), 0.0, mx.where(mx.abs(u) < 1e-3, 1.0 - (u * u) / 6.0, mx.sin(u_safe) / u_safe))
        out = self.w_wav.astype(mx.float32)[None, :, :] * psi  # [B, D_in, D_out]
        if self.w_base is not None and self.base_activation not in (None, "none"):
            act_x = _apply_base_act_mlx(x2.astype(mx.float32), ACT_MAP[self.base_activation])
            out = out + act_x[:, :, None] * self.w_base.astype(mx.float32)[None, :, :]
        out = out.astype(_promoted_dtype(x2, self.w_wav, self.mu, self.scale, self.w_base))
        return self._restore_edges_output(mx.transpose(out, (0, 2, 1)), orig)


_RATIONAL_INITS = {
    "identity": (
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ),
    "gelu": (
        [-0.002635, 0.500000, 0.415093, 0.117491, 0.012376, 0.000287],
        [0.000000, 0.234983, 0.000000, 0.000574],
    ),
    "silu": (
        [0.000019, 0.500000, 0.249924, 0.052652, 0.005539, 0.000243],
        [0.000000, 0.105305, 0.000000, 0.000487],
    ),
    "swish": (
        [0.000019, 0.500000, 0.249924, 0.052652, 0.005539, 0.000243],
        [0.000000, 0.105305, 0.000000, 0.000487],
    ),
    "relu": (
        [0.056508, 0.500000, 1.001854, 0.716106, 0.203181, 0.019540],
        [0.000000, 1.432212, 0.000000, 0.039080],
    ),
}


class RationalActivation(nn.Module):
    """Group-wise Safe Pade Rational activation R_g(x) = P_g(x) / (1 + |S_g(x)|)."""

    def __init__(
        self,
        num_groups: int = 8,
        m_degree: int = 5,
        n_degree: int = 4,
        init: str = "gelu",
        dtype: mx.Dtype = mx.float32,
    ):
        super().__init__()
        num_groups = _require_int(num_groups, "num_groups")
        m_degree = _require_int(m_degree, "m_degree")
        n_degree = _require_int(n_degree, "n_degree")
        if num_groups < 1 or m_degree < 1 or n_degree < 1 or m_degree > 64 or n_degree > 64:
            raise ValueError(
                f"num_groups must be >= 1 and m_degree/n_degree must be in [1, 64], got ({num_groups}, {m_degree}, {n_degree})."
            )
        if init not in _RATIONAL_INITS:
            raise ValueError(f"Unknown rational init '{init}'. Available: {sorted(_RATIONAL_INITS)}")
        self.num_groups = num_groups
        self.m_degree = m_degree
        self.n_degree = n_degree

        if m_degree == 5 and n_degree == 4:
            a0, b0 = _RATIONAL_INITS[init]
            a_arr = mx.array(a0, dtype=dtype)
            b_arr = mx.array(b0, dtype=dtype)
        elif init == "identity":
            a_arr = mx.array([0.0, 1.0] + [0.0] * (m_degree - 1), dtype=dtype)
            b_arr = mx.zeros((n_degree,), dtype=dtype)
        else:
            raise ValueError(
                f"Rational init '{init}' requires (m_degree, n_degree) == (5, 4), "
                f"got ({m_degree}, {n_degree}). Use init='identity' for custom degrees."
            )

        self.a = mx.array(mx.broadcast_to(a_arr[None, :], (num_groups, m_degree + 1)))
        self.b = mx.array(mx.broadcast_to(b_arr[None, :], (num_groups, n_degree)))

    def __call__(self, x: mx.array | np.ndarray) -> mx.array:
        return rational_activation(x, self.a, self.b)


class GRKANLayer(KANLayerBase):
    """Group-Rational KAN Layer (Kolmogorov-Arnold Transformer, Yang & Wang ICLR 2025).

    Applies Group-wise Safe Pade Rational activation in a fused Horner Metal kernel
    followed by a variance-preserving linear projection. Scales cleanly to Transformers!
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_groups: int = 8,
        m_degree: int = 5,
        n_degree: int = 4,
        init: str = "gelu",
        use_bias: bool = True,
        backend: str = "auto",
        dtype: mx.Dtype = mx.float32,
    ):
        super().__init__(in_features, out_features)
        if backend not in _VALID_LAYER_BACKENDS:
            raise ValueError(f"Unknown backend '{backend}'. Valid: {_VALID_LAYER_BACKENDS}.")
        num_groups = _require_int(num_groups, "num_groups")
        if num_groups < 1:
            raise ValueError(f"num_groups must be >= 1, got {num_groups}.")
        eff_groups = min(num_groups, self.in_features)
        while eff_groups > 1 and (self.in_features % eff_groups) != 0:
            eff_groups -= 1
        self.num_groups = eff_groups
        self.backend = backend
        self.rational = RationalActivation(eff_groups, m_degree, n_degree, init=init, dtype=dtype)
        self.weight = _kaiming_init((in_features, out_features), in_features, 1.0, dtype)
        self.bias = mx.zeros((out_features,), dtype=dtype) if use_bias else None

    def __call__(self, x: mx.array | np.ndarray) -> mx.array:
        if self.backend == "amx":
            return self._amx_return(
                x, self.weight, self.forward_amx(x), self.rational.a, self.rational.b, self.bias
            )
        x_arr = _ensure_mx(x)
        if x_arr.ndim < 1 or x_arr.shape[-1] != self.in_features:
            raise ValueError(
                f"GRKANLayer expects input with last dim {self.in_features}, got shape {x_arr.shape}."
            )
        h = self.rational(x_arr)
        if h.size == 0:
            out_dt = _promoted_dtype(h, self.weight, self.bias)
            return mx.zeros((*h.shape[:-1], self.out_features), dtype=out_dt)
        if self.bias is not None:
            return mx.addmm(self.bias, h, self.weight)
        return mx.matmul(h, self.weight)

    def forward_amx(self, x: np.ndarray | mx.array) -> np.ndarray:
        """Run GRKAN / KAT layer on Apple Silicon AMX."""
        a, b, weight, bias = _opt_f32_nps(self.rational.a, self.rational.b, self.weight, self.bias)
        return native.amx_rational_forward(x, a, b, weight, bias)

    def _eval_rational(self, x2: mx.array) -> mx.array:
        """Pure-MLX Group Rational evaluation matching Metal/AMX group indexing."""
        if self.backend != "amx" and mx.metal.is_available():
            return self.rational(x2)
        D = x2.shape[-1]
        G = self.rational.a.shape[0]
        if G < 1 or G > D:
            raise ValueError(f"num_groups ({G}) must satisfy 1 <= num_groups <= input dim ({D}).")
        group_size = max(1, D // G)
        g_idx = mx.array([min(d // group_size, G - 1) for d in range(D)], dtype=mx.int32)
        a_d = self.rational.a[g_idx].astype(mx.float32)  # [D, M+1]
        b_d = self.rational.b[g_idx].astype(mx.float32)  # [D, N]
        xv = x2.astype(mx.float32)
        M = a_d.shape[1] - 1
        N = b_d.shape[1]
        P = mx.broadcast_to(a_d[:, M][None, :], xv.shape)
        for i in range(M - 1, -1, -1):
            P = P * xv + a_d[:, i][None, :]
        S = mx.broadcast_to(b_d[:, N - 1][None, :], xv.shape)
        for j in range(N - 2, -1, -1):
            S = S * xv + b_d[:, j][None, :]
        S = S * xv
        out_dt = _promoted_dtype(x2, self.rational.a, self.rational.b)
        return (P / (1.0 + mx.abs(S))).astype(out_dt)

    def eval_edge_grid(self, t: mx.array | np.ndarray) -> mx.array:
        t = self._prepare_edge_grid_input(t)
        L = t.shape[0]
        if L == 0:
            out_dt = _promoted_dtype(t, self.rational.a, self.rational.b, self.weight)
            return mx.zeros((self.in_features, 0, self.out_features), dtype=out_dt)
        x_in = mx.broadcast_to(t[:, None], (L, self.in_features))
        h = self._eval_rational(x_in)
        return h.T[:, :, None] * self.weight[:, None, :]

    def eval_edges_batch(self, x: mx.array) -> mx.array:
        x2, orig = self._prepare_edges_input(x)
        h = self._eval_rational(x2)  # [B, D_in]
        return self._restore_edges_output(h[:, None, :] * self.weight.T[None, :, :], orig)


RationalKANLayer = GRKANLayer


class MultKANLayer(KANLayerBase):
    """KAN 2.0 Multiplication-augmented KAN layer (Liu et al., 2024).

    Produces `n_add` standard additive KAN outputs and `n_mult` multiplicative
    outputs, where each multiplicative output multiplies `mult_arity` sub-nodes:
        y_mult_j = prod_{r=1..arity} subnode_{j, r}(x)
    Total output dimension = n_add + n_mult.
    """

    def __init__(
        self,
        in_features: int,
        n_add: int,
        n_mult: int,
        mult_arity: int = 2,
        variant: str = "bspline",
        **kan_kwargs,
    ):
        n_add = _require_int(n_add, "n_add")
        n_mult = _require_int(n_mult, "n_mult")
        mult_arity = _require_int(mult_arity, "mult_arity")
        if n_add < 0 or n_mult < 0 or (n_add + n_mult) < 1:
            raise ValueError(f"n_add ({n_add}) and n_mult ({n_mult}) must be >= 0 with n_add + n_mult >= 1.")
        if mult_arity < 2 and n_mult > 0:
            raise ValueError(f"mult_arity must be >= 2 when n_mult > 0, got {mult_arity}.")
        super().__init__(in_features, n_add + n_mult)
        self.n_add = n_add
        self.n_mult = n_mult
        self.mult_arity = mult_arity
        internal_out = self.n_add + self.n_mult * self.mult_arity
        self.inner = KANLinear(in_features, internal_out, variant=variant, **kan_kwargs)

    def __call__(self, x: mx.array | np.ndarray) -> mx.array | np.ndarray:
        h = self.inner(x)
        if self.n_mult == 0:
            return h
        if isinstance(h, np.ndarray):
            parts_np: list[np.ndarray] = []
            if self.n_add > 0:
                parts_np.append(h[..., : self.n_add])
            m_part_np = h[..., self.n_add :].reshape(*h.shape[:-1], self.n_mult, self.mult_arity)
            parts_np.append(np.prod(m_part_np, axis=-1))
            return np.concatenate(parts_np, axis=-1) if len(parts_np) > 1 else parts_np[0]
        parts_mx: list[mx.array] = []
        if self.n_add > 0:
            parts_mx.append(h[..., : self.n_add])
        m_part = h[..., self.n_add :].reshape(*h.shape[:-1], self.n_mult, self.mult_arity)
        m_prod = mx.prod(m_part, axis=-1)
        parts_mx.append(m_prod)
        return mx.concatenate(parts_mx, axis=-1) if len(parts_mx) > 1 else parts_mx[0]

    def forward_amx(self, x: np.ndarray | mx.array) -> np.ndarray:
        """Run MultKAN layer on CPU/AMX."""
        h = self.inner.forward_amx(x)
        if self.n_mult == 0:
            return h
        parts = []
        if self.n_add > 0:
            parts.append(h[..., : self.n_add])
        m_part = h[..., self.n_add :].reshape(*h.shape[:-1], self.n_mult, self.mult_arity)
        parts.append(np.prod(m_part, axis=-1))
        return np.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]

    def eval_edge_grid(self, t: mx.array | np.ndarray) -> mx.array:
        raise NotImplementedError(
            "MultKANLayer contains multiplicative interactions and cannot be decomposed into additive 1D edges."
        )

    def eval_edges_batch(self, x: mx.array) -> mx.array:
        raise NotImplementedError(
            "MultKANLayer contains multiplicative interactions and cannot be decomposed into additive 1D edges."
        )

    def bake_lut(self, *args, **kwargs) -> BakedLUTKANLayer:
        raise NotImplementedError(
            "MultKANLayer contains multiplicative interactions and cannot be baked into an additive 1D LUT."
        )


class BakedLUTKANLayer(nn.Module):
    """Universal compiled inference layer for ANY trained KAN.

    Evaluates every edge phi_{d, o}(x_d) in O(1) via coalesced Metal GPU lookup
    (backend='metal'/'auto') or ARM64 NEON 4-wide lookup (backend='amx').
    """

    def __init__(
        self,
        lut: mx.array,
        bias: mx.array | None = None,
        x_min: float = -3.0,
        x_max: float = 3.0,
        interp: str = "linear",
        backend: str = "metal",
        norm: nn.Module | None = None,
    ):
        super().__init__()
        lut = _ensure_mx(lut)
        if not mx.issubdtype(lut.dtype, mx.floating):
            lut = lut.astype(mx.float32)
        if bias is not None:
            bias = _ensure_mx(bias)
            if not mx.issubdtype(bias.dtype, mx.floating):
                bias = bias.astype(mx.float32)
        if lut.ndim != 3 or lut.shape[0] < 1 or lut.shape[1] < 2 or lut.shape[2] < 1:
            raise ValueError(f"lut must have shape [D_in>=1, L>=2, D_out>=1], got {lut.shape}.")
        _validate_f32_lut_range(x_min, x_max, int(lut.shape[1]))
        if interp not in ("linear", "cubic"):
            raise ValueError(f"Unknown interp '{interp}'. Use 'linear' or 'cubic'.")
        if backend not in ("metal", "auto", "amx"):
            raise ValueError(f"Unknown backend '{backend}'. Use 'metal', 'auto', or 'amx'.")
        if bias is not None and bias.shape != (lut.shape[2],):
            raise ValueError(f"bias shape {bias.shape} expected ({lut.shape[2]},).")
        self.in_features = int(lut.shape[0])
        self.lut_size = int(lut.shape[1])
        self.out_features = int(lut.shape[2])
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.interp = interp
        self.backend = backend
        self.lut = lut
        self.bias = bias
        self.norm = norm
        self.freeze(recurse=True)

    def unfreeze(
        self,
        keys: str | list[str] | None = None,
        strict: bool = False,
        recurse: bool = True,
    ) -> nn.Module:
        """Keep BakedLUTKANLayer frozen (compiled inference-only lookup tables)."""
        self.freeze(recurse=True)
        return self

    def forward_amx(self, x: np.ndarray | mx.array) -> np.ndarray:
        """Run Baked-LUT inference via ARM64 NEON 4-wide lookup."""
        if self.norm is not None:
            x_mx = _ensure_mx(x)
            if x_mx.dtype != mx.float32:
                x_mx = x_mx.astype(mx.float32, stream=mx.cpu)
            x = self.norm(x_mx)
            try:
                mx.eval(x)
            except Exception as exc:
                if native._is_transform_eval_error(exc):
                    raise RuntimeError(
                        "AMX / native C backend is inference-only and cannot be used inside "
                        "MLX autograd transformations (grad / value_and_grad). "
                        "Use backend='auto' or 'metal' for training."
                    ) from exc
                raise
        lut, bias = _opt_f32_nps(self.lut, self.bias)
        return native.amx_lut_forward(
            x, lut, bias,
            x_min=self.x_min,
            x_max=self.x_max,
            interp=self.interp,
        )

    def __call__(self, x: mx.array | np.ndarray) -> mx.array | np.ndarray:
        if self.backend == "amx":
            norm_w = getattr(self.norm, "weight", None) if self.norm is not None else None
            norm_b = getattr(self.norm, "bias", None) if self.norm is not None else None
            return _amx_return_with_barrier(x, self.lut, self.forward_amx(x), self.bias, norm_w, norm_b)
        if self.norm is not None:
            x = _ensure_mx(x)
            if not mx.issubdtype(x.dtype, mx.floating):
                x = x.astype(mx.float32)
            x = self.norm(x)
        return baked_lut_kan(
            x=x,
            lut=self.lut,
            bias=self.bias,
            x_min=self.x_min,
            x_max=self.x_max,
            interp=self.interp,
        )


def _make_cheby1(in_f: int, out_f: int, **kw: Any) -> ChebyKANLayer:
    if "kind" in kw:
        kind = kw.pop("kind")
        if isinstance(kind, bool) or kind != 1:
            raise ValueError(f"variant='cheby1' requires kind=1, got kind={kind!r}.")
    return ChebyKANLayer(in_f, out_f, kind=1, **kw)


def _make_cheby2(in_f: int, out_f: int, **kw: Any) -> ChebyKANLayer:
    if "kind" in kw:
        kind = kw.pop("kind")
        if isinstance(kind, bool) or kind != 2:
            raise ValueError(f"variant='cheby2' requires kind=2, got kind={kind!r}.")
    return ChebyKANLayer(in_f, out_f, kind=2, **kw)


def _make_hermite_prob(in_f: int, out_f: int, **kw: Any) -> HermiteKANLayer:
    if "physicists" in kw:
        physicists = kw.pop("physicists")
        if physicists is not False:
            raise ValueError(
                f"variant='hermite_prob' requires physicists=False, got physicists={physicists!r}."
            )
    return HermiteKANLayer(in_f, out_f, physicists=False, **kw)


def _make_hermite_phys(in_f: int, out_f: int, **kw: Any) -> HermiteKANLayer:
    if "physicists" in kw:
        physicists = kw.pop("physicists")
        if physicists is not True:
            raise ValueError(f"variant='hermite_phys' requires physicists=True, got physicists={physicists!r}.")
    return HermiteKANLayer(in_f, out_f, physicists=True, **kw)


KAN_VARIANTS: dict[str, Callable[..., KANLayerBase]] = {
    "bspline": BSplineKANLayer,
    "spline": BSplineKANLayer,
    "fast": FastKANLayer,
    "rbf": FastKANLayer,
    "faster": FasterKANLayer,
    "rswaf": FasterKANLayer,
    "relu": ReLUKANLayer,
    "relukan": ReLUKANLayer,
    "cheby": ChebyKANLayer,
    "cheby1": _make_cheby1,
    "chebyshev": ChebyKANLayer,
    "cheby2": _make_cheby2,
    "jacobi": JacobiKANLayer,
    "legendre": LegendreKANLayer,
    "gegenbauer": GegenbauerKANLayer,
    "hermite": HermiteKANLayer,
    "hermite_prob": _make_hermite_prob,
    "hermite_phys": _make_hermite_phys,
    "laguerre": LaguerreKANLayer,
    "bernstein": BernsteinKANLayer,
    "bezier": BernsteinKANLayer,
    "fourier": FourierKANLayer,
    "wav": WavKANLayer,
    "wavelet": WavKANLayer,
    "rational": GRKANLayer,
    "grkan": GRKANLayer,
    "kat": GRKANLayer,
}


def KANLinear(
    in_features: int,
    out_features: int,
    variant: str = "bspline",
    **kwargs,
) -> KANLayerBase:
    """Unified drop-in KAN linear layer factory supporting all KAN variants."""
    key = variant.lower()
    if key not in KAN_VARIANTS:
        raise ValueError(f"Unknown KAN variant '{variant}'. Available: {sorted(KAN_VARIANTS.keys())}")
    return KAN_VARIANTS[key](in_features, out_features, **kwargs)
