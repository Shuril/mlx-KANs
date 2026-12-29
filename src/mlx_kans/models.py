"""Multi-layer DeepKAN container, grid refinement, symbolic summary, and LUT compiler."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, cast

import mlx.core as mx
import numpy as np
from mlx import nn

from . import native
from .kernels.functional import _F32_TINY, _validate_f32_lut_range
from .layers import (
    BakedLUTKANLayer,
    BSplineKANLayer,
    KANLayerBase,
    KANLinear,
    _clone_norm,
    _ensure_mx,
    _infer_layer_dtype,
    _require_int,
    _set_dtype_preserving_bspline_grids,
    _unfreeze_preserving_frozen_buffers,
)


class BakedKAN(nn.Module):
    """Inference model using pre-sampled edge lookup tables (Metal or NEON)."""

    def __init__(
        self,
        layers: Sequence[BakedLUTKANLayer],
        norms: Sequence[nn.Module | None],
        residual: bool = False,
    ):
        super().__init__()
        self.layers = list(layers)
        self.norms = list(norms)
        if len(self.layers) < 1:
            raise ValueError("BakedKAN requires at least one layer.")
        if len(self.norms) != len(self.layers):
            raise ValueError(
                f"BakedKAN norms length ({len(self.norms)}) must match layers length ({len(self.layers)})."
            )
        for i in range(len(self.layers) - 1):
            if self.layers[i].out_features != self.layers[i + 1].in_features:
                raise ValueError(
                    f"BakedKAN layer {i} out_features ({self.layers[i].out_features}) != "
                    f"layer {i + 1} in_features ({self.layers[i + 1].in_features})."
                )
        self.residual = bool(residual)
        self.freeze(recurse=True)

    def unfreeze(
        self,
        keys: str | list[str] | None = None,
        strict: bool = False,
        recurse: bool = True,
    ) -> nn.Module:
        """Keep BakedKAN frozen (compiled inference-only model)."""
        self.freeze(recurse=True)
        return self

    def __call__(self, x: mx.array | np.ndarray) -> mx.array | np.ndarray:
        if isinstance(x, np.ndarray) and all(getattr(layer, "backend", None) == "amx" for layer in self.layers):
            return self.forward_amx(x)
        cur: mx.array = _ensure_mx(x)
        if not mx.issubdtype(cur.dtype, mx.floating):
            cur = cur.astype(mx.float32)
        for i, layer in enumerate(self.layers):
            norm = self.norms[i]
            h = norm(cur) if norm is not None else cur
            y = cast(mx.array, layer(h))
            if self.residual and y.shape == cur.shape:
                cur = cur + y
            else:
                cur = y
        return cur

    def forward_amx(self, x: np.ndarray | mx.array) -> np.ndarray:
        """Run compiled multi-layer LUT model end-to-end via ARM64 NEON."""
        h = native._fast_f32_np(x)
        for i, layer in enumerate(self.layers):
            norm = self.norms[i]
            if norm is not None:
                inp_mx = norm(mx.array(h))
                mx.eval(inp_mx)
                inp = native._to_f32_np(inp_mx)
            else:
                inp = h
            y = layer.forward_amx(inp)
            h = (h + y) if (self.residual and y.shape == h.shape) else y
        return h


class KAN(nn.Module):
    """Multi-layer Kolmogorov-Arnold Network supporting any KAN variant or mix of variants.

    Features:
    - Any variant (`bspline`, `fast`, `faster`, `relu`, `cheby1`, `cheby2`, `jacobi`,
      `legendre`, `gegenbauer`, `hermite`, `laguerre`, `bernstein`, `fourier`, `wav`, `rational`)
    - Optional LayerNorm / RMSNorm between layers and residual skip connections
    - Layer-by-layer adaptive `update_grid(x)` and coarse-to-fine `extend_grid(G_new)`
    - L1 + entropy `regularization_loss()`
    - C-accelerated `symbolic_summary()` across all edges
    - One-call `compile_for_inference()` baking the whole network into O(1) Metal LUTs!
    """

    def __init__(
        self,
        widths: Sequence[int],
        variant: str | Sequence[str] = "bspline",
        norm: str | None = None,
        residual: bool = False,
        dropout: float = 0.0,
        **layer_kwargs,
    ):
        super().__init__()
        if len(widths) < 2:
            raise ValueError("widths must have at least 2 entries: [in_dim, ..., out_dim].")
        self.widths = [_require_int(w, "widths element") for w in widths]
        if any(w < 1 for w in self.widths):
            raise ValueError(f"All widths must be >= 1, got {self.widths}.")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout}.")
        if norm is not None and norm.lower() not in ("layernorm", "rmsnorm"):
            raise ValueError(f"Unknown norm '{norm}'. Use None, 'layernorm', or 'rmsnorm'.")
        self.residual = bool(residual)
        num_layers = len(self.widths) - 1

        if isinstance(variant, str):
            variants = [variant] * num_layers
        else:
            variants = list(variant)
            if len(variants) != num_layers:
                raise ValueError("variant sequence length must match len(widths) - 1.")

        self.layers: list[KANLayerBase] = []
        self.norms: list[nn.Module | None] = []
        norm_dtype = layer_kwargs.get("dtype", mx.float32)
        for i in range(num_layers):
            d_in, d_out = self.widths[i], self.widths[i + 1]
            self.layers.append(KANLinear(d_in, d_out, variant=variants[i], **layer_kwargs))
            if norm is None or i == 0:
                self.norms.append(None)
            elif norm.lower() == "layernorm":
                ln = nn.LayerNorm(d_in)
                ln.set_dtype(norm_dtype)
                self.norms.append(ln)
            else:
                rn = nn.RMSNorm(d_in)
                rn.set_dtype(norm_dtype)
                self.norms.append(rn)

        self.drop = nn.Dropout(dropout) if dropout > 0.0 else None

    def __call__(self, x: mx.array | np.ndarray) -> mx.array | np.ndarray:
        was_np = isinstance(x, np.ndarray)
        all_amx = all(getattr(layer, "backend", None) == "amx" for layer in self.layers)
        if was_np and all_amx and (self.drop is None or not self.training):
            return self.forward_amx(x)
        cur: mx.array = _ensure_mx(x)
        if not mx.issubdtype(cur.dtype, mx.floating):
            cur = cur.astype(mx.float32)
        for i, layer in enumerate(self.layers):
            norm = self.norms[i]
            h = norm(cur) if norm is not None else cur
            if self.drop is not None and i > 0:
                h = self.drop(h)
            y = cast(mx.array, layer(h))
            if self.residual and y.shape == cur.shape:
                cur = cur + y
            else:
                cur = y
        if was_np and all_amx:
            mx.eval(cur)
            return native._to_f32_np(cur)
        return cur

    def regularization_loss(self, l1_weight: float = 1.0, entropy_weight: float = 0.0) -> mx.array:
        total = mx.array(0.0, dtype=mx.float32)
        for layer in self.layers:
            total = total + layer.regularization_loss(l1_weight=l1_weight, entropy_weight=entropy_weight)
        return total

    def update_grid(
        self,
        x: mx.array | np.ndarray,
        grid_eps: float = 0.02,
        margin: float = 0.01,
        ridge_lambda: float = 1e-5,
    ) -> None:
        """Propagate x through the network and adaptively update all BSplineKANLayer grids."""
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
        h = _ensure_mx(x)
        if not mx.issubdtype(h.dtype, mx.floating):
            h = h.astype(mx.float32)
        if h.ndim < 1 or h.shape[-1] != self.widths[0]:
            raise ValueError(f"Expected x last dim == {self.widths[0]}, got shape {h.shape}.")
        if h.size == 0:
            raise ValueError("update_grid requires at least 1 sample (got empty batch).")
        for i, layer in enumerate(self.layers):
            norm = self.norms[i]
            inp = norm(h) if norm is not None else h
            if isinstance(layer, BSplineKANLayer):
                layer.update_grid(inp, grid_eps=grid_eps, margin=margin, ridge_lambda=ridge_lambda)
            y = layer(inp)
            h = (h + y) if (self.residual and y.shape == h.shape) else y

    def extend_grid(
        self,
        new_grid_size: int,
        x: mx.array | np.ndarray | None = None,
        grid_eps: float = 0.02,
        margin: float = 0.01,
        ridge_lambda: float = 1e-5,
    ) -> None:
        """Coarse-to-fine grid refinement across all BSplineKANLayer layers."""
        new_grid_size = _require_int(new_grid_size, "new_grid_size")
        if new_grid_size < 1:
            raise ValueError(f"new_grid_size must be >= 1, got {new_grid_size}.")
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
        for idx, layer in enumerate(self.layers):
            if isinstance(layer, BSplineKANLayer) and new_grid_size <= layer.grid_size:
                raise ValueError(
                    f"new_grid_size ({new_grid_size}) must exceed layer {idx} grid_size ({layer.grid_size})."
                )
        h = _ensure_mx(x) if x is not None else None
        if h is not None:
            if not mx.issubdtype(h.dtype, mx.floating):
                h = h.astype(mx.float32)
            if h.ndim < 1 or h.shape[-1] != self.widths[0]:
                raise ValueError(f"Expected x last dim == {self.widths[0]}, got shape {h.shape}.")
            if h.size == 0:
                raise ValueError("extend_grid requires at least 1 sample when x is provided (got empty batch).")
        for i, layer in enumerate(self.layers):
            inp = None
            if h is not None:
                norm = self.norms[i]
                inp = norm(h) if norm is not None else h
            if isinstance(layer, BSplineKANLayer):
                layer.extend_grid(
                    new_grid_size=new_grid_size,
                    x=inp,
                    grid_eps=grid_eps,
                    margin=margin,
                    ridge_lambda=ridge_lambda,
                )
            if h is not None:
                y = layer(inp)
                h = (h + y) if (self.residual and y.shape == h.shape) else y

    def symbolic_summary(
        self,
        x_range: tuple[float, float] = (-2.0, 2.0),
        n_samples: int = 200,
        top_k: int = 1,
    ) -> list[dict[tuple[int, int], list[dict[str, Any]]]]:
        """Run C symbolic regression across every edge of every layer."""
        lo, hi = float(x_range[0]), float(x_range[1])
        if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
            raise ValueError(f"x_range must be finite with hi > lo, got {x_range}.")
        n_samples = _require_int(n_samples, "n_samples")
        top_k = _require_int(top_k, "top_k")
        if n_samples < 4:
            raise ValueError(f"n_samples must be >= 4, got {n_samples}.")
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}.")
        t_np = np.ascontiguousarray(np.linspace(lo, hi, n_samples, dtype=np.float64), dtype=np.float32)
        t = mx.array(t_np)
        summary = []
        for layer in self.layers:
            edges = layer.eval_edge_grid(t).astype(mx.float32)
            mx.eval(edges)
            edges_np = np.asarray(edges, dtype=np.float32)
            layer_fits: dict[tuple[int, int], list[dict[str, Any]]] = {}
            for i in range(layer.in_features):
                for o in range(layer.out_features):
                    y_edge = np.ascontiguousarray(edges_np[i, :, o], dtype=np.float32)
                    layer_fits[(i, o)] = native.fit_symbolic_1d(t_np, y_edge, top_k=top_k)
            summary.append(layer_fits)
        return summary

    def forward_amx(self, x: np.ndarray | mx.array) -> np.ndarray:
        """Run full multi-layer KAN end-to-end on Apple Silicon AMX + NEON."""
        h = native._fast_f32_np(x)
        for i, layer in enumerate(self.layers):
            norm = self.norms[i]
            if norm is not None:
                inp_mx = norm(mx.array(h))
                mx.eval(inp_mx)
                inp = native._to_f32_np(inp_mx)
            else:
                inp = h
            y = layer.forward_amx(inp)
            if self.residual and y.shape == h.shape:
                h = h + y
            else:
                h = y
        return h

    def compile_for_inference(
        self,
        lut_size: int = 256,
        x_range: tuple[float, float] = (-3.0, 3.0),
        calibration_x: mx.array | None = None,
        margin: float = 0.25,
        interp: str = "linear",
        dtype: mx.Dtype | None = None,
        backend: str | None = None,
    ) -> BakedKAN:
        """Compile the entire multi-layer KAN into an O(1)-per-edge Metal or NEON/AMX LUT model.

        If `calibration_x` is provided, calibrates each layer's exact LUT [x_min, x_max]
        range automatically from the layer's activation distribution.
        """
        lut_size = _require_int(lut_size, "lut_size")
        if lut_size < 2 or lut_size > (1 << 24) + 1:
            raise ValueError(f"lut_size must be in [2, {(1 << 24) + 1}], got {lut_size}.")
        _validate_f32_lut_range(float(x_range[0]), float(x_range[1]), lut_size)
        if interp not in ("linear", "cubic"):
            raise ValueError(f"Unknown interp '{interp}'. Use 'linear' or 'cubic'.")
        if not (math.isfinite(float(margin)) and float(margin) >= 0.0):
            raise ValueError(f"margin must be finite and >= 0, got {margin}.")
        if backend is None:
            backend = "amx" if all(getattr(layer, "backend", None) == "amx" for layer in self.layers) else "metal"
        if backend not in ("metal", "auto", "amx"):
            raise ValueError(f"Unknown backend '{backend}'. Use 'metal', 'auto', or 'amx'.")
        if calibration_x is not None:
            calibration_x = _ensure_mx(calibration_x)
            if not mx.issubdtype(calibration_x.dtype, mx.floating):
                calibration_x = calibration_x.astype(mx.float32)
            if calibration_x.size == 0:
                raise ValueError("calibration_x must be non-empty.")
            if calibration_x.ndim < 1 or calibration_x.shape[-1] != self.widths[0]:
                raise ValueError(
                    f"calibration_x last dim must match input width {self.widths[0]}, got shape {calibration_x.shape}."
                )
        baked_layers: list[BakedLUTKANLayer] = []
        cloned_norms: list[nn.Module | None] = []
        h = calibration_x
        for i, layer in enumerate(self.layers):
            layer_dtype = dtype if dtype is not None else _infer_layer_dtype(layer)
            layer_range = x_range
            if h is not None:
                norm = self.norms[i]
                inp = norm(h) if norm is not None else h
                layer_norm = getattr(layer, "norm", None)
                cal_inp = layer_norm(inp) if layer_norm is not None else inp
                mx.eval(cal_inp)
                cal_np = np.asarray(cal_inp.astype(mx.float32))
                finite = cal_np[np.isfinite(cal_np)]
                if finite.size > 0:
                    lo = float(np.min(finite)) - margin
                    hi = float(np.max(finite)) + margin
                    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                        lo32 = float(np.float32(lo))
                        hi32 = float(np.float32(hi))
                        x_mid32 = float(np.float32(0.5 * (lo32 + hi32)))
                        scale32 = float(np.float32(float(lut_size - 1) / (hi32 - lo32))) if hi32 > lo32 else float("inf")
                    if not (
                        math.isfinite(lo) and math.isfinite(hi)
                        and math.isfinite(lo32) and math.isfinite(hi32) and hi32 > lo32
                        and math.isfinite(x_mid32) and math.isfinite(scale32) and scale32 >= _F32_TINY
                    ):
                        mid = 0.5 * (lo + hi) if (math.isfinite(lo) and math.isfinite(hi)) else 0.0
                        if not math.isfinite(float(np.float32(mid))):
                            mid = 0.0
                        half_span = max(1.0, 1e-4 * abs(mid))
                        if not (math.isfinite(float(np.float32(mid - half_span))) and math.isfinite(float(np.float32(mid + half_span)))):
                            mid, half_span = 0.0, 1.0
                        lo, hi = mid - half_span, mid + half_span
                    layer_range = (lo, hi)
                y = layer(inp)
                h = (h + y) if (self.residual and y.shape == h.shape) else y
            baked_layers.append(
                layer.bake_lut(
                    lut_size=lut_size, x_range=layer_range, interp=interp,
                    dtype=layer_dtype, backend=backend,
                )
            )
            cloned_norms.append(_clone_norm(self.norms[i], dtype=layer_dtype))
        return BakedKAN(baked_layers, cloned_norms, residual=self.residual)

    def set_dtype(self, dtype: mx.Dtype, predicate: Callable[[Any], bool] | None = None) -> None:
        """Cast model parameters to `dtype`, preserving float32 spline knot grids."""
        _set_dtype_preserving_bspline_grids(self, dtype, predicate=predicate)

    def unfreeze(
        self,
        keys: str | list[str] | None = None,
        strict: bool = False,
        recurse: bool = True,
    ) -> nn.Module:
        """Unfreeze trainable parameters while keeping structural buffers frozen."""
        return _unfreeze_preserving_frozen_buffers(self, keys=keys, strict=strict, recurse=recurse)


DeepKAN = KAN
