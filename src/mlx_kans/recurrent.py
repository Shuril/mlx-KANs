"""Recurrent KAN architectures (KANGRUCell, KANGRU) for sequence modeling."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mlx.core as mx
from mlx import nn

from .layers import (
    KANLinear,
    _ensure_mx,
    _require_int,
    _set_dtype_preserving_bspline_grids,
    _unfreeze_preserving_frozen_buffers,
)


class KANGRUCell(nn.Module):
    """GRU cell replacing linear gate projections with KAN layers."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        variant: str = "fast",
        **kan_kwargs,
    ):
        super().__init__()
        input_size = _require_int(input_size, "input_size")
        hidden_size = _require_int(hidden_size, "hidden_size")
        if input_size < 1 or hidden_size < 1:
            raise ValueError(f"input_size and hidden_size must be >= 1, got ({input_size}, {hidden_size}).")
        self.input_size = input_size
        self.hidden_size = hidden_size
        cat_dim = input_size + hidden_size
        self.gate_zr = KANLinear(cat_dim, 2 * hidden_size, variant=variant, **kan_kwargs)
        self.cand_n = KANLinear(cat_dim, hidden_size, variant=variant, **kan_kwargs)

    def __call__(self, x: mx.array, h: mx.array | None = None) -> mx.array:
        x = _ensure_mx(x)
        if x.ndim < 1 or x.shape[-1] != self.input_size:
            raise ValueError(f"KANGRUCell expects [..., {self.input_size}], got shape {x.shape}.")
        if not mx.issubdtype(x.dtype, mx.floating):
            x = x.astype(mx.float32)
        expected_h_shape = (*x.shape[:-1], self.hidden_size)
        if h is None:
            h = mx.zeros(expected_h_shape, dtype=x.dtype)
        else:
            h = _ensure_mx(h)
            if h.shape != expected_h_shape:
                raise ValueError(f"KANGRUCell expects hidden state shape {expected_h_shape}, got {h.shape}.")
            if not mx.issubdtype(h.dtype, mx.floating):
                h = h.astype(mx.float32)
        xh = mx.concatenate([x, h], axis=-1)
        zr = mx.sigmoid(self.gate_zr(xh))
        z = zr[..., : self.hidden_size]
        r = zr[..., self.hidden_size :]
        n = mx.tanh(self.cand_n(mx.concatenate([x, r * h], axis=-1)))
        return (1.0 - z) * n + z * h

    def set_dtype(self, dtype: mx.Dtype, predicate: Callable[[Any], bool] | None = None) -> None:
        _set_dtype_preserving_bspline_grids(self, dtype, predicate=predicate)

    def unfreeze(
        self,
        keys: str | list[str] | None = None,
        strict: bool = False,
        recurse: bool = True,
    ) -> nn.Module:
        return _unfreeze_preserving_frozen_buffers(self, keys=keys, strict=strict, recurse=recurse)


class KANGRU(nn.Module):
    """Sequence-level KAN-GRU operating on [B, T, input_size]."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        variant: str = "fast",
        **kan_kwargs,
    ):
        super().__init__()
        self.cell = KANGRUCell(input_size, hidden_size, variant=variant, **kan_kwargs)

    def __call__(
        self,
        x: mx.array,
        h0: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        x = _ensure_mx(x)
        if x.ndim != 3 or x.shape[-1] != self.cell.input_size:
            raise ValueError(f"KANGRU expects [B, T, {self.cell.input_size}], got shape {x.shape}.")
        if not mx.issubdtype(x.dtype, mx.floating):
            x = x.astype(mx.float32)
        B, T, _ = x.shape
        if h0 is not None:
            h0 = _ensure_mx(h0)
            if h0.shape != (B, self.cell.hidden_size):
                raise ValueError(f"KANGRU expects h0 shape {(B, self.cell.hidden_size)}, got {h0.shape}.")
            if not mx.issubdtype(h0.dtype, mx.floating):
                h0 = h0.astype(mx.float32)
            h = h0
        else:
            h = mx.zeros((B, self.cell.hidden_size), dtype=x.dtype)
        if T == 0:
            probe_x = mx.zeros((0, self.cell.input_size), dtype=x.dtype)
            probe_h = mx.zeros((0, self.cell.hidden_size), dtype=h.dtype)
            out_dt = self.cell(probe_x, probe_h).dtype
            return mx.zeros((B, 0, self.cell.hidden_size), dtype=out_dt), h.astype(out_dt)
        outputs = []
        for t in range(T):
            h = self.cell(x[:, t, :], h)
            outputs.append(h)
        return mx.stack(outputs, axis=1), h

    def set_dtype(self, dtype: mx.Dtype, predicate: Callable[[Any], bool] | None = None) -> None:
        _set_dtype_preserving_bspline_grids(self, dtype, predicate=predicate)

    def unfreeze(
        self,
        keys: str | list[str] | None = None,
        strict: bool = False,
        recurse: bool = True,
    ) -> nn.Module:
        return _unfreeze_preserving_frozen_buffers(self, keys=keys, strict=strict, recurse=recurse)
