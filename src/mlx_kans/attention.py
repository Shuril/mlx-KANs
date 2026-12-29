"""Kolmogorov-Arnold Transformer (KAT) and KAN Attention modules for MLX."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import mlx.core as mx
from mlx import nn

from .layers import (
    GRKANLayer,
    KANLinear,
    _ensure_mx,
    _require_int,
    _set_dtype_preserving_bspline_grids,
    _unfreeze_preserving_frozen_buffers,
)


class KATFFN(nn.Module):
    """Kolmogorov-Arnold Transformer FFN block (Yang & Wang, ICLR 2025).

    Replaces standard Transformer MLP with Group-Rational KAN layers:
        x -> GRKAN(d_model -> d_ff, init='identity') -> GRKAN(d_ff -> d_model, init='gelu')
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        num_groups: int = 8,
        m_degree: int = 5,
        n_degree: int = 4,
        act_init: str = "gelu",
        dropout: float = 0.0,
        backend: str = "auto",
        dtype: mx.Dtype = mx.float32,
    ):
        super().__init__()
        d_model = _require_int(d_model, "d_model")
        if d_model < 1:
            raise ValueError(f"d_model must be >= 1, got {d_model}.")
        d_ff_val = _require_int(d_ff, "d_ff") if d_ff is not None else (4 * d_model)
        if d_ff_val < 1:
            raise ValueError(f"d_ff must be >= 1, got {d_ff_val}.")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout}.")
        self.d_model = d_model
        self.fc1 = GRKANLayer(
            d_model, d_ff_val, num_groups=num_groups,
            m_degree=m_degree, n_degree=n_degree, init="identity", backend=backend, dtype=dtype,
        )
        self.fc2 = GRKANLayer(
            d_ff_val, d_model, num_groups=num_groups,
            m_degree=m_degree, n_degree=n_degree, init=act_init, backend=backend, dtype=dtype,
        )
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else None

    def __call__(self, x: mx.array) -> mx.array:
        x = _ensure_mx(x)
        h = self.fc1(x)
        if self.drop is not None:
            h = self.drop(h)
        h = self.fc2(h)
        if self.drop is not None:
            h = self.drop(h)
        return h


class KANAttention(nn.Module):
    """Multi-Head Attention with KAN Q/K/V/O projections and MLX Flash SDPA."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        proj_variant: str = "rational",
        **kan_kwargs,
    ):
        super().__init__()
        d_model = _require_int(d_model, "d_model")
        num_heads = _require_int(num_heads, "num_heads")
        if d_model < 1 or num_heads < 1:
            raise ValueError(f"d_model and num_heads must be >= 1, got ({d_model}, {num_heads}).")
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads}).")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = KANLinear(d_model, d_model, variant=proj_variant, **kan_kwargs)
        self.k_proj = KANLinear(d_model, d_model, variant=proj_variant, **kan_kwargs)
        self.v_proj = KANLinear(d_model, d_model, variant=proj_variant, **kan_kwargs)
        self.o_proj = KANLinear(d_model, d_model, variant=proj_variant, **kan_kwargs)

    def __call__(self, x: mx.array, mask: mx.array | None = None) -> mx.array:
        x = _ensure_mx(x)
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"KANAttention expects [B, T, {self.d_model}], got shape {x.shape}.")
        B, T, D = x.shape
        if B == 0 or T == 0:
            return self.o_proj(mx.zeros((B, T, D), dtype=x.dtype))
        q = self.q_proj(x).reshape(B, T, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, T, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, T, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        if mask is not None and not isinstance(mask, str):
            mask = _ensure_mx(mask)
            if mask.ndim == 3:
                mask = mask[:, None, :, :]
            if mx.issubdtype(mask.dtype, mx.floating) and mask.dtype != q.dtype:
                mask = mask.astype(q.dtype)
        attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, T, D)
        return self.o_proj(attn_out)

    def set_dtype(self, dtype: mx.Dtype, predicate: Callable[[Any], bool] | None = None) -> None:
        _set_dtype_preserving_bspline_grids(self, dtype, predicate=predicate)

    def unfreeze(
        self,
        keys: str | list[str] | None = None,
        strict: bool = False,
        recurse: bool = True,
    ) -> nn.Module:
        return _unfreeze_preserving_frozen_buffers(self, keys=keys, strict=strict, recurse=recurse)


class KATBlock(nn.Module):
    """Full Pre-Norm Kolmogorov-Arnold Transformer (KAT) block."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        d_ff: int | None = None,
        num_groups: int = 8,
        kan_attention: bool = False,
        ffn_variant: str = "rational",
        dropout: float = 0.0,
        dtype: mx.Dtype = mx.float32,
        **ffn_kwargs,
    ):
        super().__init__()
        d_model = _require_int(d_model, "d_model")
        num_heads = _require_int(num_heads, "num_heads")
        if d_model < 1 or num_heads < 1:
            raise ValueError(f"d_model and num_heads must be >= 1, got ({d_model}, {num_heads}).")
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads}).")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout}.")
        self.d_model = d_model
        self.norm1 = nn.RMSNorm(d_model)
        self.norm2 = nn.RMSNorm(d_model)
        self.norm1.set_dtype(dtype)
        self.norm2.set_dtype(dtype)
        self.attn: KANAttention | nn.MultiHeadAttention
        if kan_attention:
            self.attn = KANAttention(
                d_model, num_heads=num_heads, proj_variant="rational",
                num_groups=num_groups, dtype=dtype,
                backend=ffn_kwargs.get("backend", "auto"),
            )
        else:
            self.attn = nn.MultiHeadAttention(d_model, num_heads)
            self.attn.set_dtype(dtype)
        self._use_kan_attn = kan_attention

        self.ffn: KATFFN | nn.Sequential
        if ffn_variant.lower() in ("rational", "grkan", "kat"):
            self.ffn = KATFFN(
                d_model, d_ff=d_ff, num_groups=num_groups, dropout=dropout, dtype=dtype, **ffn_kwargs
            )
        else:
            d_ff_val = _require_int(d_ff, "d_ff") if d_ff is not None else (2 * d_model)
            if d_ff_val < 1:
                raise ValueError(f"d_ff must be >= 1, got {d_ff_val}.")
            ffn_layers: list[nn.Module] = [KANLinear(d_model, d_ff_val, variant=ffn_variant, dtype=dtype, **ffn_kwargs)]
            if dropout > 0.0:
                ffn_layers.append(nn.Dropout(dropout))
            ffn_layers.append(KANLinear(d_ff_val, d_model, variant=ffn_variant, dtype=dtype, **ffn_kwargs))
            if dropout > 0.0:
                ffn_layers.append(nn.Dropout(dropout))
            self.ffn = nn.Sequential(*ffn_layers)

    def __call__(self, x: mx.array, mask: mx.array | None = None) -> mx.array:
        x = _ensure_mx(x)
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"KATBlock expects [B, T, {self.d_model}], got shape {x.shape}.")
        if not mx.issubdtype(x.dtype, mx.floating):
            x = x.astype(mx.float32)
        if mask is not None and not isinstance(mask, str):
            mask = _ensure_mx(mask)
            if mask.ndim == 3:
                mask = mask[:, None, :, :]
        h = self.norm1(x)
        if isinstance(self.attn, KANAttention):
            x = x + self.attn(h, mask=mask)
        else:
            attn_mask = mask
            if (
                attn_mask is not None
                and not isinstance(attn_mask, str)
                and mx.issubdtype(attn_mask.dtype, mx.floating)
                and attn_mask.dtype != h.dtype
            ):
                attn_mask = attn_mask.astype(h.dtype)
            x = x + self.attn(h, h, h, mask=attn_mask)
        x = x + self.ffn(self.norm2(x))
        return x

    def set_dtype(self, dtype: mx.Dtype, predicate: Callable[[Any], bool] | None = None) -> None:
        _set_dtype_preserving_bspline_grids(self, dtype, predicate=predicate)

    def unfreeze(
        self,
        keys: str | list[str] | None = None,
        strict: bool = False,
        recurse: bool = True,
    ) -> nn.Module:
        return _unfreeze_preserving_frozen_buffers(self, keys=keys, strict=strict, recurse=recurse)
