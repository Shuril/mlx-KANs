"""Convolutional KAN layers (KANConv1d, KANConv2d) with custom Metal im2col/col2im."""

from __future__ import annotations

from typing import Optional, Tuple, Union

import mlx.core as mx
import mlx.nn as nn

from .kernels import im2col_1d, im2col_2d
from .layers import BakedLUTKANLayer, KANLayerBase, KANLinear, _ensure_mx


def _require_int(v: int, name: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"{name} must be an int, got {type(v).__name__}.")
    return int(v)


def _pair(v: Union[int, Tuple[int, int]], name: str = "arg") -> Tuple[int, int]:
    if isinstance(v, bool):
        raise ValueError(f"{name} must be an int or 2-tuple of ints, got bool.")
    if isinstance(v, int):
        return (v, v)
    if isinstance(v, (tuple, list)) and len(v) == 2:
        return (_require_int(v[0], name), _require_int(v[1], name))
    raise ValueError(f"{name} must be an int or 2-tuple of ints, got {v!r}.")


class KANConv2d(nn.Module):
    """2D Convolutional KAN layer (NHWC MLX-native layout).

    Extracts patches via custom Metal `im2col_2d` (with gather-based zero-atomic
    `col2im_2d` VJP) and applies any KAN variant across the patch dimension.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]] = 3,
        stride: Union[int, Tuple[int, int]] = 1,
        padding: Union[int, Tuple[int, int]] = 0,
        dilation: Union[int, Tuple[int, int]] = 1,
        variant: str = "fast",
        **kan_kwargs,
    ):
        super().__init__()
        self.in_channels = _require_int(in_channels, "in_channels")
        self.out_channels = _require_int(out_channels, "out_channels")
        self.kernel_size = _pair(kernel_size, "kernel_size")
        self.stride = _pair(stride, "stride")
        self.padding = _pair(padding, "padding")
        self.dilation = _pair(dilation, "dilation")
        if self.in_channels < 1 or self.out_channels < 1:
            raise ValueError(f"in_channels and out_channels must be >= 1, got ({in_channels}, {out_channels}).")
        if any(v < 1 for v in (*self.kernel_size, *self.stride, *self.dilation)) or any(v < 0 for v in self.padding):
            raise ValueError("kernel_size, stride, dilation must be >= 1 and padding must be >= 0.")
        self.variant = variant

        patch_dim = self.kernel_size[0] * self.kernel_size[1] * self.in_channels
        self.kan: Union[KANLayerBase, BakedLUTKANLayer] = KANLinear(
            patch_dim, out_channels, variant=variant, **kan_kwargs
        )

    def __call__(self, x: mx.array) -> mx.array:
        x = _ensure_mx(x)
        if x.ndim != 4 or x.shape[-1] != self.in_channels:
            raise ValueError(f"KANConv2d expects [N, H, W, {self.in_channels}], got shape {x.shape}.")
        if not mx.issubdtype(x.dtype, mx.floating):
            x = x.astype(mx.float32)
        N, H, W, _ = x.shape
        if H <= 0 or W <= 0:
            raise ValueError(f"KANConv2d requires H >= 1 and W >= 1, got shape {x.shape}.")
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding
        dh, dw = self.dilation
        H_out = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        W_out = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        if H_out <= 0 or W_out <= 0:
            raise ValueError(f"Invalid output spatial size ({H_out}, {W_out}) for input ({H}, {W}).")

        cols = im2col_2d(x, self.kernel_size, self.stride, self.padding, self.dilation)
        out = _ensure_mx(self.kan(cols))
        return out.reshape(N, H_out, W_out, self.out_channels)

    def compile_for_inference(
        self,
        lut_size: int = 256,
        x_range: Tuple[float, float] = (-3.0, 3.0),
        interp: str = "linear",
        dtype: Optional[mx.Dtype] = None,
        backend: str = "metal",
    ) -> "KANConv2d":
        """Replace inner KAN layer with a baked LUT layer for inference."""
        if isinstance(self.kan, BakedLUTKANLayer):
            raise RuntimeError("KANConv2d is already compiled for inference.")
        compiled = KANConv2d.__new__(KANConv2d)
        nn.Module.__init__(compiled)
        compiled.in_channels = self.in_channels
        compiled.out_channels = self.out_channels
        compiled.kernel_size = self.kernel_size
        compiled.stride = self.stride
        compiled.padding = self.padding
        compiled.dilation = self.dilation
        compiled.variant = "baked_lut"
        compiled.kan = self.kan.bake_lut(
            lut_size=lut_size, x_range=x_range, interp=interp, dtype=dtype, backend=backend
        )
        return compiled


class KANConv1d(nn.Module):
    """1D Convolutional KAN layer (NLC MLX-native layout: [N, L, C])."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        variant: str = "fast",
        **kan_kwargs,
    ):
        super().__init__()
        self.in_channels = _require_int(in_channels, "in_channels")
        self.out_channels = _require_int(out_channels, "out_channels")
        self.kernel_size = _require_int(kernel_size, "kernel_size")
        self.stride = _require_int(stride, "stride")
        self.padding = _require_int(padding, "padding")
        self.dilation = _require_int(dilation, "dilation")
        if self.in_channels < 1 or self.out_channels < 1:
            raise ValueError(f"in_channels and out_channels must be >= 1, got ({in_channels}, {out_channels}).")
        if self.kernel_size < 1 or self.stride < 1 or self.dilation < 1 or self.padding < 0:
            raise ValueError("kernel_size, stride, dilation must be >= 1 and padding must be >= 0.")
        self.variant = variant

        patch_dim = self.kernel_size * self.in_channels
        self.kan: Union[KANLayerBase, BakedLUTKANLayer] = KANLinear(
            patch_dim, out_channels, variant=variant, **kan_kwargs
        )

    def __call__(self, x: mx.array) -> mx.array:
        x = _ensure_mx(x)
        if x.ndim != 3 or x.shape[-1] != self.in_channels:
            raise ValueError(f"KANConv1d expects [N, L, {self.in_channels}], got shape {x.shape}.")
        if not mx.issubdtype(x.dtype, mx.floating):
            x = x.astype(mx.float32)
        N, L, _ = x.shape
        if L <= 0:
            raise ValueError(f"KANConv1d requires L >= 1, got shape {x.shape}.")
        L_out = (L + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        if L_out <= 0:
            raise ValueError(f"Invalid output length {L_out} for input length {L}.")
        cols = im2col_1d(x, self.kernel_size, self.stride, self.padding, self.dilation)
        out = _ensure_mx(self.kan(cols))
        return out.reshape(N, L_out, self.out_channels)

    def compile_for_inference(
        self,
        lut_size: int = 256,
        x_range: Tuple[float, float] = (-3.0, 3.0),
        interp: str = "linear",
        dtype: Optional[mx.Dtype] = None,
        backend: str = "metal",
    ) -> "KANConv1d":
        """Replace inner KAN layer with a baked LUT layer for inference."""
        if isinstance(self.kan, BakedLUTKANLayer):
            raise RuntimeError("KANConv1d is already compiled for inference.")
        compiled = KANConv1d.__new__(KANConv1d)
        nn.Module.__init__(compiled)
        compiled.in_channels = self.in_channels
        compiled.out_channels = self.out_channels
        compiled.kernel_size = self.kernel_size
        compiled.stride = self.stride
        compiled.padding = self.padding
        compiled.dilation = self.dilation
        compiled.variant = "baked_lut"
        compiled.kan = self.kan.bake_lut(
            lut_size=lut_size, x_range=x_range, interp=interp, dtype=dtype, backend=backend
        )
        return compiled
