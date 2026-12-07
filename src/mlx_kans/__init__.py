"""mlx_kans — Kolmogorov-Arnold Networks for Apple Silicon (MLX, Metal, C/Accelerate).

Provides training and inference layers for common KAN variants using Metal kernels
with custom MLX VJPs, a C/NEON/Accelerate (AMX) inference backend, and optional
lookup-table baking.
"""

from . import kernels, native
from .attention import KANAttention, KATBlock, KATFFN
from .conv import KANConv1d, KANConv2d
from .layers import (
    KAN_VARIANTS,
    BSplineKANLayer,
    BakedLUTKANLayer,
    BernsteinKANLayer,
    ChebyKANLayer,
    FastKANLayer,
    FasterKANLayer,
    FourierKANLayer,
    GRKANLayer,
    GegenbauerKANLayer,
    HermiteKANLayer,
    JacobiKANLayer,
    KANLayerBase,
    KANLinear,
    LaguerreKANLayer,
    LegendreKANLayer,
    MultKANLayer,
    RationalActivation,
    RationalKANLayer,
    ReLUKANLayer,
    WavKANLayer,
)
from .models import BakedKAN, DeepKAN, KAN
from .recurrent import KANGRU, KANGRUCell

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "kernels",
    "native",
    "KANLayerBase",
    "KANLinear",
    "KAN_VARIANTS",
    "BSplineKANLayer",
    "FastKANLayer",
    "FasterKANLayer",
    "ReLUKANLayer",
    "ChebyKANLayer",
    "JacobiKANLayer",
    "LegendreKANLayer",
    "GegenbauerKANLayer",
    "HermiteKANLayer",
    "LaguerreKANLayer",
    "BernsteinKANLayer",
    "FourierKANLayer",
    "WavKANLayer",
    "RationalActivation",
    "GRKANLayer",
    "RationalKANLayer",
    "MultKANLayer",
    "KANConv1d",
    "KANConv2d",
    "KATFFN",
    "KANAttention",
    "KATBlock",
    "KANGRUCell",
    "KANGRU",
    "KAN",
    "DeepKAN",
    "BakedLUTKANLayer",
    "BakedKAN",
]
