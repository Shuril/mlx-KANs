"""mlx_kans: Kolmogorov-Arnold Networks for Apple Silicon (MLX, Metal, C/Accelerate).

Provides training and inference layers for common KAN variants using Metal kernels
with custom MLX VJPs, a C/NEON/Accelerate (AMX) inference backend, and optional
lookup-table baking.
"""

from . import kernels, native
from .attention import KATFFN, KANAttention, KATBlock
from .conv import KANConv1d, KANConv2d
from .layers import (
    KAN_VARIANTS,
    BakedLUTKANLayer,
    BernsteinKANLayer,
    BSplineKANLayer,
    ChebyKANLayer,
    FasterKANLayer,
    FastKANLayer,
    FourierKANLayer,
    GegenbauerKANLayer,
    GRKANLayer,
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
from .models import KAN, BakedKAN, DeepKAN
from .recurrent import KANGRU, KANGRUCell

__version__ = "0.2.0"

__all__ = [
    "KAN",
    "KANGRU",
    "KAN_VARIANTS",
    "KATFFN",
    "BSplineKANLayer",
    "BakedKAN",
    "BakedLUTKANLayer",
    "BernsteinKANLayer",
    "ChebyKANLayer",
    "DeepKAN",
    "FastKANLayer",
    "FasterKANLayer",
    "FourierKANLayer",
    "GRKANLayer",
    "GegenbauerKANLayer",
    "HermiteKANLayer",
    "JacobiKANLayer",
    "KANAttention",
    "KANConv1d",
    "KANConv2d",
    "KANGRUCell",
    "KANLayerBase",
    "KANLinear",
    "KATBlock",
    "LaguerreKANLayer",
    "LegendreKANLayer",
    "MultKANLayer",
    "RationalActivation",
    "RationalKANLayer",
    "ReLUKANLayer",
    "WavKANLayer",
    "__version__",
    "kernels",
    "native",
]
