# mlx-KANs

**English** | [Русский](README_RU.md)

A Kolmogorov-Arnold Network (KAN) library for Apple Silicon written with MLX, Metal kernels, C/Accelerate, and Python.

It provides training and inference implementations for common KAN basis families and layer architectures, along with a C/CPython extension for grid adaptation, symbolic curve fitting, and CPU/Accelerate inference.

## Requirements

- macOS on Apple Silicon (M1 / M2 / M3 / M4) with Xcode Command Line Tools (`clang`, Metal and Accelerate frameworks)
- Python >= 3.10
- `mlx >= 0.20.0`
- `numpy >= 1.24.0`

## Installation

```bash
pip install mlx-KANs
# or with uv
uv add mlx-KANs
```

From source:

```bash
git clone https://github.com/Shuril/mlx-KANs.git
cd mlx-KANs
pip install --no-build-isolation -e .
```

Optional standalone C shared library (`libmlx_kans.dylib`):

```bash
make
```

## Included KAN variants and modules

All layers inherit from `mlx.nn.Module` and support training via MLX autograd (`mlx.nn.value_and_grad`, `mlx.optimizers`) using custom Metal forward and VJP kernels.

| Category | Classes | Variant key (`KANLinear` / `KAN`) | Notes |
|---|---|---|---|
| B-Spline | `BSplineKANLayer` | `"bspline"` | Sparse Cox–de Boor ($G \ge 1$, $k \in [1, 15]$), `update_grid`, `extend_grid` |
| Gaussian RBF | `FastKANLayer` | `"fast"`, `"rbf"` | Fixed or learnable centers/scales, shared or per-input grid, optional LayerNorm |
| RSWAF | `FasterKANLayer` | `"faster"`, `"rswaf"` | $\mathrm{sech}^2((x - c) / h)$ basis |
| ReLU-KAN | `ReLUKANLayer` | `"relu"` | Compact-support squared-ReLU basis |
| Chebyshev | `ChebyKANLayer` | `"cheby1"`, `"cheby2"` | 1st kind $T_n(\tanh x)$ and 2nd kind $U_n(\tanh x)$ |
| Jacobi / Legendre / Gegenbauer | `JacobiKANLayer`, `LegendreKANLayer`, `GegenbauerKANLayer` | `"jacobi"`, `"legendre"`, `"gegenbauer"` | Three-term recurrence on $\tanh(x)$ ($\alpha, \beta > -1$) |
| Hermite | `HermiteKANLayer` | `"hermite_prob"`, `"hermite_phys"` | Unbounded domain, optional $1/\sqrt{n!}$ / $1/\sqrt{2^n n!}$ scaling |
| Laguerre | `LaguerreKANLayer` | `"laguerre"` | $L_n^{(\alpha)}(\mathrm{softplus}(x))$ with optional $e^{-z/2}$ damping |
| Bernstein | `BernsteinKANLayer` | `"bernstein"` | De Casteljau evaluation on $\sigma(x)$ |
| Fourier | `FourierKANLayer` | `"fourier"` | $\cos(kx), \sin(kx)$ for $k = 1 \dots G$ via angle-addition recurrence |
| Wavelet | `WavKANLayer` | `"wav"` | Learnable per-edge $(\mu, s)$ with `mexican_hat`, `morlet`, `dog`, `shannon` |
| Group-Rational (KAT) | `RationalActivation`, `GRKANLayer` | `"rational"`, `"kat"` | Safe Padé $P_g(x) / (1 + \lvert S_g(x) \rvert)$ |
| Multiplicative (KAN 2.0) | `MultKANLayer` | - | Additive and multiplicative nodes wrapping any `KANLinear` variant |
| Convolutions | `KANConv1d`, `KANConv2d` | - | NLC / NHWC Metal `im2col` and gather-based `col2im` VJP |
| Transformer & Recurrent | `KATFFN`, `KANAttention`, `KATBlock`, `KANGRUCell`, `KANGRU` | - | Sequence and attention blocks |
| Containers & LUT Inference | `KAN`, `BakedLUTKANLayer`, `BakedKAN` | - | Multi-layer wrapper and optional lookup-table baking (linear or Catmull-Rom cubic) |

## Usage

### Training and grid refinement

```python
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_kans import KAN

model = KAN([2, 8, 1], variant="bspline", grid_size=4, spline_order=3)
x = mx.random.uniform(-1.0, 1.0, shape=(256, 2))
y = mx.sin(3.14159 * x[:, 0:1]) + 0.5 * (x[:, 1:2] ** 2)

opt = optim.AdamW(learning_rate=2e-2)
loss_and_grad = nn.value_and_grad(
    model,
    lambda m, a, b: mx.mean((m(a) - b) ** 2) + 1e-4 * m.regularization_loss(),
)

for _ in range(150):
    loss, grads = loss_and_grad(model, x, y)
    opt.update(model, grads)
    mx.eval(model.parameters(), opt.state)

# Optional: increase B-spline grid resolution while preserving learned functions
model.extend_grid(new_grid_size=10, x=x)

# Optional: fit simple analytic expressions to a learned edge (in C)
fits = model.layers[0].suggest_symbolic(in_idx=0, out_idx=0, x_range=(-1.0, 1.0), top_k=3)
```

### Inference backends

- **Metal GPU (default, `backend="auto"`)**: Used for training and batched inference (`float32`, `float16`, `bfloat16`).
- **CPU / Accelerate (AMX + NEON, inference-only)**: Available via `layer.forward_amx(x)`, `model.forward_amx(x)`, or `backend="amx"`. Useful when small-batch GPU dispatch latency dominates.
- **Lookup-Table Baking (inference-only)**: `model.compile_for_inference(lut_size=256, calibration_x=x, interp="cubic", backend="metal" | "amx")` samples each additive edge onto a uniform 1D grid.

```python
# CPU / Accelerate inference
y_cpu = model.forward_amx(x)

# Baked LUT inference (Metal or NEON)
baked = model.compile_for_inference(lut_size=256, calibration_x=x, interp="linear")
y_baked = baked(x)
```

### C API

The native C header [include/mlx_kans.h](include/mlx_kans.h) exposes the B-spline grid and Cholesky routines, symbolic curve fitter, NEON edge-importance norms, CPU/Accelerate forward passes, and direct Objective-C Metal wrappers.

## Testing

```bash
pytest tests/
python3 examples/quickstart.py
```

## Limitations and notes

- **Platform**: Metal kernels require Apple Silicon macOS. The C extension builds on macOS with Metal and Accelerate frameworks; non-macOS platforms are not tested.
- **AMX / C backend**: `backend="amx"` and `forward_amx()` are inference-only (`float32`) and do not participate in MLX autograd. Use `backend="auto"` (Metal) for training.
- **Polynomial degrees**: Polynomial KAN layers support degrees `1..32`. Higher degrees (especially unnormalized Hermite or Laguerre) can still overflow numerically on large inputs.
- **Lookup-table baking**: `compile_for_inference()` / `bake_lut()` only approximates additive 1D edge layers within the calibrated `[x_min, x_max]` domain (values outside are clamped) and is not supported for `MultKANLayer`.
- **Symbolic fitting**: `suggest_symbolic()` performs a simple heuristic grid + pattern search over 16 built-in functions for quick inspection rather than full symbolic regression.

## Citing

If you use `mlx-KANs` in your work, you can cite it as:

```bibtex
@software{mlx_kans2026,
  title  = {mlx-KANs: Kolmogorov-Arnold Networks for Apple Silicon with MLX, Metal, and C},
  author = {Shuril},
  year   = {2026},
  url    = {https://github.com/Shuril/mlx-KANs}
}
```

Please also cite the original papers for the specific KAN architectures you use (listed below).

## Credits and references

This library implements architectures, formulations, and algorithms introduced by the following papers and projects:

- **KAN (B-Spline KAN)**: Z. Liu, Y. Wang, S. Vaidya, F. Ruehle, J. Halverson, M. Soljačić, T. Y. Hou, and M. Tegmark, *"KAN: Kolmogorov-Arnold Networks"*, [arXiv:2404.19756](https://arxiv.org/abs/2404.19756), 2024.
- **KAN 2.0 & MultKAN**: Z. Liu, P. Ma, Y. Wang, W. Matusik, and M. Tegmark, *"KAN 2.0: Kolmogorov-Arnold Networks Meet Science"*, [arXiv:2408.10205](https://arxiv.org/abs/2408.10205), 2024.
- **FastKAN (Gaussian RBF)**: Z. Li, *"Kolmogorov-Arnold Networks are Radial Basis Function Networks"*, [arXiv:2405.06721](https://arxiv.org/abs/2405.06721), 2024.
- **FasterKAN (RSWAF)**: A. Delis, *FasterKAN*, [github.com/AthanasiosDelis/faster-kan](https://github.com/AthanasiosDelis/faster-kan), 2024.
- **ReLU-KAN**: Q. Qiu, T. Zhu, H. Gong, L. Chen, and H. Ning, *"ReLU-KAN: New Kolmogorov-Arnold Networks that Only Need Matrix Addition, Dot Multiplication, and ReLU"*, [arXiv:2406.02075](https://arxiv.org/abs/2406.02075), 2024.
- **ChebyKAN**: Sidharth SS, Keerthana AR, Gokul R, and Anas KP, *"Chebyshev Polynomial-Based Kolmogorov-Arnold Networks: An Efficient Architecture for Nonlinear Function Approximation"*, [arXiv:2405.07200](https://arxiv.org/abs/2405.07200), 2024.
- **Jacobi / Orthogonal Polynomial KANs**: A. A. Aghaei, *"fKAN: Fractional Kolmogorov-Arnold Networks with Trainable Jacobi Basis Functions"*, [arXiv:2406.07456](https://arxiv.org/abs/2406.07456), 2024.
- **FourierKAN**: J. Xu et al., *"FourierKAN-GCF: Fourier Kolmogorov-Arnold Network — An Effective and Efficient Feature Transformation for Graph Collaborative Filtering"*, [arXiv:2406.01034](https://arxiv.org/abs/2406.01034), 2024.
- **Wav-KAN**: Z. Bozorgasl and H. Chen, *"Wav-KAN: Wavelet Kolmogorov-Arnold Networks"*, [arXiv:2405.12832](https://arxiv.org/abs/2405.12832), 2024.
- **Kolmogorov-Arnold Transformer (KAT / GR-KAN)**: X. Yang and X. Wang, *"Kolmogorov-Arnold Transformer"*, ICLR 2025, [arXiv:2409.10594](https://arxiv.org/abs/2409.10594).
- **Convolutional KAN**: A. D. Bodner, A. S. Tepsich, J. N. Spolski, and S. Pourteau, *"Convolutional Kolmogorov-Arnold Networks"*, [arXiv:2406.13155](https://arxiv.org/abs/2406.13155), 2024.
- **efficient-kan**: Blealtan, *efficient-kan*, [github.com/Blealtan/efficient-kan](https://github.com/Blealtan/efficient-kan), 2024.
- **MLX**: Apple Machine Learning Research, *MLX: An array framework for Apple silicon*, [github.com/ml-explore/mlx](https://github.com/ml-explore/mlx).
- **B-Spline Algorithms**: L. Piegl and W. Tiller, *The NURBS Book* (2nd ed.), Springer, 1997 (Cox–de Boor span and derivative evaluation).

## License

MIT (see [LICENSE](LICENSE)).
