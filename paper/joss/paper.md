---
title: 'mlx-KANs: A Metal- and Accelerate-Backed Library for Kolmogorov--Arnold Networks on Apple Silicon'
tags:
  - Python
  - Metal
  - C
  - MLX
  - Apple Silicon
  - Kolmogorov-Arnold Networks
  - scientific machine learning
authors:
  - name: Alexander Alferov
    orcid: 0009-0007-5597-8304
    affiliation: 1
affiliations:
  - name: Independent Researcher, Saint Petersburg, Russia
    index: 1
date: 16 December 2026
bibliography: paper.bib
---

# Summary

`mlx-KANs` is an open-source Python, Metal, and C99 library for training and deploying Kolmogorov--Arnold Networks (KANs) [@liu2024kan] on Apple Silicon Macs through Apple's MLX framework [@hannun2023mlx]. It puts 14 KAN basis families under one `mlx.nn.Module` interface. Supported bases include Cox--de Boor B-splines, Gaussian RBFs [@li2024fastkan], reflectional switch activations (RSWAF) [@delis2024fasterkan], and ReLU-KAN [@qiu2024relukan]. The library also covers seven polynomial bases (Chebyshev [@sidharth2024chebykan], Jacobi [@aghaei2024fkan], Legendre, Gegenbauer, Hermite, generalized Laguerre, and Bernstein), Fourier harmonics [@xu2024fourierkan], four wavelets [@bozorgasl2024wavkan], and group-rational Padé activations [@yang2025kat]. Composite blocks include `MultKANLayer` [@liu2024kan2], `KANConv1d`/`KANConv2d` [@bodner2024convkan], `KANAttention`, `KATBlock` [@yang2025kat], and `KANGRU`. For execution, `mlx-KANs` uses 39 custom Metal kernels across ten `.metal` files with analytical vector--Jacobian products (VJPs), plus a native C99/Objective-C extension backed by ARM64 NEON and Apple Accelerate (AMX). Any trained additive layer can also be compiled into an $O(1)$ lookup table (`BakedLUT`) for GPU or CPU inference.

# Statement of need

Inspired by the Kolmogorov--Arnold representation theorem [@kolmogorov1957representation; @arnold1957functions], KANs replace fixed node activations with learnable univariate functions on each edge. On scientific function-approximation tasks, this structure often lowers test error with fewer parameters and allows symbolic formula recovery [@liu2024kan; @liu2024kan2]. Most KAN packages target PyTorch and NVIDIA CUDA, while PyTorch's Metal Performance Shaders (MPS) backend handles recursive spline loops poorly on Apple Silicon. On an Apple M1, a $256 \times 256$ B-spline layer (`efficient-kan` formulation, batch size 128, `fp32`) takes 4.45 ms forward and 5.34 ms forward+backward on PyTorch MPS. Both timings are slower than PyTorch CPU on the same machine (3.53 ms and 4.13 ms). Researchers prototyping scientific ML models on macOS need native Metal kernels for training, double-precision grid refinement, symbolic edge fitting, and fast CPU execution when batch sizes are small.

# State of the field

The reference `pykan` package [@liu2024kan] introduced B-spline KANs, adaptive grid extension, and symbolic regression in PyTorch. Later, `efficient-kan` [@blealtan2024efficientkan] recast spline evaluation as batched matrix multiplications. Separate PyTorch repositories then explored alternative edge bases: Gaussian RBFs (`fast-kan`) [@li2024fastkan], RSWAF (`faster-kan`) [@delis2024fasterkan], Chebyshev polynomials [@sidharth2024chebykan], wavelets [@bozorgasl2024wavkan], and piecewise-quadratic ReLU bases [@qiu2024relukan]. Other PyTorch projects added Jacobi polynomials [@aghaei2024fkan], Fourier series [@xu2024fourierkan], convolutional KANs [@bodner2024convkan], and group-rational Transformers [@yang2025kat]. `KANLib` [@hoever2024kanlib] grouped several PyTorch spline and RBF variants into a modular library. On Apple Silicon, `mlx-kan` [@guelmez2024mlxkan] ported B-spline layers to MLX using standard array operations; it does not include custom Metal kernels, alternative basis families, CPU/AMX inference, or LUT compilation. `mlx-KANs` brings fused Metal kernels for 14 basis families, native C99/Accelerate routines, and compiled inference tables into one MLX package.

# Software design

`mlx-KANs` consists of four components that share Apple Silicon's unified memory.

At the Python/MLX layer (`src/mlx_kans/`), every edge layer inherits from `KANLayerBase(mlx.nn.Module)` and works with `mlx.nn.value_and_grad` and `mx.compile`. Passing a `variant` string switches basis families inside `KANLinear`, `KAN`, and composite blocks (`MultKANLayer`, `KANConv1d`/`2d`, `KATBlock`, `KANGRU`).

Below Python, ten `.metal` files in `src/mlx_kans/metal/` define 39 Metal kernels that compile and cache on demand via `mx.fast.metal_kernel` with analytical `.vjp` rules. B-spline kernels implement the sparse span-finding recurrence of @piegl1997nurbs with unrolled register paths for orders $k \in \{1, 2, 3\}$. `WavKAN` kernels fuse wavelet evaluation and channel reduction in registers so the $(B, D_{\text{out}}, D_{\text{in}})$ tensor is never materialized. On Apple M1, this fusion cuts forward+backward peak memory from 450.6 MB to 4.85 MB ($92.9\times$). Step latency drops from 33.43 ms to 1.61 ms ($20.8\times$).

The native C99/Objective-C extension (`csrc/`) handles double-precision (`float64`) ridge-regularized Cholesky least squares for `update_grid` and `extend_grid`, plus symbolic regression over 16 elementary functions. It also implements small-batch CPU inference (`forward_amx`) using ARM64 NEON and Apple Accelerate `cblas_sgemm` (AMX). On Apple M1, `forward_amx` runs $2.24\times$ to $15.85\times$ faster than Metal GPU for layer widths 128 and 256 at batch sizes $B \le 128$ because it avoids Metal command-buffer dispatch overhead. Projects that embed KAN inference outside Python can link against the standalone shared library (`libmlx_kans.dylib`) and C header (`include/mlx_kans.h`). For deployment, `BakedLUTKANLayer` samples any trained additive layer onto an $L$-point table per edge and evaluates it in $O(1)$ time with linear or Catmull--Rom cubic interpolation in `fp32` or `fp16`.

Numerical accuracy, analytical VJPs against finite differences, C buffer validation, and boundary cases are checked by 562 automated `pytest` and `Hypothesis` tests.

# Research impact statement

On an Apple M1, `mlx-KANs` runs a $256 \times 256$ `BSplineKAN` layer $4.34\times$ faster than PyTorch MPS on forward passes (1.03 ms vs. 4.45 ms) and $2.93\times$ faster on training steps (1.83 ms vs. 5.34 ms). Forward passes are also $1.93\times$ faster than naive pure-MLX code (1.98 ms). We tested end-to-end training on three scientific regression tasks, including Feynman I.15.3x (relativistic velocity addition) and Feynman I.29.16 (3D wave interference) [@udrescu2020feynman]. On all three tasks, `BSplineKAN` with `extend_grid` reached $2.0\times$ to $3.4\times$ lower test RMSE than a SiLU MLP while using $2.7\times$ to $3.4\times$ fewer parameters (345--457 vs. 1,185--1,217). Wall-clock training times stayed comparable (0.31--0.36 s vs. 0.31 s). All benchmarks can be reproduced with `paper/run_experiments.py`.

# AI usage disclosure

Generative AI tools were used during development to edit documentation, draft unit tests, and format LaTeX and Markdown manuscripts. All mathematical derivations, Metal and C implementations, benchmark runs, and test results were reviewed and verified by the author.

# References
