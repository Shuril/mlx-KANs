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

`mlx-KANs` is an MLX [@hannun2023mlx] package for Kolmogorov--Arnold Networks (KANs) [@liu2024kan] on Apple Silicon. Written in Python and Metal, with a C11 component, it supports fourteen different KAN basis functions, all through a common `mlx.nn.Module` interface. These include B-splines (the original Cox--de Boor kind), RBFs (Gaussian, as in FastKAN [@li2024fastkan]), RSWAF (Reflectional Switch Activation Function, used in FasterKAN [@delis2024fasterkan]), and ReLU-KAN [@qiu2024relukan]; seven kinds of polynomials --- Chebyshev (ChebyKAN [@sidharth2024chebykan]), Jacobi (fKAN [@aghaei2024fkan]), Legendre, Gegenbauer, Hermite, generalized Laguerre and Bernstein --- Fourier (FourierKAN [@xu2024fourierkan]) and four wavelet (WavKAN [@bozorgasl2024wavkan]) bases, as well as group-rational Padé (KAT [@yang2025kat]) activations. `MultKANLayer` [@liu2024kan2], 1D and 2D KAN convolutions (`KANConv1d`, `KANConv2d`) [@bodner2024convkan], a KAN attention block (`KANAttention`), `KATBlock` [@yang2025kat], and `KANGRU` complete the package. There are 39 GPU kernels (in ten `.metal` source files) implementing KANs on GPU, with analytic derivatives; they are used via MLX's GPU interface. An additional CPU path (C11/Objective-C, using Apple's AMX Accelerate library and ARM64 NEON) is also provided. Additive KAN layers can be converted to `BakedLUT` layers for very fast $O(1)$ evaluation (by GPU or CPU).

# Statement of need

KANs [@kolmogorov1957representation; @arnold1957functions] replace the traditional fixed activations at the nodes of an MLP with trainable single-variable functions on the edges. For certain types of problem --- such as approximating some function given by science --- this may lead to more accurate results with smaller networks [@liu2024kan; @liu2024kan2]. The functions for each KAN edge can also be replaced by explicit formulas. Most KAN software is implemented in PyTorch (for NVIDIA's CUDA GPUs), and the B-spline-based KANs suffer from particularly slow performance on Apple GPUs via PyTorch's Metal implementation (MPS). For example, an `efficient-kan` B-spline KAN layer of size $256\times 256$ takes 4.45 ms for a forward pass (batch=128, `fp32`) on a base Apple M1, and 5.34 ms including a backward pass; by contrast, PyTorch on the CPU of the same computer does it in 3.53 ms and 4.13 ms respectively.

# State of the field

The original `pykan` implementation [@liu2024kan] uses B-splines and can extend the splines adaptively, and find symbolic expressions for them. `efficient-kan` [@blealtan2024efficientkan] implements B-spline KANs more compactly. Other PyTorch KANs have been described that use other bases: Gaussian RBFs [@li2024fastkan], RSWAF [@delis2024fasterkan], Chebyshev [@sidharth2024chebykan], wavelets [@bozorgasl2024wavkan], ReLU-based splines [@qiu2024relukan], Jacobi polynomials [@aghaei2024fkan], Fourier [@xu2024fourierkan], as well as KAN convolutions [@bodner2024convkan] and KAT-transformers [@yang2025kat]. Some have been brought together in `KANLib` [@hoever2024kanlib]. For Apple Silicon, `mlx-kan` [@guelmez2024mlxkan] provides B-spline KANs for MLX, but without the optimizations, alternatives and features of `mlx-KANs`.

# Software design

All KAN computations in `mlx-KANs` run on Apple Silicon's unified memory without copying between CPU and GPU. Python code in `src/mlx_kans/` defines KAN layers via a common base class. The choice of basis function is specified by a string, and layers are compiled and differentiated using MLX. GPU kernels (and their derivatives) are found in `src/mlx_kans/metal/`. B-spline kernels follow the standard way of finding and evaluating them [@piegl1997nurbs], with fast special cases. In `WavKAN`, instead of materializing all the wavelet activations in a 3D tensor and then summing them, each thread computes the wavelet activations in registers and accumulates the channel sum. This reduces memory usage from 450.6 MB to 4.85 MB and time from 33.43 ms to 1.61 ms (Apple M1).

The C11 code (with Objective-C wrapper) in `csrc/` is used to update/extend spline KAN grids (solving L2-regularized least-squares systems in `float64` via Cholesky factorization) and to find symbolic representations, and also to run KANs on the CPU. For small batches (up to 128) and widths of 128 and 256, the CPU (using AMX) is actually faster by a factor of 2.24--15.85.

Non-Python programs can use `mlx-KANs` via `libmlx_kans.dylib`. `BakedLUT` KAN layers allow fast inference by replacing the KAN edge functions with $L$-point lookup tables.

`mlx-KANs` includes 584 tests to check for correctness and good behavior.

# Research impact statement

Timings were obtained by running `paper/run_experiments.py` on an Apple M1. The $256\times 256$ B-spline KAN layer described above takes 1.03 ms to compute (versus 4.45 ms with PyTorch MPS, 1.98 ms using just MLX), and 1.83 ms for forward+backward. `BSplineKAN` models with `extend_grid` were trained on three scientific regression problems (including Feynman I.15.3x and I.29.16 [@udrescu2020feynman]), outperforming (by 2.0--3.4$\times$, with 2.7--3.4$\times$ fewer parameters) SiLU MLPs in test RMSE (345--457 parameters vs 1,185--1,217) in 0.31--0.36 s vs 0.31 s.

# AI usage disclosure

AI tools were used to help with some writing and formatting, and to generate some boilerplate tests, but all of the mathematical and programming content was written and verified by the author.

# References
