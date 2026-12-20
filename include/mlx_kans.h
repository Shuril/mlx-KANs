#ifndef MLX_KANS_H
#define MLX_KANS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes */
typedef enum {
    MLX_KANS_OK = 0,
    MLX_KANS_ERR_INVALID_ARG = -1,
    MLX_KANS_ERR_ALLOC = -2,
    MLX_KANS_ERR_SINGULAR = -3,
    MLX_KANS_ERR_METAL_UNAVAILABLE = -4,
    MLX_KANS_ERR_METAL_COMPILE = -5,
    MLX_KANS_ERR_METAL_EXEC = -6,
} mlx_kans_status_t;

/* Base activation codes (shared between C, Metal, and Python) */
typedef enum {
    MLX_KANS_ACT_NONE = 0,
    MLX_KANS_ACT_SILU = 1,
    MLX_KANS_ACT_GELU = 2,
    MLX_KANS_ACT_TANH = 3,
    MLX_KANS_ACT_RELU = 4,
    MLX_KANS_ACT_IDENTITY = 5,
} mlx_kans_activation_t;

/* Symbolic regression result */
typedef struct {
    int func_id;         /* index into symbolic library */
    char name[32];       /* human-readable function name */
    double a;            /* y ~= a * f(b * x + c) + d */
    double b;
    double c;
    double d;
    double r2;           /* coefficient of determination R^2 */
    double mse;          /* mean squared error */
} mlx_kans_symbolic_fit_t;

/* 1. B-Spline Math, Adaptive Grid & Cholesky Ridge Least Squares (C + NEON) */

/**
 * Validate B-spline knot grid [D_in, G + 2*k + 1]:
 * all knots finite, non-decreasing per feature, and non-degenerate active domain t[G+k] > t[k].
 */
mlx_kans_status_t mlx_kans_validate_bspline_grid(
    const float* grid,
    int32_t D_in,
    int32_t G,
    int32_t k
);

/**
 * Evaluate full B-spline basis matrix B(x) on CPU (ARM64 NEON accelerated).
 *
 * @param x        Input samples [B, D_in], row-major float32
 * @param grid     Knot grid [D_in, G + 2*k + 1], row-major float32
 * @param out      Output basis [B, D_in, G + k], row-major float32
 * @param B        Batch size
 * @param D_in     Input feature count
 * @param G        Grid intervals
 * @param k        Spline degree (1..15, fast path for 1, 2, 3)
 */
mlx_kans_status_t mlx_kans_bspline_basis_cpu(
    const float* x,
    const float* grid,
    float* out,
    int32_t B,
    int32_t D_in,
    int32_t G,
    int32_t k
);

/**
 * Compute adaptive B-spline knot grid blending uniform & sample quantiles.
 *
 * @param x         Input activations [B, D_in], float32
 * @param out_grid  Output knot grid [D_in, G + 2*k + 1], float32
 * @param B         Number of samples
 * @param D_in      Input dimension
 * @param G         Number of grid intervals
 * @param k         Spline degree
 * @param grid_eps  Blend factor: 1.0 = pure uniform, 0.0 = pure quantile
 * @param margin    Boundary extension margin (e.g., 0.01)
 */
mlx_kans_status_t mlx_kans_compute_adaptive_grid(
    const float* x,
    float* out_grid,
    int32_t B,
    int32_t D_in,
    int32_t G,
    int32_t k,
    float grid_eps,
    float margin
);

/**
 * Solve ridge-regularized least-squares spline refitting for all inputs:
 * Given samples x [B, D_in], target spline outputs y_spline [B, D_in, D_out],
 * and new knot grid [D_in, G_new + 2*k + 1], find new coefficients
 * coef [D_out, D_in, G_new + k] minimizing ||B_new * c - y||^2 + lambda * ||c||^2
 * using Cholesky factorization (Accelerate / LAPACK or built-in fp64 Cholesky).
 */
mlx_kans_status_t mlx_kans_fit_bspline_coeffs(
    const float* x,
    const float* y_spline,
    const float* new_grid,
    float* out_coef,
    int32_t B,
    int32_t D_in,
    int32_t D_out,
    int32_t G_new,
    int32_t k,
    float ridge_lambda
);

/* 2. Symbolic Regression & Pruning Utilities (C) */

/**
 * Fit the best symbolic univariate function y ~= a * f(b*x + c) + d
 * from the built-in library of 16 analytic functions.
 */
mlx_kans_status_t mlx_kans_fit_symbolic_1d(
    const float* x,
    const float* y,
    int32_t n,
    int32_t top_k,
    mlx_kans_symbolic_fit_t* out_fits,
    int32_t* out_count
);

/**
 * Compute per-edge L1/L2 importance norms [D_out, D_in] from sampled edge outputs
 * y_edges [B, D_out, D_in] using ARM64 NEON.
 */
mlx_kans_status_t mlx_kans_edge_importance(
    const float* y_edges,
    float* out_l1,
    float* out_l2,
    int32_t B,
    int32_t D_out,
    int32_t D_in
);

/* 3. Universal LUT Baker & Fast CPU Reference (C + NEON) */

/**
 * Compute piecewise-linear interpolation error (max abs error, RMS error)
 * for baked LUTs against fine reference samples.
 */
mlx_kans_status_t mlx_kans_lut_eval_cpu(
    const float* x,
    const float* lut,
    const float* bias,
    float* y,
    int32_t B,
    int32_t D_in,
    int32_t D_out,
    int32_t lut_size,
    float x_min,
    float x_max
);

/* 4. Direct Native Metal GPU Runtime (Objective-C + Metal API)
 *
 * NOTE ON WEIGHT LAYOUTS:
 * Direct C / Metal functions (`mlx_kans_lut_eval_cpu`, `mlx_kans_metal_bspline_forward`,
 * `mlx_kans_metal_lut_forward`, `mlx_kans_metal_cheby_forward`) use output-major layouts:
 *   w_spl/lut/coef: [D_out, D_in, K], w_base: [D_out, D_in].
 * AMX / MLX layer functions (`mlx_kans_amx_*_forward`) use input-major layouts:
 *   w_spl/lut/w_poly: [D_in, K, D_out], w_base: [D_in, D_out].
 */

typedef struct {
    char device_name[128];
    uint64_t recommended_max_working_set_bytes;
    uint64_t max_buffer_length;
    uint32_t max_threads_per_threadgroup;
    uint32_t has_unified_memory;
    uint32_t simd_width;
} mlx_kans_metal_device_info_t;

/**
 * Initialize the standalone Metal runtime.
 * @param metal_dir Reserved and ignored (standalone Metal kernels are embedded); kept for ABI compatibility.
 */
mlx_kans_status_t mlx_kans_metal_init(const char* metal_dir);

/** Query active Apple Silicon Metal GPU properties. */
mlx_kans_status_t mlx_kans_metal_get_device_info(mlx_kans_metal_device_info_t* out_info);

/** Compile and cache a Metal kernel from source string. */
mlx_kans_status_t mlx_kans_metal_compile_source(
    const char* lib_key,
    const char* source_code,
    char* err_buf,
    size_t err_buf_size
);

/**
 * Execute direct Metal B-spline KAN forward pass (unified memory zero-copy).
 * x:      [B, D_in]
 * grid:   [D_in, G + 2*k + 1]
 * w_spl:  [D_out, D_in, G + k]
 * w_base: [D_out, D_in] (optional, NULL if base_act == NONE)
 * bias:   [D_out]       (optional, NULL if no bias)
 * y:      [B, D_out]
 */
mlx_kans_status_t mlx_kans_metal_bspline_forward(
    const float* x,
    const float* grid,
    const float* w_spl,
    const float* w_base,
    const float* bias,
    float* y,
    int32_t B,
    int32_t D_in,
    int32_t D_out,
    int32_t G,
    int32_t k,
    int32_t base_act
);

/**
 * Execute direct Metal Baked-LUT KAN forward pass (unified memory).
 * x:    [B, D_in]
 * lut:  [D_out, D_in, lut_size]
 * bias: [D_out] (optional)
 * y:    [B, D_out]
 */
mlx_kans_status_t mlx_kans_metal_lut_forward(
    const float* x,
    const float* lut,
    const float* bias,
    float* y,
    int32_t B,
    int32_t D_in,
    int32_t D_out,
    int32_t lut_size,
    float x_min,
    float x_max
);

/**
 * Execute direct Metal Chebyshev KAN forward pass (unified memory).
 * x:      [B, D_in]
 * coef:   [D_out, D_in, degree + 1]
 * bias:   [D_out] (optional)
 * y:      [B, D_out]
 */
mlx_kans_status_t mlx_kans_metal_cheby_forward(
    const float* x,
    const float* coef,
    const float* bias,
    float* y,
    int32_t B,
    int32_t D_in,
    int32_t D_out,
    int32_t degree,
    int32_t kind
);

/* 5. Apple Silicon AMX + ARM64 NEON Engine (Accelerate cblas_sgemm + NEON)
 * All weights use mlx_kans's canonical coalesced layout: [D_in, K, D_out]
 * and w_base [D_in, D_out] for zero-transpose sharing with Metal GPU. */

/** B-Spline KAN forward via NEON sparse Cox-de Boor + Apple AMX cblas_sgemm. */
mlx_kans_status_t mlx_kans_amx_bspline_forward(
    const float* x,
    const float* grid,
    const float* w_spl,
    const float* w_base,
    const float* bias,
    float* y,
    int32_t B,
    int32_t D_in,
    int32_t D_out,
    int32_t G,
    int32_t k,
    int32_t base_act
);

/** FastKAN (mode=0 Gaussian RBF) / FasterKAN (mode=1 RSWAF sech^2) via AMX. */
mlx_kans_status_t mlx_kans_amx_rbf_forward(
    const float* x,
    const float* centers,
    const float* inv_scale,
    const float* w_rbf,
    const float* w_base,
    const float* bias,
    float* y,
    int32_t B,
    int32_t D_in,
    int32_t D_out,
    int32_t G,
    int32_t mode,
    int32_t per_input_grid,
    int32_t base_act
);

/** Sparse compact-support ReLU-KAN forward via NEON + Apple AMX cblas_sgemm. */
mlx_kans_status_t mlx_kans_amx_relukan_forward(
    const float* x,
    const float* w_relu,
    const float* w_base,
    const float* bias,
    float* y,
    int32_t B,
    int32_t D_in,
    int32_t D_out,
    int32_t G,
    int32_t k,
    float x_min,
    float x_max,
    int32_t base_act
);

/** Unified Orthogonal/Classical Polynomial KAN forward via 3-reg streaming + AMX.
 * poly_type: 0=cheby1, 1=cheby2, 2=jacobi, 3=hermite_prob, 4=hermite_phys,
 *            5=laguerre, 6=bernstein, 7=gegenbauer. */
mlx_kans_status_t mlx_kans_amx_poly_forward(
    const float* x,
    const float* w_poly,
    const float* w_base,
    const float* bias,
    float* y,
    int32_t B,
    int32_t D_in,
    int32_t D_out,
    int32_t degree,
    int32_t poly_type,
    float alpha,
    float beta,
    int32_t normalize,
    int32_t base_act
);

/** FourierKAN forward via single-sincos recurrence + Apple AMX cblas_sgemm. */
mlx_kans_status_t mlx_kans_amx_fourier_forward(
    const float* x,
    const float* w_fourier,
    const float* w_base,
    const float* bias,
    float* y,
    int32_t B,
    int32_t D_in,
    int32_t D_out,
    int32_t G,
    int32_t base_act
);

/** Safe Pade Rational Group-KAN (KAT / GRKAN) forward via Horner + AMX. */
mlx_kans_status_t mlx_kans_amx_rational_forward(
    const float* x,
    const float* a,
    const float* b,
    const float* weight,
    const float* bias,
    float* y,
    int32_t B,
    int32_t D_in,
    int32_t D_out,
    int32_t num_groups,
    int32_t m_deg,
    int32_t n_deg
);

/** Universal Baked-LUT KAN forward via ARM64 NEON 4-wide vectorized lookup.
 * lut layout: [D_in, lut_size, D_out] (same canonical layout as Metal).
 * interp: 0 = piecewise-linear, 1 = Catmull-Rom cubic. */
mlx_kans_status_t mlx_kans_amx_lut_forward(
    const float* x,
    const float* lut,
    const float* bias,
    float* y,
    int32_t B,
    int32_t D_in,
    int32_t D_out,
    int32_t lut_size,
    float x_min,
    float x_max,
    int32_t interp
);

/** Wavelet KAN forward on CPU (Accelerate AMX for base branch + scalar/NEON wavelets).
 * wavelet: 0=mexican_hat, 1=morlet, 2=dog, 3=shannon. */
mlx_kans_status_t mlx_kans_amx_wav_forward(
    const float* x,
    const float* w_wav,
    const float* mu,
    const float* scale,
    const float* w_base,
    const float* bias,
    float* y,
    int32_t B,
    int32_t D_in,
    int32_t D_out,
    int32_t wavelet,
    int32_t base_act
);

#ifdef __cplusplus
}
#endif

#endif /* MLX_KANS_H */
