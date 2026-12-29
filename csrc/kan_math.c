#include "mlx_kans.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define MLX_KANS_USE_NEON 1
#else
#define MLX_KANS_USE_NEON 0
#endif

#if defined(__APPLE__)
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#define MLX_KANS_HAS_ACCELERATE_LAPACK 1
#else
#define MLX_KANS_HAS_ACCELERATE_LAPACK 0
#endif

static int cmp_float_asc(const void* a, const void* b) {
    float fa = *(const float*)a;
    float fb = *(const float*)b;
    int na = isnan(fa);
    int nb = isnan(fb);
    if (na != nb) return na - nb;
    if (na) return 0;
    return (fa > fb) - (fa < fb);
}

/* Find knot span s in [k, G + k - 1] such that grid[s] <= x < grid[s+1] */
static inline int32_t find_knot_span(const float* t, int32_t G, int32_t k, float x) {
    int32_t lo = k;
    int32_t hi = G + k - 1;
    if (x <= t[lo]) {
        while (lo < hi && t[lo] == t[lo + 1]) lo++;
        return lo;
    }
    if (x >= t[hi + 1]) {
        while (hi > lo && t[hi] == t[hi + 1]) hi--;
        return hi;
    }
    while (lo < hi) {
        int32_t mid = lo + ((hi - lo + 1) >> 1);
        if (x < t[mid]) {
            hi = mid - 1;
        } else {
            lo = mid;
        }
    }
    return lo;
}

static inline void bspline_span_weights(float x, float t_lo, float t_hi, float* wr, float* wl) {
    float m = fmaxf(fabsf(x), fmaxf(fabsf(t_lo), fabsf(t_hi)));
    if (m < 1.0f) {
        const float S = 1.8446744073709552e19f; /* 2^64 exact power of 2 */
        x *= S;
        t_lo *= S;
        t_hi *= S;
    }
    float l = x - t_lo;
    float r = t_hi - x;
    float d = l + r;
    if (isinf(d) || isinf(l) || isinf(r)) {
        l = 0.25f * x - 0.25f * t_lo;
        r = 0.25f * t_hi - 0.25f * x;
        d = l + r;
    }
    if (fabsf(d) > FLT_MIN) {
        *wr = r / d;
        *wl = l / d;
    } else {
        *wr = 0.0f;
        *wl = 0.0f;
    }
}

/* Compute only the k+1 non-zero B-spline basis values N[0..k] at x for span s.
 * Implements Piegl & Tiller Algorithm A2.2 (Numerically stable Cox-de Boor). */
static inline void bspline_nonzero_basis(
    const float* t,
    int32_t s,
    int32_t k,
    float x,
    float* N
) {
    N[0] = 1.0f;
    for (int32_t j = 1; j <= k; ++j) {
        float saved = 0.0f;
        for (int32_t r = 0; r < j; ++r) {
            float nr = N[r];
            float wr, wl;
            bspline_span_weights(x, t[s + 1 - j + r], t[s + r + 1], &wr, &wl);
            N[r] = saved + nr * wr;
            saved = nr * wl;
        }
        N[j] = saved;
    }
}

mlx_kans_status_t mlx_kans_validate_bspline_grid(
    const float* grid,
    int32_t D_in,
    int32_t G,
    int32_t k
) {
    if (!grid || D_in <= 0 || G <= 0 || k < 1 || k > 15 || G > INT32_MAX - 2 * k - 1) {
        return MLX_KANS_ERR_INVALID_ARG;
    }
    const int32_t grid_stride = G + 2 * k + 1;
    for (int32_t d = 0; d < D_in; ++d) {
        const float* t = grid + (size_t)d * (size_t)grid_stride;
        for (int32_t j = 0; j < grid_stride; ++j) {
            if (!isfinite(t[j]) || (j > 0 && t[j] < t[j - 1])) {
                return MLX_KANS_ERR_INVALID_ARG;
            }
        }
        if (!(t[G + k] > t[k])) {
            return MLX_KANS_ERR_INVALID_ARG;
        }
    }
    return MLX_KANS_OK;
}

mlx_kans_status_t mlx_kans_bspline_basis_cpu(
    const float* x,
    const float* grid,
    float* out,
    int32_t B,
    int32_t D_in,
    int32_t G,
    int32_t k
) {
    if (!x || !grid || !out || B <= 0 || D_in <= 0 || G <= 0 || k < 1 || k > 15 ||
        G > INT32_MAX - 2 * k - 1) {
        return MLX_KANS_ERR_INVALID_ARG;
    }
    mlx_kans_status_t gst = mlx_kans_validate_bspline_grid(grid, D_in, G, k);
    if (gst != MLX_KANS_OK) {
        return gst;
    }
    const int32_t K = G + k;
    const int32_t grid_stride = G + 2 * k + 1;
    if ((size_t)B > (SIZE_MAX / sizeof(float)) / (size_t)D_in ||
        (size_t)B * (size_t)D_in > (SIZE_MAX / sizeof(float)) / (size_t)K) {
        return MLX_KANS_ERR_ALLOC;
    }
    memset(out, 0, (size_t)B * (size_t)D_in * (size_t)K * sizeof(float));

    float N[16];
    for (int32_t b = 0; b < B; ++b) {
        const float* xb = x + (size_t)b * D_in;
        float* ob = out + (size_t)b * D_in * K;
        for (int32_t d = 0; d < D_in; ++d) {
            const float* t = grid + (size_t)d * grid_stride;
            float xv = xb[d];
            float* od = ob + (size_t)d * K;
            if (isnan(xv)) {
                for (int32_t c = 0; c < K; ++c) od[c] = xv;
                continue;
            }
            /* Zero outside [t[k], t[G+k]] */
            if (!(xv >= t[k] && xv <= t[G + k])) {
                continue;
            }
            int32_t s = find_knot_span(t, G, k, xv);
            bspline_nonzero_basis(t, s, k, xv, N);
            int32_t base = s - k;
            for (int32_t j = 0; j <= k; ++j) {
                int32_t idx = base + j;
                if (idx >= 0 && idx < K) {
                    od[idx] = N[j];
                }
            }
        }
    }
    return MLX_KANS_OK;
}

mlx_kans_status_t mlx_kans_compute_adaptive_grid(
    const float* x,
    float* out_grid,
    int32_t B,
    int32_t D_in,
    int32_t G,
    int32_t k,
    float grid_eps,
    float margin
) {
    if (!x || !out_grid || B <= 0 || D_in <= 0 || G <= 0 || k < 1 || k > 15 ||
        G > INT32_MAX - 2 * k - 1 || !isfinite(grid_eps) || !isfinite(margin) ||
        grid_eps < 0.0f || grid_eps > 1.0f || margin < 0.0f) {
        return MLX_KANS_ERR_INVALID_ARG;
    }

    float* col = (float*)malloc((size_t)B * sizeof(float));
    float* interior = (float*)malloc((size_t)(G + 1) * sizeof(float));
    if (!col || !interior) {
        free(col);
        free(interior);
        return MLX_KANS_ERR_ALLOC;
    }

    const int32_t grid_len = G + 2 * k + 1;

    for (int32_t d = 0; d < D_in; ++d) {
        int32_t valid_n = 0;
        for (int32_t b = 0; b < B; ++b) {
            float v = x[(size_t)b * D_in + d];
            if (isfinite(v)) {
                col[valid_n++] = v;
            }
        }

        if (valid_n == 0) {
            for (int32_t g = 0; g <= G; ++g) {
                double u = (double)g / (double)G;
                interior[g] = (float)(-1.0 + 2.0 * u);
            }
            interior[0] = -1.0f;
            interior[G] = 1.0f;
            for (int32_t g = 1; g <= G; ++g) {
                if (!(interior[g] > interior[g - 1])) {
                    interior[g] = nextafterf(interior[g - 1], INFINITY);
                }
            }
        } else {
            qsort(col, (size_t)valid_n, sizeof(float), cmp_float_asc);

            float xmin = col[0] - margin;
            float xmax = col[valid_n - 1] + margin;
            int use_uniform = 0;
            if (!isfinite(xmin) || !isfinite(xmax) || !isfinite(xmax - xmin)) {
                xmin = -1.0f;
                xmax = 1.0f;
                use_uniform = 1;
            } else {
                double d_end_s = fmax(fabs((double)xmin), fabs((double)xmax));
                double d_min_span = fmax((double)FLT_MIN * (double)G, 2.0 * (double)FLT_EPSILON * (double)G * d_end_s);
                double data_span = (double)col[valid_n - 1] - (double)col[0];
                if (data_span < d_min_span) {
                    /* Constant or near-constant data: quantiles are degenerate, use uniform grid */
                    use_uniform = 1;
                }
                double cur_span = (double)xmax - (double)xmin;
                if (cur_span < d_min_span) {
                    double d_mid = 0.5 * ((double)xmin + (double)xmax);
                    double d_half = (cur_span > 0.0)
                        ? (0.5 * d_min_span)
                        : fmax(fmax(1.0, 1e-4 * fabs(d_mid)), 0.5 * d_min_span);
                    float new_lo = (float)(d_mid - d_half);
                    float new_hi = (float)(d_mid + d_half);
                    if (!isfinite(d_half) || !isfinite(new_lo) || !isfinite(new_hi) ||
                        !isfinite(new_hi - new_lo) || !(new_hi > new_lo)) {
                        xmin = -1.0f;
                        xmax = 1.0f;
                    } else {
                        xmin = new_lo;
                        xmax = new_hi;
                    }
                    use_uniform = 1;
                }
            }

            double d_xmin = (double)xmin;
            double d_xmax = (double)xmax;
            double d_span = d_xmax - d_xmin;
            for (int32_t g = 0; g <= G; ++g) {
                float u_val = (float)(d_xmin + ((double)g / (double)G) * d_span);
                if (use_uniform) {
                    interior[g] = u_val;
                } else {
                    float pos = ((float)g / (float)G) * (float)(valid_n - 1);
                    int32_t i0 = (int32_t)floorf(pos);
                    if (i0 < 0) i0 = 0;
                    if (i0 >= valid_n) i0 = valid_n - 1;
                    int32_t i1 = (i0 + 1 < valid_n) ? (i0 + 1) : (valid_n - 1);
                    float frac = pos - (float)i0;
                    float q_val = col[i0] * (1.0f - frac) + col[i1] * frac;
                    if (g == 0) q_val -= margin;
                    if (g == G) q_val += margin;
                    interior[g] = grid_eps * u_val + (1.0f - grid_eps) * q_val;
                }
            }
            /* Pin exact endpoints so float32 rounding never shrinks [xmin, xmax]. */
            interior[0] = xmin;
            interior[G] = xmax;

            /* Enforce strict monotonicity to avoid zero denominators (ULP-aware for large magnitudes) */
            float span_scale = fmaxf(fabsf(xmin), fabsf(xmax));
            float min_step = 1e-5f * (xmax - xmin) / (float)G;
            float ulp_step = FLT_EPSILON * span_scale;
            if (min_step < FLT_MIN) min_step = FLT_MIN;
            if (min_step < ulp_step) min_step = ulp_step;
            for (int32_t g = 1; g <= G; ++g) {
                float target = interior[g - 1] + min_step;
                if (!(target > interior[g - 1])) {
                    target = nextafterf(interior[g - 1], INFINITY);
                }
                if (!(interior[g] >= target)) {
                    interior[g] = target;
                }
            }
            if (isfinite(xmax) && interior[G] < xmax) {
                interior[G] = xmax;
            }
        }

        float* tg = out_grid + (size_t)d * grid_len;
        /* Guard against float32 overflow when extending k boundary knots near FLT_MAX */
        double d_lo = (double)interior[0];
        double d_hi = (double)interior[G];
        double d_h = (d_hi - d_lo) / (double)G;
        double d_end_scale = fmax(fabs(d_lo), fabs(d_hi));
        double d_min_h = fmax((double)FLT_MIN, (double)FLT_EPSILON * d_end_scale);
        if (!isfinite(d_h) || d_h < d_min_h) d_h = d_min_h;

        double max_lo_h = ((double)FLT_MAX + d_lo) / (double)(k + 1);
        double max_hi_h = ((double)FLT_MAX - d_hi) / (double)(k + 1);
        double h_lo = fmin(d_h, fmax(d_min_h, max_lo_h * 0.5));
        double h_hi = fmin(d_h, fmax(d_min_h, max_hi_h * 0.5));
        if (!isfinite(d_lo - (double)k * h_lo) || fabs(d_lo - (double)k * h_lo) > (double)FLT_MAX * 0.99 ||
            !isfinite(d_hi + (double)k * h_hi) || fabs(d_hi + (double)k * h_hi) > (double)FLT_MAX * 0.99) {
            /* Extreme values too close to +-FLT_MAX to extend k strictly increasing knots:
             * clamp interior into a safe range and bound h_lo/h_hi so all k boundary knots stay finite. */
            double safe_lim = (double)FLT_MAX * 0.25;
            double c_lo = fmax(-safe_lim, fmin(safe_lim, d_lo));
            double c_hi = fmax(-safe_lim, fmin(safe_lim, d_hi));
            if (!(c_hi > c_lo)) {
                c_lo = -1.0;
                c_hi = 1.0;
            }
            double ch = (c_hi - c_lo) / (double)G;
            for (int32_t g = 0; g <= G; ++g) {
                interior[g] = (float)(c_lo + (double)g * ch);
            }
            interior[0] = (float)c_lo;
            interior[G] = (float)c_hi;
            for (int32_t g = 1; g <= G; ++g) {
                if (!(interior[g] > interior[g - 1])) {
                    interior[g] = nextafterf(interior[g - 1], INFINITY);
                }
            }
            d_lo = (double)interior[0];
            d_hi = (double)interior[G];
            double max_safe_h_lo = ((double)FLT_MAX * 0.9 + d_lo) / (double)(k + 1);
            double max_safe_h_hi = ((double)FLT_MAX * 0.9 - d_hi) / (double)(k + 1);
            h_lo = fmin(ch, fmax(1e-6, max_safe_h_lo * 0.5));
            h_hi = fmin(ch, fmax(1e-6, max_safe_h_hi * 0.5));
        }

        for (int32_t g = 0; g <= G; ++g) {
            tg[k + g] = interior[g];
        }
        for (int32_t i = k - 1; i >= 0; --i) {
            double dv = d_lo - (double)(k - i) * h_lo;
            float v = (float)dv;
            if (!isfinite(v) || !(v < tg[i + 1])) {
                v = nextafterf(tg[i + 1], -INFINITY);
            }
            tg[i] = v;
        }
        for (int32_t i = 1; i <= k; ++i) {
            double dv = d_hi + (double)i * h_hi;
            float v = (float)dv;
            if (!isfinite(v) || !(v > tg[k + G + i - 1])) {
                v = nextafterf(tg[k + G + i - 1], INFINITY);
            }
            tg[k + G + i] = v;
        }
    }

    free(col);
    free(interior);
    return MLX_KANS_OK;
}

/* Solve SPD A * X = RHS via Cholesky L*L^T (Accelerate LAPACK on macOS). */
static int cholesky_solve_multi(double* A, double* RHS, int32_t N, int32_t M) {
#if MLX_KANS_HAS_ACCELERATE_LAPACK
    if (__builtin_available(macOS 13.3, *)) {
        /* A is symmetric (row-major == col-major). Transpose RHS [N, M] <-> [M, N] col-major. */
        double* B_col = (double*)malloc((size_t)N * (size_t)M * sizeof(double));
        if (B_col) {
            for (int32_t i = 0; i < N; ++i) {
                for (int32_t m = 0; m < M; ++m) {
                    B_col[(size_t)m * N + i] = RHS[(size_t)i * M + m];
                }
            }
            char uplo = 'L';
            __LAPACK_int n = N;
            __LAPACK_int nrhs = M;
            __LAPACK_int info = 0;
            dpotrf_(&uplo, &n, A, &n, &info);
            if (info == 0) {
                dpotrs_(&uplo, &n, &nrhs, A, &n, B_col, &n, &info);
            }
            if (info == 0) {
                for (int32_t i = 0; i < N; ++i) {
                    for (int32_t m = 0; m < M; ++m) {
                        RHS[(size_t)i * M + m] = B_col[(size_t)m * N + i];
                    }
                }
                free(B_col);
                return 0;
            }
            free(B_col);
            return -1;
        }
    }
#endif
    /* Fallback pure C Cholesky factorization */
    for (int32_t i = 0; i < N; ++i) {
        for (int32_t j = 0; j <= i; ++j) {
            double sum = A[(size_t)i * N + j];
            for (int32_t p = 0; p < j; ++p) {
                sum -= A[(size_t)i * N + p] * A[(size_t)j * N + p];
            }
            if (i == j) {
                if (!(sum > 1e-18)) {
                    return -1;
                }
                A[(size_t)i * N + i] = sqrt(sum);
            } else {
                A[(size_t)i * N + j] = sum / A[(size_t)j * N + j];
            }
        }
    }

    /* Forward substitution: L * Z = RHS */
    for (int32_t i = 0; i < N; ++i) {
        double diag = A[(size_t)i * N + i];
        for (int32_t m = 0; m < M; ++m) {
            double sum = RHS[(size_t)i * M + m];
            for (int32_t p = 0; p < i; ++p) {
                sum -= A[(size_t)i * N + p] * RHS[(size_t)p * M + m];
            }
            RHS[(size_t)i * M + m] = sum / diag;
        }
    }

    /* Backward substitution: L^T * X = Z */
    for (int32_t i = N - 1; i >= 0; --i) {
        double diag = A[(size_t)i * N + i];
        for (int32_t m = 0; m < M; ++m) {
            double sum = RHS[(size_t)i * M + m];
            for (int32_t p = i + 1; p < N; ++p) {
                sum -= A[(size_t)p * N + i] * RHS[(size_t)p * M + m];
            }
            RHS[(size_t)i * M + m] = sum / diag;
        }
    }
    return 0;
}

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
) {
    if (!x || !y_spline || !new_grid || !out_coef ||
        B <= 0 || D_in <= 0 || D_out <= 0 || G_new <= 0 || k < 1 || k > 15 ||
        G_new > INT32_MAX - 2 * k - 1 || !isfinite(ridge_lambda) || ridge_lambda < 0.0f) {
        return MLX_KANS_ERR_INVALID_ARG;
    }
    mlx_kans_status_t gst = mlx_kans_validate_bspline_grid(new_grid, D_in, G_new, k);
    if (gst != MLX_KANS_OK) {
        return gst;
    }

    const int32_t K = G_new + k;
    const int32_t grid_stride = G_new + 2 * k + 1;
    double lam = (double)ridge_lambda;

    if ((size_t)K > SIZE_MAX / sizeof(double) / (size_t)K ||
        (size_t)K > SIZE_MAX / sizeof(double) / (size_t)D_out) {
        return MLX_KANS_ERR_ALLOC;
    }

    double* ATA = (double*)malloc((size_t)K * (size_t)K * sizeof(double));
    double* ATY = (double*)malloc((size_t)K * (size_t)D_out * sizeof(double));
    if (!ATA || !ATY) {
        free(ATA);
        free(ATY);
        return MLX_KANS_ERR_ALLOC;
    }

    float N[16];
    for (int32_t d = 0; d < D_in; ++d) {
        memset(ATA, 0, (size_t)K * (size_t)K * sizeof(double));
        memset(ATY, 0, (size_t)K * (size_t)D_out * sizeof(double));

        const float* t = new_grid + (size_t)d * grid_stride;

        /* Accumulate normal equations exploiting sparse support (only k+1 non-zeros) */
        for (int32_t b = 0; b < B; ++b) {
            /* y_spline layout: [B, D_in, D_out] */
            const float* yrow = y_spline + ((size_t)b * D_in + d) * D_out;
            for (int32_t o = 0; o < D_out; ++o) {
                if (!isfinite(yrow[o])) {
                    free(ATA);
                    free(ATY);
                    return MLX_KANS_ERR_INVALID_ARG;
                }
            }
            float xv = x[(size_t)b * D_in + d];
            if (!(xv >= t[k] && xv <= t[G_new + k])) continue;

            int32_t s = find_knot_span(t, G_new, k, xv);
            bspline_nonzero_basis(t, s, k, xv, N);
            int32_t base = s - k;

            for (int32_t i = 0; i <= k; ++i) {
                int32_t ci = base + i;
                if (ci < 0 || ci >= K) continue;
                double ni = (double)N[i];
                for (int32_t j = 0; j <= i; ++j) {
                    int32_t cj = base + j;
                    if (cj < 0 || cj >= K) continue;
                    ATA[(size_t)ci * K + cj] += ni * (double)N[j];
                }
                double* aty_row = ATY + (size_t)ci * D_out;
                for (int32_t o = 0; o < D_out; ++o) {
                    aty_row[o] += ni * (double)yrow[o];
                }
            }
        }

        /* Mirror upper triangle and add ridge regularization */
        for (int32_t i = 0; i < K; ++i) {
            ATA[(size_t)i * K + i] += lam;
            for (int32_t j = 0; j < i; ++j) {
                ATA[(size_t)j * K + i] = ATA[(size_t)i * K + j];
            }
        }

        /* Solve with adaptive backoff if ill-conditioned */
        int rc = cholesky_solve_multi(ATA, ATY, K, D_out);
        if (rc != 0) {
            /* Retry with stronger ridge if needed */
            memset(ATA, 0, (size_t)K * (size_t)K * sizeof(double));
            memset(ATY, 0, (size_t)K * (size_t)D_out * sizeof(double));
            for (int32_t b = 0; b < B; ++b) {
                float xv = x[(size_t)b * D_in + d];
                if (!(xv >= t[k] && xv <= t[G_new + k])) continue;
                int32_t s = find_knot_span(t, G_new, k, xv);
                bspline_nonzero_basis(t, s, k, xv, N);
                int32_t base = s - k;
                const float* yrow = y_spline + ((size_t)b * D_in + d) * D_out;
                for (int32_t i = 0; i <= k; ++i) {
                    int32_t ci = base + i;
                    if (ci < 0 || ci >= K) continue;
                    double ni = (double)N[i];
                    for (int32_t j = 0; j <= i; ++j) {
                        int32_t cj = base + j;
                        if (cj < 0 || cj >= K) continue;
                        ATA[(size_t)ci * K + cj] += ni * (double)N[j];
                    }
                    double* aty_row = ATY + (size_t)ci * D_out;
                    for (int32_t o = 0; o < D_out; ++o) {
                        aty_row[o] += ni * (double)yrow[o];
                    }
                }
            }
            for (int32_t i = 0; i < K; ++i) {
                ATA[(size_t)i * K + i] += fmax(lam * 1000.0, 1e-3);
                for (int32_t j = 0; j < i; ++j) {
                    ATA[(size_t)j * K + i] = ATA[(size_t)i * K + j];
                }
            }
            rc = cholesky_solve_multi(ATA, ATY, K, D_out);
            if (rc != 0) {
                free(ATA);
                free(ATY);
                return MLX_KANS_ERR_SINGULAR;
            }
        }

        /* Write out_coef layout: [D_out, D_in, K] */
        for (int32_t o = 0; o < D_out; ++o) {
            float* dst = out_coef + ((size_t)o * D_in + d) * K;
            for (int32_t c = 0; c < K; ++c) {
                dst[c] = (float)ATY[(size_t)c * D_out + o];
            }
        }
    }

    free(ATA);
    free(ATY);
    return MLX_KANS_OK;
}

typedef struct {
    const char* name;
    int needs_inner_affine;
} sym_desc_t;

static const sym_desc_t SYM_FUNCS[] = {
    {"x",        0}, /* 0 */
    {"x^2",      1}, /* 1 */
    {"x^3",      1}, /* 2 */
    {"x^4",      1}, /* 3 */
    {"sin",      1}, /* 4 */
    {"cos",      1}, /* 5 */
    {"exp",      1}, /* 6 */
    {"log",      1}, /* 7 */
    {"sqrt",     1}, /* 8 */
    {"abs",      1}, /* 9 */
    {"tanh",     1}, /* 10 */
    {"sigmoid",  1}, /* 11 */
    {"silu",     1}, /* 12 */
    {"1/x",      1}, /* 13 */
    {"gaussian", 1}, /* 14 */
    {"arctan",   1}, /* 15 */
};

#define NUM_SYM_FUNCS ((int)(sizeof(SYM_FUNCS) / sizeof(SYM_FUNCS[0])))

/* Evaluate symbolic function id over all n pre-cast double samples.
 * Uses O(1) monotonic domain rejection via [x_min, x_max] and Accelerate vForce on macOS. */
static int eval_sym_vec(
    int id,
    const double* x_dbl,
    int32_t n,
    double x_min,
    double x_max,
    double b,
    double c,
    double* out
) {
    double u_a = b * x_min + c;
    double u_b = b * x_max + c;
    double u_lo = (u_a < u_b) ? u_a : u_b;
    double u_hi = (u_a > u_b) ? u_a : u_b;

    switch (id) {
        case 0:
            memcpy(out, x_dbl, (size_t)n * sizeof(double));
            return 1;
        case 1:
            for (int32_t i = 0; i < n; ++i) { double u = b * x_dbl[i] + c; out[i] = u * u; }
            return 1;
        case 2:
            for (int32_t i = 0; i < n; ++i) { double u = b * x_dbl[i] + c; out[i] = u * u * u; }
            return 1;
        case 3:
            for (int32_t i = 0; i < n; ++i) { double u = b * x_dbl[i] + c; double u2 = u * u; out[i] = u2 * u2; }
            return 1;
        case 4:
            for (int32_t i = 0; i < n; ++i) out[i] = b * x_dbl[i] + c;
#if MLX_KANS_HAS_ACCELERATE_LAPACK
            for (int32_t off = 0; off < n; ) {
                int chunk = (n - off > (1 << 24)) ? (1 << 24) : (int)(n - off);
                vvsin(out + off, out + off, &chunk);
                off += chunk;
            }
#else
            for (int32_t i = 0; i < n; ++i) out[i] = sin(out[i]);
#endif
            return 1;
        case 5:
            for (int32_t i = 0; i < n; ++i) out[i] = b * x_dbl[i] + c;
#if MLX_KANS_HAS_ACCELERATE_LAPACK
            for (int32_t off = 0; off < n; ) {
                int chunk = (n - off > (1 << 24)) ? (1 << 24) : (int)(n - off);
                vvcos(out + off, out + off, &chunk);
                off += chunk;
            }
#else
            for (int32_t i = 0; i < n; ++i) out[i] = cos(out[i]);
#endif
            return 1;
        case 6:
            if (u_hi > 40.0 || u_lo < -40.0) return 0;
            for (int32_t i = 0; i < n; ++i) out[i] = b * x_dbl[i] + c;
#if MLX_KANS_HAS_ACCELERATE_LAPACK
            for (int32_t off = 0; off < n; ) {
                int chunk = (n - off > (1 << 24)) ? (1 << 24) : (int)(n - off);
                vvexp(out + off, out + off, &chunk);
                off += chunk;
            }
#else
            for (int32_t i = 0; i < n; ++i) out[i] = exp(out[i]);
#endif
            return 1;
        case 7:
            if (u_lo <= 1e-6) return 0;
            for (int32_t i = 0; i < n; ++i) out[i] = b * x_dbl[i] + c;
#if MLX_KANS_HAS_ACCELERATE_LAPACK
            for (int32_t off = 0; off < n; ) {
                int chunk = (n - off > (1 << 24)) ? (1 << 24) : (int)(n - off);
                vvlog(out + off, out + off, &chunk);
                off += chunk;
            }
#else
            for (int32_t i = 0; i < n; ++i) out[i] = log(out[i]);
#endif
            return 1;
        case 8:
            if (u_lo < 0.0) return 0;
            for (int32_t i = 0; i < n; ++i) {
                double v = b * x_dbl[i] + c;
                if (v < 0.0) {
                    if (v < -1e-12) return 0;
                    v = 0.0;
                }
                out[i] = v;
            }
#if MLX_KANS_HAS_ACCELERATE_LAPACK
            for (int32_t off = 0; off < n; ) {
                int chunk = (n - off > (1 << 24)) ? (1 << 24) : (int)(n - off);
                vvsqrt(out + off, out + off, &chunk);
                off += chunk;
            }
#else
            for (int32_t i = 0; i < n; ++i) out[i] = sqrt(out[i]);
#endif
            return 1;
        case 9:
            for (int32_t i = 0; i < n; ++i) out[i] = fabs(b * x_dbl[i] + c);
            return 1;
        case 10:
            for (int32_t i = 0; i < n; ++i) out[i] = b * x_dbl[i] + c;
#if MLX_KANS_HAS_ACCELERATE_LAPACK
            for (int32_t off = 0; off < n; ) {
                int chunk = (n - off > (1 << 24)) ? (1 << 24) : (int)(n - off);
                vvtanh(out + off, out + off, &chunk);
                off += chunk;
            }
#else
            for (int32_t i = 0; i < n; ++i) out[i] = tanh(out[i]);
#endif
            return 1;
        case 11:
            for (int32_t i = 0; i < n; ++i) out[i] = -(b * x_dbl[i] + c);
#if MLX_KANS_HAS_ACCELERATE_LAPACK
            for (int32_t off = 0; off < n; ) {
                int chunk = (n - off > (1 << 24)) ? (1 << 24) : (int)(n - off);
                vvexp(out + off, out + off, &chunk);
                off += chunk;
            }
#else
            for (int32_t i = 0; i < n; ++i) out[i] = exp(out[i]);
#endif
            for (int32_t i = 0; i < n; ++i) out[i] = 1.0 / (1.0 + out[i]);
            return 1;
        case 12:
            for (int32_t i = 0; i < n; ++i) out[i] = -(b * x_dbl[i] + c);
#if MLX_KANS_HAS_ACCELERATE_LAPACK
            for (int32_t off = 0; off < n; ) {
                int chunk = (n - off > (1 << 24)) ? (1 << 24) : (int)(n - off);
                vvexp(out + off, out + off, &chunk);
                off += chunk;
            }
#else
            for (int32_t i = 0; i < n; ++i) out[i] = exp(out[i]);
#endif
            for (int32_t i = 0; i < n; ++i) out[i] = (b * x_dbl[i] + c) / (1.0 + out[i]);
            return 1;
        case 13:
            if (u_lo <= 1e-4 && u_hi >= -1e-4) {
                for (int32_t i = 0; i < n; ++i) {
                    double u = b * x_dbl[i] + c;
                    if (fabs(u) < 1e-4) return 0;
                    out[i] = 1.0 / u;
                }
            } else {
                for (int32_t i = 0; i < n; ++i) out[i] = 1.0 / (b * x_dbl[i] + c);
            }
            return 1;
        case 14:
            for (int32_t i = 0; i < n; ++i) { double u = b * x_dbl[i] + c; out[i] = -u * u; }
#if MLX_KANS_HAS_ACCELERATE_LAPACK
            for (int32_t off = 0; off < n; ) {
                int chunk = (n - off > (1 << 24)) ? (1 << 24) : (int)(n - off);
                vvexp(out + off, out + off, &chunk);
                off += chunk;
            }
#else
            for (int32_t i = 0; i < n; ++i) out[i] = exp(out[i]);
#endif
            return 1;
        case 15:
            for (int32_t i = 0; i < n; ++i) out[i] = b * x_dbl[i] + c;
#if MLX_KANS_HAS_ACCELERATE_LAPACK
            for (int32_t off = 0; off < n; ) {
                int chunk = (n - off > (1 << 24)) ? (1 << 24) : (int)(n - off);
                vvatan(out + off, out + off, &chunk);
                off += chunk;
            }
#else
            for (int32_t i = 0; i < n; ++i) out[i] = atan(out[i]);
#endif
            return 1;
        default:
            return 0;
    }
}

/* Closed-form linear regression y ~= a * f + d given pre-evaluated f[n] and
 * pre-centered dy_dbl[i] = (double)y[i] - y_mean, with exact closed-form R^2 early-exit. */
static int fit_outer_affine(
    const double* f,
    const double* dy_dbl,
    int32_t n,
    double y_mean,
    double y_var,
    double min_r2,
    double* out_a,
    double* out_d,
    double* out_r2,
    double* out_mse
) {
    double f_sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        f_sum += f[i];
    }
    double f_mean = f_sum / (double)n;
    double var_sum = 0.0, cov_sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        double df = f[i] - f_mean;
        var_sum += df * df;
        cov_sum += df * dy_dbl[i];
    }
    double var_f = var_sum / (double)n;
    double cov_fy = cov_sum / (double)n;
    if (!isfinite(f_mean) || !isfinite(var_f) || !isfinite(cov_fy)) {
        return 0;
    }

    double a = 0.0;
    double f_var_tol = 1e-24 * (f_mean * f_mean);
    if (var_f > f_var_tol && var_f > 1e-300) {
        a = cov_fy / var_f;
    }
    double d = y_mean - a * f_mean;
    if (!isfinite(a) || !isfinite(d)) {
        return 0;
    }

    double y_var_tol = 1e-24 * (y_mean * y_mean);
    int y_is_const = !(y_var > y_var_tol && y_var > 0.0);
    if (!y_is_const && min_r2 > -1e8) {
        double r2_est = (a * cov_fy) / y_var;
        if (isfinite(r2_est) && r2_est < min_r2 - 1e-4) {
            return 0;
        }
    }

    double sse = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        double err = dy_dbl[i] - a * (f[i] - f_mean);
        sse += err * err;
    }
    double mse = sse / (double)n;
    double r2 = !y_is_const
        ? (1.0 - mse / y_var)
        : ((mse <= y_var_tol + 1e-300) ? 1.0 : 0.0);
    if (!isfinite(r2) || !isfinite(mse)) {
        return 0;
    }

    *out_a = a;
    *out_d = d;
    *out_r2 = r2;
    *out_mse = mse;
    return 1;
}

static int cmp_sym_fit_desc(const void* pa, const void* pb) {
    const mlx_kans_symbolic_fit_t* a = (const mlx_kans_symbolic_fit_t*)pa;
    const mlx_kans_symbolic_fit_t* b = (const mlx_kans_symbolic_fit_t*)pb;
    int na = isnan(a->r2);
    int nb = isnan(b->r2);
    if (na != nb) return na - nb;
    if (na) return (a->func_id > b->func_id) - (a->func_id < b->func_id);
    /* Quantize R^2 to 1e-9 buckets for a strict weak ordering that prefers simpler
     * functions (lower func_id) whenever two fits are indistinguishable within float32 noise. */
    double ra = fmax(-1e6, fmin(1.0, a->r2));
    double rb = fmax(-1e6, fmin(1.0, b->r2));
    int64_t ba = (int64_t)llround(ra * 1e9);
    int64_t bb = (int64_t)llround(rb * 1e9);
    if (bb > ba) return 1;
    if (bb < ba) return -1;
    return (a->func_id > b->func_id) - (a->func_id < b->func_id);
}

mlx_kans_status_t mlx_kans_fit_symbolic_1d(
    const float* x,
    const float* y,
    int32_t n,
    int32_t top_k,
    mlx_kans_symbolic_fit_t* out_fits,
    int32_t* out_count
) {
    if (!x || !y || !out_fits || !out_count || n < 4 || top_k <= 0) {
        return MLX_KANS_ERR_INVALID_ARG;
    }

    if ((size_t)n > SIZE_MAX / (3 * sizeof(double))) {
        return MLX_KANS_ERR_ALLOC;
    }
    double* scratch = (double*)malloc(3 * (size_t)n * sizeof(double));
    if (!scratch) return MLX_KANS_ERR_ALLOC;
    double* x_dbl = scratch;
    double* dy_dbl = scratch + n;
    double* fbuf = scratch + 2 * (size_t)n;

    double y_sum = 0.0;
    double x_min = (double)x[0], x_max = (double)x[0];
    for (int32_t i = 0; i < n; ++i) {
        if (!isfinite(x[i]) || !isfinite(y[i])) {
            free(scratch);
            return MLX_KANS_ERR_INVALID_ARG;
        }
        double xv = (double)x[i];
        x_dbl[i] = xv;
        if (xv < x_min) x_min = xv;
        if (xv > x_max) x_max = xv;
        y_sum += (double)y[i];
    }
    double y_mean = y_sum / (double)n;
    double y_var_sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        double dy = (double)y[i] - y_mean;
        dy_dbl[i] = dy;
        y_var_sum += dy * dy;
    }
    double y_var = y_var_sum / (double)n;
    if (!isfinite(y_mean) || !isfinite(y_var)) {
        free(scratch);
        return MLX_KANS_ERR_INVALID_ARG;
    }

    /* Normalize x into [-1, 1] for inner (b', c') search so shifted/scaled domains
     * (e.g. x in [98, 102] or [-1e-3, 1e-3]) fit all symbolic functions accurately. */
    double x_mid = 0.5 * (x_min + x_max);
    double x_half = 0.5 * (x_max - x_min);
    int use_norm_x = (isfinite(x_mid) && isfinite(x_half) && x_half > 0.0 && isfinite(1.0 / x_half));
    double inv_x_half = use_norm_x ? (1.0 / x_half) : 1.0;

    double* x_norm = NULL;
    if (use_norm_x) {
        x_norm = (double*)malloc((size_t)n * sizeof(double));
        if (!x_norm) {
            free(scratch);
            return MLX_KANS_ERR_ALLOC;
        }
        for (int32_t i = 0; i < n; ++i) {
            double xn = (x_dbl[i] - x_mid) * inv_x_half;
            if (xn < -1.0) xn = -1.0;
            else if (xn > 1.0) xn = 1.0;
            x_norm[i] = xn;
        }
    }
    const double* x_search = use_norm_x ? x_norm : x_dbl;
    double xs_min = use_norm_x ? -1.0 : x_min;
    double xs_max = use_norm_x ? 1.0 : x_max;

    mlx_kans_symbolic_fit_t all_fits[NUM_SYM_FUNCS];
    int32_t valid_count = 0;

    /* Coarse grid + coordinate refinement over inner (b, c) */
    static const double b_grid[] = {
        -4.0, -3.141592653589793, -2.0, -1.5, -1.0, -0.5,
         0.5,  1.0,  1.5,  2.0,  3.141592653589793,  4.0
    };
    static const double c_grid[] = {
        -3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0
    };
    const int nb = (int)(sizeof(b_grid) / sizeof(b_grid[0]));
    const int nc = (int)(sizeof(c_grid) / sizeof(c_grid[0]));

    for (int fid = 0; fid < NUM_SYM_FUNCS; ++fid) {
        mlx_kans_symbolic_fit_t best;
        memset(&best, 0, sizeof(best));
        best.func_id = fid;
        strncpy(best.name, SYM_FUNCS[fid].name, sizeof(best.name) - 1);
        best.r2 = -1e9;
        best.mse = 1e30;
        int found = 0;

        if (!SYM_FUNCS[fid].needs_inner_affine) {
            if (eval_sym_vec(fid, x_search, n, xs_min, xs_max, 1.0, 0.0, fbuf)) {
                double a, d, r2, mse;
                if (fit_outer_affine(fbuf, dy_dbl, n, y_mean, y_var, -1e9, &a, &d, &r2, &mse)) {
                    if (use_norm_x) {
                        double orig_a = a * inv_x_half;
                        double orig_d = d - orig_a * x_mid;
                        if (isfinite(orig_a) && isfinite(orig_d)) {
                            best.a = orig_a; best.b = 1.0; best.c = 0.0; best.d = orig_d;
                            best.r2 = r2; best.mse = mse;
                            found = 1;
                        }
                    } else {
                        best.a = a; best.b = 1.0; best.c = 0.0; best.d = d;
                        best.r2 = r2; best.mse = mse;
                        found = 1;
                    }
                }
            }
        } else {
            for (int bi = 0; bi < nb; ++bi) {
                for (int ci = 0; ci < nc; ++ci) {
                    double b = b_grid[bi];
                    double c = c_grid[ci];
                    if (!eval_sym_vec(fid, x_search, n, xs_min, xs_max, b, c, fbuf)) continue;
                    double a, d, r2, mse;
                    if (fit_outer_affine(fbuf, dy_dbl, n, y_mean, y_var, best.r2, &a, &d, &r2, &mse) && r2 > best.r2) {
                        best.a = a; best.b = b; best.c = c; best.d = d;
                        best.r2 = r2; best.mse = mse;
                        found = 1;
                    }
                }
            }

            if (found) {
                double step_b = 0.5;
                double step_c = 0.5;
                for (int iter = 0; iter < 12; ++iter) {
                    int improved = 0;
                    const double db_dirs[4] = {step_b, -step_b, 0.0, 0.0};
                    const double dc_dirs[4] = {0.0, 0.0, step_c, -step_c};
                    for (int dir = 0; dir < 4; ++dir) {
                        double tb = best.b + db_dirs[dir];
                        double tc = best.c + dc_dirs[dir];
                        if (!eval_sym_vec(fid, x_search, n, xs_min, xs_max, tb, tc, fbuf)) continue;
                        double a, d, r2, mse;
                        if (fit_outer_affine(fbuf, dy_dbl, n, y_mean, y_var, best.r2, &a, &d, &r2, &mse) &&
                            r2 > best.r2 + 1e-12) {
                            best.a = a; best.b = tb; best.c = tc; best.d = d;
                            best.r2 = r2; best.mse = mse;
                            improved = 1;
                        }
                    }
                    if (!improved) {
                        step_b *= 0.5;
                        step_c *= 0.5;
                    }
                }
                if (use_norm_x) {
                    double orig_b = best.b * inv_x_half;
                    double orig_c = best.c - orig_b * x_mid;
                    if (isfinite(orig_b) && isfinite(orig_c)) {
                        best.b = orig_b;
                        best.c = orig_c;
                    } else {
                        found = 0;
                    }
                }
            }
        }

        if (found) {
            all_fits[valid_count++] = best;
        }
    }

    free(x_norm);
    free(scratch);

    qsort(all_fits, (size_t)valid_count, sizeof(mlx_kans_symbolic_fit_t), cmp_sym_fit_desc);
    int32_t take = (valid_count < top_k) ? valid_count : top_k;
    for (int32_t i = 0; i < take; ++i) {
        out_fits[i] = all_fits[i];
    }
    *out_count = take;
    return MLX_KANS_OK;
}

mlx_kans_status_t mlx_kans_edge_importance(
    const float* y_edges,
    float* out_l1,
    float* out_l2,
    int32_t B,
    int32_t D_out,
    int32_t D_in
) {
    if (!y_edges || !out_l1 || !out_l2 || B <= 0 || D_out <= 0 || D_in <= 0) {
        return MLX_KANS_ERR_INVALID_ARG;
    }
    if ((size_t)D_out > (SIZE_MAX / sizeof(float)) / (size_t)D_in) {
        return MLX_KANS_ERR_ALLOC;
    }
    const size_t E = (size_t)D_out * (size_t)D_in;
    if ((size_t)B > (SIZE_MAX / sizeof(float)) / E) {
        return MLX_KANS_ERR_ALLOC;
    }
    const double inv_b = 1.0 / (double)B;
    double l1_blk[256];
    double l2_blk[256];

    for (size_t e0 = 0; e0 < E; e0 += 256) {
        size_t en = (e0 + 256 <= E) ? 256 : (E - e0);
        memset(l1_blk, 0, en * sizeof(double));
        memset(l2_blk, 0, en * sizeof(double));

        for (int32_t b = 0; b < B; ++b) {
            const float* row = y_edges + (size_t)b * E + e0;
            size_t i = 0;
#if MLX_KANS_USE_NEON && defined(__aarch64__)
            for (; i + 4 <= en; i += 4) {
                float32x4_t vf = vld1q_f32(row + i);
                float64x2_t v0 = vcvt_f64_f32(vget_low_f32(vf));
                float64x2_t v1 = vcvt_f64_f32(vget_high_f32(vf));
                vst1q_f64(l1_blk + i, vaddq_f64(vld1q_f64(l1_blk + i), vabsq_f64(v0)));
                vst1q_f64(l1_blk + i + 2, vaddq_f64(vld1q_f64(l1_blk + i + 2), vabsq_f64(v1)));
                vst1q_f64(l2_blk + i, vfmaq_f64(vld1q_f64(l2_blk + i), v0, v0));
                vst1q_f64(l2_blk + i + 2, vfmaq_f64(vld1q_f64(l2_blk + i + 2), v1, v1));
            }
#endif
            for (; i < en; ++i) {
                double v = (double)row[i];
                l1_blk[i] += fabs(v);
                l2_blk[i] += v * v;
            }
        }

        for (size_t i = 0; i < en; ++i) {
            out_l1[e0 + i] = (float)(l1_blk[i] * inv_b);
            out_l2[e0 + i] = (float)sqrt(l2_blk[i] * inv_b);
        }
    }
    return MLX_KANS_OK;
}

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
) {
    if (!x || !lut || !y || B <= 0 || D_in <= 0 || D_out <= 0 || lut_size < 2 ||
        lut_size > (1 << 24) + 1 ||
        !isfinite(x_min) || !isfinite(x_max) || !(x_max > x_min)) {
        return MLX_KANS_ERR_INVALID_ARG;
    }
    if ((size_t)B > (SIZE_MAX / sizeof(float)) / (size_t)D_in ||
        (size_t)B > (SIZE_MAX / sizeof(float)) / (size_t)D_out ||
        (size_t)D_out > (SIZE_MAX / sizeof(float)) / (size_t)D_in ||
        (size_t)D_out * (size_t)D_in > (SIZE_MAX / sizeof(float)) / (size_t)lut_size) {
        return MLX_KANS_ERR_ALLOC;
    }
    const float x_mid = (float)(0.5 * ((double)x_min + (double)x_max));
    const float scale = (float)((double)(lut_size - 1) / ((double)x_max - (double)x_min));
    if (!isfinite(x_mid) || !isfinite(scale) || !(scale >= FLT_MIN)) {
        return MLX_KANS_ERR_INVALID_ARG;
    }
    const float max_u = (float)(lut_size - 1);
    const int use_lo = isfinite(x_max - x_min);
    const float x_anchor = use_lo ? x_min : x_mid;
    const float u_anchor = use_lo ? 0.0f : (0.5f * max_u);
    const int32_t max_idx = lut_size - 2;

    for (int32_t b = 0; b < B; ++b) {
        const float* xb = x + (size_t)b * D_in;
        float* yb = y + (size_t)b * D_out;
        for (int32_t o = 0; o < D_out; ++o) {
            float acc = bias ? bias[o] : 0.0f;
            const float* lut_o = lut + (size_t)o * D_in * lut_size;
            for (int32_t d = 0; d < D_in; ++d) {
                float u = fmaf(xb[d] - x_anchor, scale, u_anchor);
                if (isnan(u)) {
                    acc = NAN;
                    break;
                }
                if (u < 0.0f) u = 0.0f;
                if (u > max_u) u = max_u;
                int32_t idx = (int32_t)u;
                if (idx < 0) idx = 0;
                if (idx > max_idx) idx = max_idx;
                float frac = u - (float)idx;
                float om_frac = 1.0f - frac;
                const float* tbl = lut_o + (size_t)d * lut_size;
                acc = fmaf(om_frac, tbl[idx], acc);
                acc = fmaf(frac, tbl[idx + 1], acc);
            }
            yb[o] = acc;
        }
    }
    return MLX_KANS_OK;
}
