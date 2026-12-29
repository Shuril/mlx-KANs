/* csrc/amx_backend.c
 * CPU inference backend using Apple Accelerate (cblas_sgemm / vForce) and
 * ARM64 NEON with reusable thread-local scratch buffers.
 * Weight layout matches the Metal kernels ([D_in, K, D_out], w_base [D_in, D_out]). */

#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200112L
#endif

#include "mlx_kans.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#include <malloc.h>
#include <windows.h>
#endif

#if defined(__APPLE__) || defined(__unix__)
#include <pthread.h>
#define MLX_KANS_HAS_PTHREAD 1
#else
#define MLX_KANS_HAS_PTHREAD 0
#endif

#if defined(__APPLE__)
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <stdatomic.h>
#define MLX_KANS_HAS_ACCELERATE 1
#define MLX_KANS_HAS_GCD 1
#else
#define MLX_KANS_HAS_ACCELERATE 0
#define MLX_KANS_HAS_GCD 0
#endif

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define MLX_KANS_USE_NEON 1
#else
#define MLX_KANS_USE_NEON 0
#endif

static void* aligned_alloc_64(size_t bytes) {
#if defined(_WIN32)
    return _aligned_malloc(bytes, 64);
#else
    void* ptr = NULL;
    if (posix_memalign(&ptr, 64, bytes) != 0) {
        return NULL;
    }
    return ptr;
#endif
}

static void aligned_free_64(void* ptr) {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

typedef struct {
    float* basis_buf;
    size_t basis_cap;
    float* act_buf;
    size_t act_cap;
} mlx_kans_tls_scratch_t;

#if MLX_KANS_HAS_PTHREAD
static pthread_key_t g_tls_key;
static pthread_once_t g_tls_once = PTHREAD_ONCE_INIT;
static int g_tls_key_ok = 0;

static void destroy_tls_scratch(void* ptr) {
    mlx_kans_tls_scratch_t* s = (mlx_kans_tls_scratch_t*)ptr;
    if (s) {
        aligned_free_64(s->basis_buf);
        aligned_free_64(s->act_buf);
        free(s);
    }
}

static void init_tls_key(void) {
    if (pthread_key_create(&g_tls_key, destroy_tls_scratch) == 0) {
        g_tls_key_ok = 1;
    }
}

static mlx_kans_tls_scratch_t* get_tls_scratch(void) {
    pthread_once(&g_tls_once, init_tls_key);
    if (!g_tls_key_ok) return NULL;
    mlx_kans_tls_scratch_t* s = (mlx_kans_tls_scratch_t*)pthread_getspecific(g_tls_key);
    if (!s) {
        s = (mlx_kans_tls_scratch_t*)calloc(1, sizeof(mlx_kans_tls_scratch_t));
        if (s && pthread_setspecific(g_tls_key, s) != 0) {
            free(s);
            return NULL;
        }
    }
    return s;
}
#elif defined(_WIN32)
static DWORD g_fls_index = FLS_OUT_OF_INDEXES;
static INIT_ONCE g_fls_once = INIT_ONCE_STATIC_INIT;

static VOID WINAPI destroy_tls_scratch_win(PVOID ptr) {
    mlx_kans_tls_scratch_t* s = (mlx_kans_tls_scratch_t*)ptr;
    if (s) {
        aligned_free_64(s->basis_buf);
        aligned_free_64(s->act_buf);
        free(s);
    }
}

static BOOL CALLBACK init_fls_index(PINIT_ONCE once, PVOID param, PVOID* ctx) {
    (void)once; (void)param; (void)ctx;
    g_fls_index = FlsAlloc(destroy_tls_scratch_win);
    return TRUE;
}

static mlx_kans_tls_scratch_t* get_tls_scratch(void) {
    InitOnceExecuteOnce(&g_fls_once, init_fls_index, NULL, NULL);
    if (g_fls_index == FLS_OUT_OF_INDEXES) return NULL;
    mlx_kans_tls_scratch_t* s = (mlx_kans_tls_scratch_t*)FlsGetValue(g_fls_index);
    if (!s) {
        s = (mlx_kans_tls_scratch_t*)calloc(1, sizeof(mlx_kans_tls_scratch_t));
        if (s && !FlsSetValue(g_fls_index, s)) {
            free(s);
            return NULL;
        }
    }
    return s;
}
#else
static _Thread_local mlx_kans_tls_scratch_t g_tls_fallback = {NULL, 0, NULL, 0};
static mlx_kans_tls_scratch_t* get_tls_scratch(void) {
    return &g_tls_fallback;
}
#endif

static float* grow_aligned_buf(float** buf, size_t* cap, size_t count) {
    if (count > *cap) {
        const size_t max_elems = SIZE_MAX / sizeof(float);
        if (count > max_elems) {
            return NULL;
        }
        size_t new_cap = (count < 4096) ? 4096 : count;
        if (new_cap <= max_elems - (new_cap >> 1)) {
            new_cap += (new_cap >> 1);
        }
        void* ptr = aligned_alloc_64(new_cap * sizeof(float));
        if (!ptr) {
            return NULL;
        }
        aligned_free_64(*buf);
        *buf = (float*)ptr;
        *cap = new_cap;
    }
    return *buf;
}

static float* get_basis_scratch(size_t count) {
    mlx_kans_tls_scratch_t* s = get_tls_scratch();
    if (!s) return NULL;
    return grow_aligned_buf(&s->basis_buf, &s->basis_cap, count);
}

static float* get_act_scratch(size_t count) {
    mlx_kans_tls_scratch_t* s = get_tls_scratch();
    if (!s) return NULL;
    return grow_aligned_buf(&s->act_buf, &s->act_cap, count);
}

static inline int mul_i32_checked(int32_t a, int32_t b, int32_t* out) {
    if (a <= 0 || b <= 0) return 0;
    int64_t p = (int64_t)a * (int64_t)b;
    if (p > INT32_MAX) return 0;
    *out = (int32_t)p;
    return 1;
}

static inline int valid_base_act(int32_t act) {
    return act >= 0 && act <= MLX_KANS_ACT_IDENTITY;
}

static inline void amx_sgemm(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, float* C,
    float beta
) {
#if MLX_KANS_HAS_ACCELERATE
    if (__builtin_available(macOS 13.3, *)) {
        cblas_sgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            M, N, K,
            1.0f, A, K, B, N,
            beta, C, N
        );
        return;
    }
#endif
    for (int32_t m = 0; m < M; ++m) {
        float* crow = C + (size_t)m * N;
        if (beta == 0.0f) memset(crow, 0, (size_t)N * sizeof(float));
        else if (beta != 1.0f) {
            for (int32_t n = 0; n < N; ++n) crow[n] *= beta;
        }
        const float* arow = A + (size_t)m * K;
        for (int32_t k = 0; k < K; ++k) {
            float a = arow[k];
            const float* brow = B + (size_t)k * N;
            for (int32_t n = 0; n < N; ++n) crow[n] += a * brow[n];
        }
    }
}

static inline float eval_base_act_scalar(float x, int32_t act) {
    switch (act) {
        case MLX_KANS_ACT_SILU:
            if (x < -40.0f) return 0.0f;
            if (x > 40.0f) return x;
            return x / (1.0f + expf(-x));
        case MLX_KANS_ACT_GELU: {
            if (x < -20.0f) return 0.0f;
            if (x > 20.0f) return x;
            const float c = 0.7978845608028654f;
            float u = c * (x + 0.044715f * x * x * x);
            if (u > 20.0f) u = 20.0f;
            if (u < -20.0f) u = -20.0f;
            return 0.5f * x * (1.0f + tanhf(u));
        }
        case MLX_KANS_ACT_TANH:
            if (x > 20.0f) return 1.0f;
            if (x < -20.0f) return -1.0f;
            return tanhf(x);
        case MLX_KANS_ACT_RELU:
            return (x < 0.0f) ? 0.0f : x;
        case MLX_KANS_ACT_IDENTITY:
            return x;
        default:
            return 0.0f;
    }
}

static mlx_kans_status_t add_base_and_bias_amx(
    const float* x,
    const float* w_base,
    const float* bias,
    float* y,
    int32_t B,
    int32_t D_in,
    int32_t D_out,
    int32_t base_act
) {
    if (w_base && base_act > 0) {
        if (base_act == MLX_KANS_ACT_IDENTITY) {
            amx_sgemm(B, D_out, D_in, x, w_base, y, 1.0f);
        } else {
            size_t total = (size_t)B * (size_t)D_in;
            float* act_buf = get_act_scratch(total);
            if (!act_buf) {
                return MLX_KANS_ERR_ALLOC;
            }
            if (base_act == MLX_KANS_ACT_RELU) {
                size_t i = 0;
#if MLX_KANS_USE_NEON
                float32x4_t vz = vdupq_n_f32(0.0f);
                for (; i + 4 <= total; i += 4) {
                    vst1q_f32(act_buf + i, vmaxq_f32(vld1q_f32(x + i), vz));
                }
#endif
                for (; i < total; ++i) act_buf[i] = (x[i] < 0.0f) ? 0.0f : x[i];
#if MLX_KANS_HAS_ACCELERATE
            } else if (base_act == MLX_KANS_ACT_TANH) {
                size_t i = 0;
#if MLX_KANS_USE_NEON
                float32x4_t vlo = vdupq_n_f32(-20.0f);
                float32x4_t vhi = vdupq_n_f32(20.0f);
                for (; i + 4 <= total; i += 4) {
                    float32x4_t vx = vld1q_f32(x + i);
                    vst1q_f32(act_buf + i, vminq_f32(vmaxq_f32(vx, vlo), vhi));
                }
#endif
                for (; i < total; ++i) {
                    float v = x[i];
                    act_buf[i] = (v > 20.0f) ? 20.0f : ((v < -20.0f) ? -20.0f : v);
                }
                for (size_t off = 0; off < total; ) {
                    int chunk = (total - off > (1u << 24)) ? (1 << 24) : (int)(total - off);
                    vvtanhf(act_buf + off, act_buf + off, &chunk);
                    off += (size_t)chunk;
                }
            } else if (base_act == MLX_KANS_ACT_SILU) {
                size_t i = 0;
#if MLX_KANS_USE_NEON
                float32x4_t vlo = vdupq_n_f32(-40.0f);
                float32x4_t vhi = vdupq_n_f32(40.0f);
                for (; i + 4 <= total; i += 4) {
                    float32x4_t vx = vminq_f32(vmaxq_f32(vld1q_f32(x + i), vlo), vhi);
                    vst1q_f32(act_buf + i, vnegq_f32(vx));
                }
#endif
                for (; i < total; ++i) {
                    float v = x[i];
                    float vc = (v > 40.0f) ? 40.0f : ((v < -40.0f) ? -40.0f : v);
                    act_buf[i] = -vc;
                }
                for (size_t off = 0; off < total; ) {
                    int chunk = (total - off > (1u << 24)) ? (1 << 24) : (int)(total - off);
                    vvexpf(act_buf + off, act_buf + off, &chunk);
                    off += (size_t)chunk;
                }
                size_t j = 0;
#if MLX_KANS_USE_NEON && defined(__aarch64__)
                float32x4_t vm40 = vdupq_n_f32(-40.0f);
                float32x4_t vone = vdupq_n_f32(1.0f);
                float32x4_t vzero = vdupq_n_f32(0.0f);
                for (; j + 4 <= total; j += 4) {
                    float32x4_t vx = vld1q_f32(x + j);
                    float32x4_t ve = vld1q_f32(act_buf + j);
                    uint32x4_t neg_sat = vcltq_f32(vx, vm40);
                    float32x4_t res = vdivq_f32(vx, vaddq_f32(vone, ve));
                    vst1q_f32(act_buf + j, vbslq_f32(neg_sat, vzero, res));
                }
#endif
                for (; j < total; ++j) {
                    float v = x[j];
                    act_buf[j] = (v < -40.0f) ? 0.0f : (v / (1.0f + act_buf[j]));
                }
            } else if (base_act == MLX_KANS_ACT_GELU) {
                const float c = 0.7978845608028654f;
                size_t i = 0;
#if MLX_KANS_USE_NEON
                float32x4_t vm20 = vdupq_n_f32(-20.0f);
                float32x4_t v20 = vdupq_n_f32(20.0f);
                float32x4_t vc_k = vdupq_n_f32(c);
                float32x4_t vk3 = vdupq_n_f32(0.044715f);
                for (; i + 4 <= total; i += 4) {
                    float32x4_t vc = vminq_f32(vmaxq_f32(vld1q_f32(x + i), vm20), v20);
                    float32x4_t vc2 = vmulq_f32(vc, vc);
                    float32x4_t inner = vfmaq_f32(vc, vmulq_f32(vk3, vc), vc2);
                    float32x4_t vu = vmulq_f32(vc_k, inner);
                    vst1q_f32(act_buf + i, vminq_f32(vmaxq_f32(vu, vm20), v20));
                }
#endif
                for (; i < total; ++i) {
                    float v = x[i];
                    float vc = (v > 20.0f) ? 20.0f : ((v < -20.0f) ? -20.0f : v);
                    float u = c * (vc + 0.044715f * vc * vc * vc);
                    if (u > 20.0f) u = 20.0f;
                    if (u < -20.0f) u = -20.0f;
                    act_buf[i] = u;
                }
                for (size_t off = 0; off < total; ) {
                    int chunk = (total - off > (1u << 24)) ? (1 << 24) : (int)(total - off);
                    vvtanhf(act_buf + off, act_buf + off, &chunk);
                    off += (size_t)chunk;
                }
                size_t j = 0;
#if MLX_KANS_USE_NEON
                float32x4_t vhalf = vdupq_n_f32(0.5f);
                float32x4_t vone = vdupq_n_f32(1.0f);
                float32x4_t vzero = vdupq_n_f32(0.0f);
                for (; j + 4 <= total; j += 4) {
                    float32x4_t vx = vld1q_f32(x + j);
                    float32x4_t vth = vld1q_f32(act_buf + j);
                    uint32x4_t neg_sat = vcltq_f32(vx, vm20);
                    uint32x4_t pos_sat = vcgtq_f32(vx, v20);
                    float32x4_t val = vmulq_f32(vmulq_f32(vhalf, vx), vaddq_f32(vone, vth));
                    vst1q_f32(act_buf + j, vbslq_f32(neg_sat, vzero, vbslq_f32(pos_sat, vx, val)));
                }
#endif
                for (; j < total; ++j) {
                    float v = x[j];
                    act_buf[j] = (v < -20.0f) ? 0.0f : ((v > 20.0f) ? v : (0.5f * v * (1.0f + act_buf[j])));
                }
#endif
            } else {
                for (size_t i = 0; i < total; ++i) {
                    act_buf[i] = eval_base_act_scalar(x[i], base_act);
                }
            }
            amx_sgemm(B, D_out, D_in, act_buf, w_base, y, 1.0f);
        }
    }

    if (bias) {
        for (int32_t b = 0; b < B; ++b) {
            float* row = y + (size_t)b * D_out;
            int32_t o = 0;
#if MLX_KANS_USE_NEON
            for (; o + 4 <= D_out; o += 4) {
                vst1q_f32(row + o, vaddq_f32(vld1q_f32(row + o), vld1q_f32(bias + o)));
            }
#endif
            for (; o < D_out; ++o) {
                row[o] += bias[o];
            }
        }
    }
    return MLX_KANS_OK;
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

static inline int32_t find_span_fast(const float* t, int32_t G, int32_t k, float x) {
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
        if (x < t[mid]) hi = mid - 1;
        else lo = mid;
    }
    return lo;
}

static void amx_bspline_fill_rows(
    const float* x,
    const float* grid,
    float* basis,
    int32_t b_start,
    int32_t b_end,
    int32_t D_in,
    int32_t G,
    int32_t k,
    int32_t K,
    int32_t DK,
    int32_t grid_stride
) {
    memset(
        basis + (size_t)b_start * (size_t)DK,
        0,
        (size_t)(b_end - b_start) * (size_t)DK * sizeof(float)
    );
    if (k == 3) {
        for (int32_t b = b_start; b < b_end; ++b) {
            const float* xb = x + (size_t)b * D_in;
            float* out_b = basis + (size_t)b * DK;
            for (int32_t d = 0; d < D_in; ++d) {
                float xv = xb[d];
                if (isnan(xv)) {
                    float* dst_nan = out_b + (size_t)d * K;
                    for (int32_t c = 0; c < K; ++c) dst_nan[c] = xv;
                    continue;
                }
                const float* t = grid + (size_t)d * grid_stride;
                if (!(xv >= t[3] && xv <= t[G + 3])) continue;
                int32_t s = find_span_fast(t, G, 3, xv);

                float a0, a1;
                bspline_span_weights(xv, t[s], t[s + 1], &a0, &a1);

                float wr20, wl20, wr21, wl21;
                bspline_span_weights(xv, t[s - 1], t[s + 1], &wr20, &wl20);
                bspline_span_weights(xv, t[s], t[s + 2], &wr21, &wl21);
                float b0 = a0 * wr20;
                float b1 = a0 * wl20 + a1 * wr21;
                float b2 = a1 * wl21;

                float wr30, wl30, wr31, wl31, wr32, wl32;
                bspline_span_weights(xv, t[s - 2], t[s + 1], &wr30, &wl30);
                bspline_span_weights(xv, t[s - 1], t[s + 2], &wr31, &wl31);
                bspline_span_weights(xv, t[s], t[s + 3], &wr32, &wl32);

                float* dst = out_b + (size_t)d * K + (s - 3);
                dst[0] = b0 * wr30;
                dst[1] = b0 * wl30 + b1 * wr31;
                dst[2] = b1 * wl31 + b2 * wr32;
                dst[3] = b2 * wl32;
            }
        }
    } else if (k == 2) {
        for (int32_t b = b_start; b < b_end; ++b) {
            const float* xb = x + (size_t)b * D_in;
            float* out_b = basis + (size_t)b * DK;
            for (int32_t d = 0; d < D_in; ++d) {
                float xv = xb[d];
                if (isnan(xv)) {
                    float* dst_nan = out_b + (size_t)d * K;
                    for (int32_t c = 0; c < K; ++c) dst_nan[c] = xv;
                    continue;
                }
                const float* t = grid + (size_t)d * grid_stride;
                if (!(xv >= t[2] && xv <= t[G + 2])) continue;
                int32_t s = find_span_fast(t, G, 2, xv);

                float n0, n1;
                bspline_span_weights(xv, t[s], t[s + 1], &n0, &n1);

                float wr0, wl0, wr1, wl1;
                bspline_span_weights(xv, t[s - 1], t[s + 1], &wr0, &wl0);
                bspline_span_weights(xv, t[s], t[s + 2], &wr1, &wl1);

                float* dst = out_b + (size_t)d * K + (s - 2);
                dst[0] = n0 * wr0;
                dst[1] = n0 * wl0 + n1 * wr1;
                dst[2] = n1 * wl1;
            }
        }
    } else if (k == 1) {
        for (int32_t b = b_start; b < b_end; ++b) {
            const float* xb = x + (size_t)b * D_in;
            float* out_b = basis + (size_t)b * DK;
            for (int32_t d = 0; d < D_in; ++d) {
                float xv = xb[d];
                if (isnan(xv)) {
                    float* dst_nan = out_b + (size_t)d * K;
                    for (int32_t c = 0; c < K; ++c) dst_nan[c] = xv;
                    continue;
                }
                const float* t = grid + (size_t)d * grid_stride;
                if (!(xv >= t[1] && xv <= t[G + 1])) continue;
                int32_t s = find_span_fast(t, G, 1, xv);
                float* dst = out_b + (size_t)d * K + (s - 1);
                bspline_span_weights(xv, t[s], t[s + 1], &dst[0], &dst[1]);
            }
        }
    } else {
        float N[16];
        for (int32_t b = b_start; b < b_end; ++b) {
            const float* xb = x + (size_t)b * D_in;
            float* out_b = basis + (size_t)b * DK;
            for (int32_t d = 0; d < D_in; ++d) {
                float xv = xb[d];
                if (isnan(xv)) {
                    float* dst_nan = out_b + (size_t)d * K;
                    for (int32_t c = 0; c < K; ++c) dst_nan[c] = xv;
                    continue;
                }
                const float* t = grid + (size_t)d * grid_stride;
                if (!(xv >= t[k] && xv <= t[G + k])) continue;
                int32_t s = find_span_fast(t, G, k, xv);
                N[0] = 1.0f;
                for (int32_t j = 1; j <= k; ++j) {
                    float saved = 0.0f;
                    for (int32_t r = 0; r < j; ++r) {
                        float nr = N[r];
                        float wr, wl;
                        bspline_span_weights(xv, t[s + 1 - j + r], t[s + r + 1], &wr, &wl);
                        N[r] = saved + nr * wr;
                        saved = nr * wl;
                    }
                    N[j] = saved;
                }
                float* dst = out_b + (size_t)d * K + (s - k);
                for (int32_t j = 0; j <= k; ++j) dst[j] = N[j];
            }
        }
    }
}

#if MLX_KANS_HAS_GCD
typedef struct {
    const float* x;
    const float* grid;
    float* basis;
    int32_t B, D_in, G, k, K, DK, grid_stride, chunk_b;
} bspline_fill_ctx_t;

static void bspline_fill_worker(void* raw_ctx, size_t idx) {
    const bspline_fill_ctx_t* c = (const bspline_fill_ctx_t*)raw_ctx;
    size_t b0_s = idx * (size_t)c->chunk_b;
    if (b0_s >= (size_t)c->B) return;
    size_t b1_s = b0_s + (size_t)c->chunk_b;
    if (b1_s > (size_t)c->B) b1_s = (size_t)c->B;
    amx_bspline_fill_rows(c->x, c->grid, c->basis, (int32_t)b0_s, (int32_t)b1_s, c->D_in, c->G, c->k, c->K, c->DK, c->grid_stride);
}
#endif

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
) {
    if (!x || !grid || !w_spl || !y || B <= 0 || D_in <= 0 || D_out <= 0 || G <= 0 ||
        k < 1 || k > 15 || G > INT32_MAX - 2 * k - 1 || !valid_base_act(base_act)) {
        return MLX_KANS_ERR_INVALID_ARG;
    }
    mlx_kans_status_t gst = mlx_kans_validate_bspline_grid(grid, D_in, G, k);
    if (gst != MLX_KANS_OK) {
        return gst;
    }

    const int32_t K = G + k;
    int32_t DK = 0;
    if (!mul_i32_checked(D_in, K, &DK)) {
        return MLX_KANS_ERR_INVALID_ARG;
    }
    const int32_t grid_stride = G + 2 * k + 1;

    /* Sparse NEON direct accumulation fast path for small B (skips ~70-85% zero work) */
    if (B <= 2 && K > k + 1) {
        float N[16];
        for (int32_t b = 0; b < B; ++b) {
            const float* xb = x + (size_t)b * D_in;
            float* yb = y + (size_t)b * D_out;
            memset(yb, 0, (size_t)D_out * sizeof(float));

            for (int32_t d = 0; d < D_in; ++d) {
                float xv = xb[d];
                if (isnan(xv)) {
                    for (int32_t o = 0; o < D_out; ++o) yb[o] += xv;
                    continue;
                }
                const float* t = grid + (size_t)d * grid_stride;
                if (!(xv >= t[k] && xv <= t[G + k])) continue;
                int32_t s = find_span_fast(t, G, k, xv);
                const float* w_base_d = w_spl + ((size_t)d * K + (size_t)(s - k)) * D_out;

                if (k == 3) {
                    float a0, a1;
                    bspline_span_weights(xv, t[s], t[s + 1], &a0, &a1);

                    float wr20, wl20, wr21, wl21;
                    bspline_span_weights(xv, t[s - 1], t[s + 1], &wr20, &wl20);
                    bspline_span_weights(xv, t[s], t[s + 2], &wr21, &wl21);
                    float b0 = a0 * wr20;
                    float b1 = a0 * wl20 + a1 * wr21;
                    float b2 = a1 * wl21;

                    float wr30, wl30, wr31, wl31, wr32, wl32;
                    bspline_span_weights(xv, t[s - 2], t[s + 1], &wr30, &wl30);
                    bspline_span_weights(xv, t[s - 1], t[s + 2], &wr31, &wl31);
                    bspline_span_weights(xv, t[s], t[s + 3], &wr32, &wl32);

                    float n0 = b0 * wr30;
                    float n1 = b0 * wl30 + b1 * wr31;
                    float n2 = b1 * wl31 + b2 * wr32;
                    float n3 = b2 * wl32;

                    const float* w0 = w_base_d;
                    const float* w1 = w0 + D_out;
                    const float* w2 = w1 + D_out;
                    const float* w3 = w2 + D_out;
                    int32_t o = 0;
#if MLX_KANS_USE_NEON
                    float32x4_t vn0 = vdupq_n_f32(n0);
                    float32x4_t vn1 = vdupq_n_f32(n1);
                    float32x4_t vn2 = vdupq_n_f32(n2);
                    float32x4_t vn3 = vdupq_n_f32(n3);
                    for (; o + 4 <= D_out; o += 4) {
                        float32x4_t acc = vld1q_f32(yb + o);
                        acc = vfmaq_f32(acc, vn0, vld1q_f32(w0 + o));
                        acc = vfmaq_f32(acc, vn1, vld1q_f32(w1 + o));
                        acc = vfmaq_f32(acc, vn2, vld1q_f32(w2 + o));
                        acc = vfmaq_f32(acc, vn3, vld1q_f32(w3 + o));
                        vst1q_f32(yb + o, acc);
                    }
#endif
                    for (; o < D_out; ++o) {
                        yb[o] += n0 * w0[o] + n1 * w1[o] + n2 * w2[o] + n3 * w3[o];
                    }
                } else {
                    N[0] = 1.0f;
                    for (int32_t j = 1; j <= k; ++j) {
                        float saved = 0.0f;
                        for (int32_t r = 0; r < j; ++r) {
                            float nr = N[r];
                            float wr, wl;
                            bspline_span_weights(xv, t[s + 1 - j + r], t[s + r + 1], &wr, &wl);
                            N[r] = saved + nr * wr;
                            saved = nr * wl;
                        }
                        N[j] = saved;
                    }
                    for (int32_t j = 0; j <= k; ++j) {
                        float nj = N[j];
                        const float* wj = w_base_d + (size_t)j * D_out;
                        int32_t o = 0;
#if MLX_KANS_USE_NEON
                        float32x4_t vnj = vdupq_n_f32(nj);
                        for (; o + 4 <= D_out; o += 4) {
                            vst1q_f32(yb + o, vfmaq_f32(vld1q_f32(yb + o), vnj, vld1q_f32(wj + o)));
                        }
#endif
                        for (; o < D_out; ++o) yb[o] = fmaf(nj, wj[o], yb[o]);
                    }
                }
            }
        }
        return add_base_and_bias_amx(x, w_base, bias, y, B, D_in, D_out, base_act);
    }

    if ((size_t)B > SIZE_MAX / (size_t)DK) {
        return MLX_KANS_ERR_ALLOC;
    }
    const size_t basis_elems = (size_t)B * (size_t)DK;

    float* basis = get_basis_scratch(basis_elems);
    if (!basis) return MLX_KANS_ERR_ALLOC;

#if MLX_KANS_HAS_GCD
    if (B >= 8 && (size_t)B * (size_t)D_in >= 4096) {
        int32_t n_tasks = (B < 8) ? B : 8;
        int32_t chunk_b = (int32_t)(((size_t)B + (size_t)n_tasks - 1) / (size_t)n_tasks);
        size_t actual_tasks = ((size_t)B + (size_t)chunk_b - 1) / (size_t)chunk_b;
        bspline_fill_ctx_t ctx = {x, grid, basis, B, D_in, G, k, K, DK, grid_stride, chunk_b};
        dispatch_apply_f(actual_tasks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx, bspline_fill_worker);
    } else
#endif
    {
        amx_bspline_fill_rows(x, grid, basis, 0, B, D_in, G, k, K, DK, grid_stride);
    }

    amx_sgemm(B, D_out, DK, basis, w_spl, y, 0.0f);
    return add_base_and_bias_amx(x, w_base, bias, y, B, D_in, D_out, base_act);
}

static void amx_rbf_fill_rows(
    const float* x,
    const float* centers,
    const float* inv_scale,
    float* basis,
    int32_t b_start,
    int32_t b_end,
    int32_t D_in,
    int32_t G,
    int32_t DG,
    int32_t mode,
    int32_t per_input_grid
) {
    for (int32_t b = b_start; b < b_end; ++b) {
        const float* xb = x + (size_t)b * D_in;
        float* ob = basis + (size_t)b * DG;
        for (int32_t d = 0; d < D_in; ++d) {
            float xv = xb[d];
            const float* c = per_input_grid ? (centers + (size_t)d * G) : centers;
            const float* s = per_input_grid ? (inv_scale + (size_t)d * G) : inv_scale;
            float* dst = ob + (size_t)d * G;

            if (mode == 0) {
                int32_t g = 0;
#if MLX_KANS_USE_NEON
                float32x4_t vx = vdupq_n_f32(xv);
                float32x4_t v88 = vdupq_n_f32(88.0f);
                for (; g + 4 <= G; g += 4) {
                    float32x4_t vu = vmulq_f32(vsubq_f32(vx, vld1q_f32(c + g)), vld1q_f32(s + g));
                    vst1q_f32(dst + g, vnegq_f32(vminq_f32(vmulq_f32(vu, vu), v88)));
                }
#endif
                for (; g < G; ++g) {
                    float u = (xv - c[g]) * s[g];
                    float u2 = u * u;
                    dst[g] = -(u2 > 88.0f ? 88.0f : u2);
                }
            } else {
                int32_t g = 0;
#if MLX_KANS_USE_NEON
                float32x4_t vx = vdupq_n_f32(xv);
                float32x4_t vlo = vdupq_n_f32(-20.0f);
                float32x4_t vhi = vdupq_n_f32(20.0f);
                for (; g + 4 <= G; g += 4) {
                    float32x4_t vu = vmulq_f32(vsubq_f32(vx, vld1q_f32(c + g)), vld1q_f32(s + g));
                    vst1q_f32(dst + g, vminq_f32(vmaxq_f32(vu, vlo), vhi));
                }
#endif
                for (; g < G; ++g) {
                    float u = (xv - c[g]) * s[g];
                    if (u > 20.0f) u = 20.0f;
                    if (u < -20.0f) u = -20.0f;
                    dst[g] = u;
                }
            }
        }
    }

    float* chunk_base = basis + (size_t)b_start * (size_t)DG;
    size_t chunk_total = (size_t)(b_end - b_start) * (size_t)DG;
#if MLX_KANS_HAS_ACCELERATE
    for (size_t off = 0; off < chunk_total; ) {
        int chunk = (chunk_total - off > (1u << 24)) ? (1 << 24) : (int)(chunk_total - off);
        if (mode == 0) {
            vvexpf(chunk_base + off, chunk_base + off, &chunk);
        } else {
            vvtanhf(chunk_base + off, chunk_base + off, &chunk);
        }
        off += (size_t)chunk;
    }
    if (mode != 0) {
        size_t i = 0;
#if MLX_KANS_USE_NEON
        float32x4_t v1 = vdupq_n_f32(1.0f);
        for (; i + 4 <= chunk_total; i += 4) {
            float32x4_t th = vld1q_f32(chunk_base + i);
            vst1q_f32(chunk_base + i, vmlsq_f32(v1, th, th));
        }
#endif
        for (; i < chunk_total; ++i) {
            float th = chunk_base[i];
            chunk_base[i] = 1.0f - th * th;
        }
    }
#else
    if (mode == 0) {
        for (size_t i = 0; i < chunk_total; ++i) chunk_base[i] = expf(chunk_base[i]);
    } else {
        for (size_t i = 0; i < chunk_total; ++i) {
            float th = tanhf(chunk_base[i]);
            chunk_base[i] = 1.0f - th * th;
        }
    }
#endif
}

#if MLX_KANS_HAS_GCD
typedef struct {
    const float* x;
    const float* centers;
    const float* inv_scale;
    float* basis;
    int32_t B, D_in, G, DG, mode, per_input_grid, chunk_b;
} rbf_fill_ctx_t;

static void rbf_fill_worker(void* raw_ctx, size_t idx) {
    const rbf_fill_ctx_t* c = (const rbf_fill_ctx_t*)raw_ctx;
    size_t b0_s = idx * (size_t)c->chunk_b;
    if (b0_s >= (size_t)c->B) return;
    size_t b1_s = b0_s + (size_t)c->chunk_b;
    if (b1_s > (size_t)c->B) b1_s = (size_t)c->B;
    amx_rbf_fill_rows(c->x, c->centers, c->inv_scale, c->basis, (int32_t)b0_s, (int32_t)b1_s, c->D_in, c->G, c->DG, c->mode, c->per_input_grid);
}
#endif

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
) {
    if (!x || !centers || !inv_scale || !w_rbf || !y ||
        B <= 0 || D_in <= 0 || D_out <= 0 || G <= 0 ||
        (mode != 0 && mode != 1) || !valid_base_act(base_act)) {
        return MLX_KANS_ERR_INVALID_ARG;
    }

    int32_t DG = 0;
    if (!mul_i32_checked(D_in, G, &DG)) {
        return MLX_KANS_ERR_INVALID_ARG;
    }
    if ((size_t)B > SIZE_MAX / (size_t)DG) {
        return MLX_KANS_ERR_ALLOC;
    }
    const size_t total = (size_t)B * (size_t)DG;
    float* basis = get_basis_scratch(total);
    if (!basis) return MLX_KANS_ERR_ALLOC;

#if MLX_KANS_HAS_GCD
    if (B >= 8 && total >= 32768) {
        int32_t n_tasks = (B < 8) ? B : 8;
        int32_t chunk_b = (int32_t)(((size_t)B + (size_t)n_tasks - 1) / (size_t)n_tasks);
        size_t actual_tasks = ((size_t)B + (size_t)chunk_b - 1) / (size_t)chunk_b;
        rbf_fill_ctx_t ctx = {x, centers, inv_scale, basis, B, D_in, G, DG, mode, per_input_grid, chunk_b};
        dispatch_apply_f(actual_tasks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx, rbf_fill_worker);
    } else
#endif
    {
        amx_rbf_fill_rows(x, centers, inv_scale, basis, 0, B, D_in, G, DG, mode, per_input_grid);
    }

    amx_sgemm(B, D_out, DG, basis, w_rbf, y, 0.0f);
    return add_base_and_bias_amx(x, w_base, bias, y, B, D_in, D_out, base_act);
}

static void amx_relukan_fill_rows(
    const float* x,
    float* basis,
    int32_t b_start,
    int32_t b_end,
    int32_t D_in,
    int32_t k,
    int32_t K,
    int32_t DK,
    float x_mid,
    float half_G,
    float inv_h,
    float inv_kp1,
    float min_pos,
    float max_pos
) {
    memset(
        basis + (size_t)b_start * (size_t)DK,
        0,
        (size_t)(b_end - b_start) * (size_t)DK * sizeof(float)
    );
    for (int32_t b = b_start; b < b_end; ++b) {
        const float* xb = x + (size_t)b * D_in;
        float* ob = basis + (size_t)b * DK;
        for (int32_t d = 0; d < D_in; ++d) {
            float xv = xb[d];
            if (isnan(xv)) {
                float* dst_nan = ob + (size_t)d * K;
                for (int32_t c = 0; c < K; ++c) dst_nan[c] = xv;
                continue;
            }
            float pos = fmaf(xv - x_mid, inv_h, half_G);
            if (!(pos > min_pos && pos < max_pos)) {
                continue;
            }
            int64_t i0 = (int64_t)floor((double)pos);
            int64_t i_start64 = (i0 > 0) ? i0 : 0;
            int64_t i_end64 = i0 + (int64_t)k;
            if (i_end64 > (int64_t)(K - 1)) i_end64 = (int64_t)(K - 1);
            if (i_start64 > i_end64) continue;
            int32_t i_start = (int32_t)i_start64;
            int32_t i_end = (int32_t)i_end64;
            float* dst = ob + (size_t)d * K;
            for (int32_t i = i_start; i <= i_end; ++i) {
                float t1 = ((float)(i + 1) - pos) * inv_kp1;
                float t2 = 1.0f - t1;
                if (t1 > 0.0f && t2 > 0.0f) {
                    float q = 4.0f * t1 * t2;
                    dst[i] = q * q;
                }
            }
        }
    }
}

#if MLX_KANS_HAS_GCD
typedef struct {
    const float* x;
    float* basis;
    int32_t B, D_in, k, K, DK, chunk_b;
    float x_mid, half_G, inv_h, inv_kp1, min_pos, max_pos;
} relukan_fill_ctx_t;

static void relukan_fill_worker(void* raw_ctx, size_t idx) {
    const relukan_fill_ctx_t* c = (const relukan_fill_ctx_t*)raw_ctx;
    size_t b0_s = idx * (size_t)c->chunk_b;
    if (b0_s >= (size_t)c->B) return;
    size_t b1_s = b0_s + (size_t)c->chunk_b;
    if (b1_s > (size_t)c->B) b1_s = (size_t)c->B;
    amx_relukan_fill_rows(
        c->x, c->basis, (int32_t)b0_s, (int32_t)b1_s, c->D_in, c->k, c->K, c->DK,
        c->x_mid, c->half_G, c->inv_h, c->inv_kp1, c->min_pos, c->max_pos
    );
}
#endif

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
) {
    if (!x || !w_relu || !y || B <= 0 || D_in <= 0 || D_out <= 0 || G <= 0 || k < 1 ||
        G > INT32_MAX - k || !isfinite(x_min) || !isfinite(x_max) || !(x_max > x_min) ||
        !valid_base_act(base_act)) {
        return MLX_KANS_ERR_INVALID_ARG;
    }

    const int32_t K = G + k;
    int32_t DK = 0;
    if (!mul_i32_checked(D_in, K, &DK)) {
        return MLX_KANS_ERR_INVALID_ARG;
    }
    const double h_d = ((double)x_max - (double)x_min) / (double)G;
    const float h = (float)h_d;
    const float inv_h = (float)(1.0 / h_d);
    const float inv_W = (float)(1.0 / ((double)(k + 1) * h_d));
    const float x_mid = (float)(0.5 * ((double)x_min + (double)x_max));
    const float inv_kp1 = 1.0f / (float)((int64_t)k + 1);
    if (!isfinite(h) || !(h >= FLT_MIN) || !isfinite(inv_h) || !(inv_h >= FLT_MIN) ||
        !isfinite(inv_W) || !(inv_W >= FLT_MIN) || !isfinite(x_mid) || !isfinite(inv_kp1)) {
        return MLX_KANS_ERR_INVALID_ARG;
    }
    const double supp_lo_d = fmax(-(double)FLT_MAX, (double)x_min - (double)k * h_d);
    const double supp_hi_d = fmin((double)FLT_MAX, (double)x_max + (double)k * h_d);
    const int use_lo = isfinite((float)supp_hi_d - x_min) && isfinite(x_min - (float)supp_lo_d);
    const float x_anchor = use_lo ? x_min : x_mid;
    const float u_anchor = use_lo ? 0.0f : (0.5f * (float)G);
    const float min_pos = -(float)((int64_t)k + 1);
    const float max_pos = (float)((int64_t)K + 1);

    /* Sparse NEON direct accumulation fast path for small B */
    if (B <= 2 && K > k + 1) {
        for (int32_t b = 0; b < B; ++b) {
            const float* xb = x + (size_t)b * D_in;
            float* yb = y + (size_t)b * D_out;
            memset(yb, 0, (size_t)D_out * sizeof(float));
            for (int32_t d = 0; d < D_in; ++d) {
                float xv = xb[d];
                if (isnan(xv)) {
                    for (int32_t o = 0; o < D_out; ++o) yb[o] += xv;
                    continue;
                }
                float pos = fmaf(xv - x_anchor, inv_h, u_anchor);
                if (!(pos > min_pos && pos < max_pos)) continue;
                int64_t i0 = (int64_t)floor((double)pos);
                int64_t i_start64 = (i0 > 0) ? i0 : 0;
                int64_t i_end64 = i0 + (int64_t)k;
                if (i_end64 > (int64_t)(K - 1)) i_end64 = (int64_t)(K - 1);
                if (i_start64 > i_end64) continue;
                int32_t i_start = (int32_t)i_start64;
                int32_t i_end = (int32_t)i_end64;
                const float* w_d = w_relu + (size_t)d * K * D_out;
                for (int32_t i = i_start; i <= i_end; ++i) {
                    float t1 = ((float)(i + 1) - pos) * inv_kp1;
                    float t2 = 1.0f - t1;
                    if (t1 > 0.0f && t2 > 0.0f) {
                        float q = 4.0f * t1 * t2;
                        float rv = q * q;
                        const float* wi = w_d + (size_t)i * D_out;
                        int32_t o = 0;
#if MLX_KANS_USE_NEON
                        float32x4_t vrv = vdupq_n_f32(rv);
                        for (; o + 4 <= D_out; o += 4) {
                            vst1q_f32(yb + o, vfmaq_f32(vld1q_f32(yb + o), vrv, vld1q_f32(wi + o)));
                        }
#endif
                        for (; o < D_out; ++o) yb[o] = fmaf(rv, wi[o], yb[o]);
                    }
                }
            }
        }
        return add_base_and_bias_amx(x, w_base, bias, y, B, D_in, D_out, base_act);
    }

    if ((size_t)B > SIZE_MAX / (size_t)DK) {
        return MLX_KANS_ERR_ALLOC;
    }
    const size_t total = (size_t)B * (size_t)DK;
    float* basis = get_basis_scratch(total);
    if (!basis) return MLX_KANS_ERR_ALLOC;

#if MLX_KANS_HAS_GCD
    if (B >= 8 && (size_t)B * (size_t)D_in >= 4096) {
        int32_t n_tasks = (B < 8) ? B : 8;
        int32_t chunk_b = (int32_t)(((size_t)B + (size_t)n_tasks - 1) / (size_t)n_tasks);
        size_t actual_tasks = ((size_t)B + (size_t)chunk_b - 1) / (size_t)chunk_b;
        relukan_fill_ctx_t ctx = {x, basis, B, D_in, k, K, DK, chunk_b, x_anchor, u_anchor, inv_h, inv_kp1, min_pos, max_pos};
        dispatch_apply_f(actual_tasks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx, relukan_fill_worker);
    } else
#endif
    {
        amx_relukan_fill_rows(x, basis, 0, B, D_in, k, K, DK, x_anchor, u_anchor, inv_h, inv_kp1, min_pos, max_pos);
    }

    amx_sgemm(B, D_out, DK, basis, w_relu, y, 0.0f);
    return add_base_and_bias_amx(x, w_base, bias, y, B, D_in, D_out, base_act);
}

static void amx_poly_fill_range(
    const float* x,
    float* u_buf,
    float* basis,
    size_t start,
    size_t end,
    int32_t degree,
    int32_t K,
    int32_t poly_type,
    float alpha,
    float beta,
    int32_t normalize,
    const float* jac_a1,
    const float* jac_a2,
    const float* jac_a3,
    const float* herm_a1,
    const float* herm_a2,
    float herm_s1
) {
    size_t count = end - start;
    if (poly_type == 0 || poly_type == 1 || poly_type == 2 || poly_type == 7) {
        float* u_ptr = u_buf + start;
        for (size_t i = 0; i < count; ++i) {
            float v = x[start + i];
            u_ptr[i] = (v > 20.0f) ? 20.0f : ((v < -20.0f) ? -20.0f : v);
        }
#if MLX_KANS_HAS_ACCELERATE
        for (size_t off = 0; off < count; ) {
            int chunk = (count - off > (1u << 24)) ? (1 << 24) : (int)(count - off);
            vvtanhf(u_ptr + off, u_ptr + off, &chunk);
            off += (size_t)chunk;
        }
#else
        for (size_t i = 0; i < count; ++i) u_ptr[i] = tanhf(u_ptr[i]);
#endif
    } else if (poly_type == 5) {
        float* u_ptr = u_buf + start;
        for (size_t i = 0; i < count; ++i) {
            float v = x[start + i];
            u_ptr[i] = (v > 20.0f) ? 20.0f : ((v < -40.0f) ? -40.0f : v);
        }
#if MLX_KANS_HAS_ACCELERATE
        for (size_t off = 0; off < count; ) {
            int chunk = (count - off > (1u << 24)) ? (1 << 24) : (int)(count - off);
            vvexpf(u_ptr + off, u_ptr + off, &chunk);
            vvlog1pf(u_ptr + off, u_ptr + off, &chunk);
            off += (size_t)chunk;
        }
#else
        for (size_t i = 0; i < count; ++i) u_ptr[i] = log1pf(expf(u_ptr[i]));
#endif
        for (size_t i = 0; i < count; ++i) {
            float v = x[start + i];
            if (v > 20.0f) u_ptr[i] = v;
            else if (v < -40.0f) u_ptr[i] = 0.0f;
        }
    } else if (poly_type == 6) {
        float* u_ptr = u_buf + start;
        for (size_t i = 0; i < count; ++i) {
            float v = x[start + i];
            float vc = (v > 40.0f) ? 40.0f : ((v < -40.0f) ? -40.0f : v);
            u_ptr[i] = -vc;
        }
#if MLX_KANS_HAS_ACCELERATE
        for (size_t off = 0; off < count; ) {
            int chunk = (count - off > (1u << 24)) ? (1 << 24) : (int)(count - off);
            vvexpf(u_ptr + off, u_ptr + off, &chunk);
            off += (size_t)chunk;
        }
#else
        for (size_t i = 0; i < count; ++i) u_ptr[i] = expf(u_ptr[i]);
#endif
        for (size_t i = 0; i < count; ++i) {
            u_ptr[i] = 1.0f / (1.0f + u_ptr[i]);
        }
    }

    size_t idx = start;
#if MLX_KANS_USE_NEON
    if (poly_type == 0 || poly_type == 1) {
        float32x4_t v1 = vdupq_n_f32(1.0f);
        for (; idx + 4 <= end; idx += 4) {
            float32x4_t vu = vld1q_f32(u_buf + idx);
            float32x4_t v2u = vaddq_f32(vu, vu);
            float32x4_t vp0 = v1;
            float32x4_t vp1 = (poly_type == 1) ? v2u : vu;
            float* o0 = basis + idx * (size_t)K;
            float* o1 = o0 + K;
            float* o2 = o1 + K;
            float* o3 = o2 + K;
            o0[0] = 1.0f; o1[0] = 1.0f; o2[0] = 1.0f; o3[0] = 1.0f;
            o0[1] = vgetq_lane_f32(vp1, 0);
            o1[1] = vgetq_lane_f32(vp1, 1);
            o2[1] = vgetq_lane_f32(vp1, 2);
            o3[1] = vgetq_lane_f32(vp1, 3);
            for (int32_t n = 2; n <= degree; ++n) {
                float32x4_t vpn = vfmaq_f32(vnegq_f32(vp0), v2u, vp1);
                o0[n] = vgetq_lane_f32(vpn, 0);
                o1[n] = vgetq_lane_f32(vpn, 1);
                o2[n] = vgetq_lane_f32(vpn, 2);
                o3[n] = vgetq_lane_f32(vpn, 3);
                vp0 = vp1;
                vp1 = vpn;
            }
        }
    } else if (poly_type == 2) {
        float32x4_t v1 = vdupq_n_f32(1.0f);
        float32x4_t v_half_amb = vdupq_n_f32(0.5f * (alpha - beta));
        float32x4_t v_half_abp2 = vdupq_n_f32(0.5f * ((alpha + 1.0f) + (beta + 1.0f)));
        for (; idx + 4 <= end; idx += 4) {
            float32x4_t vu = vld1q_f32(u_buf + idx);
            float32x4_t vp0 = v1;
            float32x4_t vp1 = vfmaq_f32(v_half_amb, v_half_abp2, vu);
            float* o0 = basis + idx * (size_t)K;
            float* o1 = o0 + K;
            float* o2 = o1 + K;
            float* o3 = o2 + K;
            o0[0] = 1.0f; o1[0] = 1.0f; o2[0] = 1.0f; o3[0] = 1.0f;
            o0[1] = vgetq_lane_f32(vp1, 0);
            o1[1] = vgetq_lane_f32(vp1, 1);
            o2[1] = vgetq_lane_f32(vp1, 2);
            o3[1] = vgetq_lane_f32(vp1, 3);
            for (int32_t n = 2; n <= degree; ++n) {
                float32x4_t va1 = vdupq_n_f32(jac_a1[n]);
                float32x4_t va2 = vdupq_n_f32(jac_a2[n]);
                float32x4_t va3 = vdupq_n_f32(jac_a3[n]);
                float32x4_t vc = vfmaq_f32(va1, va2, vu);
                float32x4_t vpn = vfmsq_f32(vmulq_f32(vc, vp1), va3, vp0);
                o0[n] = vgetq_lane_f32(vpn, 0);
                o1[n] = vgetq_lane_f32(vpn, 1);
                o2[n] = vgetq_lane_f32(vpn, 2);
                o3[n] = vgetq_lane_f32(vpn, 3);
                vp0 = vp1;
                vp1 = vpn;
            }
        }
    } else if (poly_type == 3 || poly_type == 4) {
        float32x4_t v1 = vdupq_n_f32(1.0f);
        float32x4_t vs1 = vdupq_n_f32(normalize ? herm_s1 : ((poly_type == 4) ? 2.0f : 1.0f));
        for (; idx + 4 <= end; idx += 4) {
            float32x4_t vx = vld1q_f32(x + idx);
            float32x4_t vp0 = v1;
            float32x4_t vp1 = vmulq_f32(vs1, vx);
            float* o0 = basis + idx * (size_t)K;
            float* o1 = o0 + K;
            float* o2 = o1 + K;
            float* o3 = o2 + K;
            o0[0] = 1.0f; o1[0] = 1.0f; o2[0] = 1.0f; o3[0] = 1.0f;
            o0[1] = vgetq_lane_f32(vp1, 0);
            o1[1] = vgetq_lane_f32(vp1, 1);
            o2[1] = vgetq_lane_f32(vp1, 2);
            o3[1] = vgetq_lane_f32(vp1, 3);
            if (normalize) {
                for (int32_t n = 2; n <= degree; ++n) {
                    float32x4_t vc1 = vmulq_f32(vdupq_n_f32(herm_a1[n]), vx);
                    float32x4_t vc2 = vdupq_n_f32(herm_a2[n]);
                    float32x4_t vpn = vfmsq_f32(vmulq_f32(vc1, vp1), vc2, vp0);
                    o0[n] = vgetq_lane_f32(vpn, 0);
                    o1[n] = vgetq_lane_f32(vpn, 1);
                    o2[n] = vgetq_lane_f32(vpn, 2);
                    o3[n] = vgetq_lane_f32(vpn, 3);
                    vp0 = vp1;
                    vp1 = vpn;
                }
            } else {
                float32x4_t vscale = (poly_type == 4) ? vaddq_f32(vx, vx) : vx;
                float mul_prev = (poly_type == 4) ? 2.0f : 1.0f;
                for (int32_t n = 2; n <= degree; ++n) {
                    float32x4_t vc2 = vdupq_n_f32(mul_prev * (float)(n - 1));
                    float32x4_t vpn = vfmsq_f32(vmulq_f32(vscale, vp1), vc2, vp0);
                    o0[n] = vgetq_lane_f32(vpn, 0);
                    o1[n] = vgetq_lane_f32(vpn, 1);
                    o2[n] = vgetq_lane_f32(vpn, 2);
                    o3[n] = vgetq_lane_f32(vpn, 3);
                    vp0 = vp1;
                    vp1 = vpn;
                }
            }
        }
    } else if (poly_type == 5) {
        float32x4_t v1pa = vdupq_n_f32(1.0f + alpha);
        float32x4_t vzero = vdupq_n_f32(0.0f);
        float32x4_t v174 = vdupq_n_f32(174.0f);
        for (; idx + 4 <= end; idx += 4) {
            float32x4_t vz = vld1q_f32(u_buf + idx);
            float32x4_t vp0;
            uint32x4_t oob = vdupq_n_u32(0);
            if (normalize) {
                oob = vcgtq_f32(vz, v174);
                float d0 = (u_buf[idx] > 174.0f) ? 0.0f : expf(-0.5f * u_buf[idx]);
                float d1 = (u_buf[idx + 1] > 174.0f) ? 0.0f : expf(-0.5f * u_buf[idx + 1]);
                float d2 = (u_buf[idx + 2] > 174.0f) ? 0.0f : expf(-0.5f * u_buf[idx + 2]);
                float d3 = (u_buf[idx + 3] > 174.0f) ? 0.0f : expf(-0.5f * u_buf[idx + 3]);
                float d_arr[4] = {d0, d1, d2, d3};
                vp0 = vld1q_f32(d_arr);
            } else {
                vp0 = vdupq_n_f32(1.0f);
            }
            float32x4_t vz_safe = vbslq_f32(oob, vzero, vz);
            float32x4_t vp1 = vmulq_f32(vsubq_f32(v1pa, vz_safe), vp0);
            float* o0 = basis + idx * (size_t)K;
            float* o1 = o0 + K;
            float* o2 = o1 + K;
            float* o3 = o2 + K;
            o0[0] = vgetq_lane_f32(vp0, 0);
            o1[0] = vgetq_lane_f32(vp0, 1);
            o2[0] = vgetq_lane_f32(vp0, 2);
            o3[0] = vgetq_lane_f32(vp0, 3);
            o0[1] = vgetq_lane_f32(vp1, 0);
            o1[1] = vgetq_lane_f32(vp1, 1);
            o2[1] = vgetq_lane_f32(vp1, 2);
            o3[1] = vgetq_lane_f32(vp1, 3);
            for (int32_t n = 2; n <= degree; ++n) {
                float fn = (float)n;
                float inv_n = 1.0f / fn;
                float32x4_t vc1 = vsubq_f32(vdupq_n_f32(2.0f * fn - 1.0f + alpha), vz_safe);
                float32x4_t vc2 = vdupq_n_f32(fn - 1.0f + alpha);
                float32x4_t vpn = vmulq_f32(vfmsq_f32(vmulq_f32(vc1, vp1), vc2, vp0), vdupq_n_f32(inv_n));
                o0[n] = vgetq_lane_f32(vpn, 0);
                o1[n] = vgetq_lane_f32(vpn, 1);
                o2[n] = vgetq_lane_f32(vpn, 2);
                o3[n] = vgetq_lane_f32(vpn, 3);
                vp0 = vp1;
                vp1 = vpn;
            }
        }
    } else if (poly_type == 6) {
        float32x4_t v1 = vdupq_n_f32(1.0f);
        float32x4_t vp[33];
        for (; idx + 4 <= end; idx += 4) {
            float32x4_t vu = vld1q_f32(u_buf + idx);
            float32x4_t vom = vsubq_f32(v1, vu);
            vp[0] = v1;
            for (int32_t n = 1; n <= degree; ++n) {
                vp[n] = vmulq_f32(vu, vp[n - 1]);
                for (int32_t i = n - 1; i >= 1; --i) {
                    vp[i] = vfmaq_f32(vmulq_f32(vu, vp[i - 1]), vom, vp[i]);
                }
                vp[0] = vmulq_f32(vom, vp[0]);
            }
            float* o0 = basis + idx * (size_t)K;
            float* o1 = o0 + K;
            float* o2 = o1 + K;
            float* o3 = o2 + K;
            for (int32_t n = 0; n <= degree; ++n) {
                o0[n] = vgetq_lane_f32(vp[n], 0);
                o1[n] = vgetq_lane_f32(vp[n], 1);
                o2[n] = vgetq_lane_f32(vp[n], 2);
                o3[n] = vgetq_lane_f32(vp[n], 3);
            }
        }
    } else if (poly_type == 7) {
        float32x4_t v1 = vdupq_n_f32(1.0f);
        float32x4_t v2lam = vdupq_n_f32(2.0f * alpha);
        for (; idx + 4 <= end; idx += 4) {
            float32x4_t vu = vld1q_f32(u_buf + idx);
            float32x4_t vp0 = v1;
            float32x4_t vp1 = vmulq_f32(v2lam, vu);
            float* o0 = basis + idx * (size_t)K;
            float* o1 = o0 + K;
            float* o2 = o1 + K;
            float* o3 = o2 + K;
            o0[0] = 1.0f; o1[0] = 1.0f; o2[0] = 1.0f; o3[0] = 1.0f;
            o0[1] = vgetq_lane_f32(vp1, 0);
            o1[1] = vgetq_lane_f32(vp1, 1);
            o2[1] = vgetq_lane_f32(vp1, 2);
            o3[1] = vgetq_lane_f32(vp1, 3);
            for (int32_t n = 2; n <= degree; ++n) {
                float32x4_t vc1 = vdupq_n_f32(jac_a2[n]);
                float32x4_t vc2 = vdupq_n_f32(jac_a3[n]);
                float32x4_t vpn = vfmsq_f32(vmulq_f32(vmulq_f32(vc1, vu), vp1), vc2, vp0);
                o0[n] = vgetq_lane_f32(vpn, 0);
                o1[n] = vgetq_lane_f32(vpn, 1);
                o2[n] = vgetq_lane_f32(vpn, 2);
                o3[n] = vgetq_lane_f32(vpn, 3);
                vp0 = vp1;
                vp1 = vpn;
            }
        }
    }
#endif
    for (; idx < end; ++idx) {
        float xv = x[idx];
        float* out = basis + idx * (size_t)K;

        if (poly_type == 0 || poly_type == 1) {
            float u = u_buf[idx];
            float two_u = 2.0f * u;
            float p0 = 1.0f;
            float p1 = (poly_type == 1) ? two_u : u;
            out[0] = p0;
            out[1] = p1;
            for (int32_t n = 2; n <= degree; ++n) {
                float pn = fmaf(two_u, p1, -p0);
                out[n] = pn;
                p0 = p1;
                p1 = pn;
            }
        } else if (poly_type == 2) {
            float u = u_buf[idx];
            float p0 = 1.0f;
            float ab_p2 = (alpha + 1.0f) + (beta + 1.0f);
            float p1 = fmaf(0.5f * ab_p2, u, 0.5f * (alpha - beta));
            out[0] = p0;
            out[1] = p1;
            for (int32_t n = 2; n <= degree; ++n) {
                float pn = fmaf(fmaf(jac_a2[n], u, jac_a1[n]), p1, -jac_a3[n] * p0);
                out[n] = pn;
                p0 = p1;
                p1 = pn;
            }
        } else if (poly_type == 3 || poly_type == 4) {
            if (normalize) {
                float p0 = 1.0f;
                float p1 = herm_s1 * xv;
                out[0] = p0;
                out[1] = p1;
                for (int32_t n = 2; n <= degree; ++n) {
                    float pn = fmaf(herm_a1[n] * xv, p1, -herm_a2[n] * p0);
                    out[n] = pn;
                    p0 = p1;
                    p1 = pn;
                }
            } else {
                float p0 = 1.0f;
                float p1 = (poly_type == 4) ? (2.0f * xv) : xv;
                out[0] = p0;
                out[1] = p1;
                for (int32_t n = 2; n <= degree; ++n) {
                    float fn_1 = (float)(n - 1);
                    float pn = (poly_type == 4)
                        ? (2.0f * xv * p1 - 2.0f * fn_1 * p0)
                        : (xv * p1 - fn_1 * p0);
                    out[n] = pn;
                    p0 = p1;
                    p1 = pn;
                }
            }
        } else if (poly_type == 5) {
            float z = u_buf[idx];
            if (normalize && z > 174.0f) {
                memset(out, 0, (size_t)(degree + 1) * sizeof(float));
            } else {
                float damp = normalize ? expf(-0.5f * z) : 1.0f;
                float p0 = damp;
                float p1 = (1.0f + alpha - z) * damp;
                out[0] = p0;
                out[1] = p1;
                for (int32_t n = 2; n <= degree; ++n) {
                    float fn = (float)n;
                    float pn = ((2.0f * fn - 1.0f + alpha - z) * p1 - (fn - 1.0f + alpha) * p0) / fn;
                    out[n] = pn;
                    p0 = p1;
                    p1 = pn;
                }
            }
        } else if (poly_type == 7) {
            float u = u_buf[idx];
            float p0 = 1.0f;
            float p1 = (2.0f * alpha) * u;
            out[0] = p0;
            out[1] = p1;
            for (int32_t n = 2; n <= degree; ++n) {
                float pn = fmaf(jac_a2[n] * u, p1, -jac_a3[n] * p0);
                out[n] = pn;
                p0 = p1;
                p1 = pn;
            }
        } else {
            float u = u_buf[idx];
            float om = 1.0f - u;
            out[0] = 1.0f;
            for (int32_t n = 1; n <= degree; ++n) {
                out[n] = u * out[n - 1];
                for (int32_t i = n - 1; i >= 1; --i) {
                    out[i] = fmaf(om, out[i], u * out[i - 1]);
                }
                out[0] = om * out[0];
            }
        }
    }
}

#if MLX_KANS_HAS_GCD
typedef struct {
    const float* x;
    float* u_buf;
    float* basis;
    size_t n_in, chunk;
    int32_t degree, K, poly_type, normalize;
    float alpha, beta, herm_s1;
    const float* jac_a1;
    const float* jac_a2;
    const float* jac_a3;
    const float* herm_a1;
    const float* herm_a2;
} poly_fill_ctx_t;

static void poly_fill_worker(void* raw_ctx, size_t idx) {
    const poly_fill_ctx_t* c = (const poly_fill_ctx_t*)raw_ctx;
    size_t s = idx * c->chunk;
    if (s >= c->n_in) return;
    size_t e = s + c->chunk;
    if (e > c->n_in) e = c->n_in;
    amx_poly_fill_range(
        c->x, c->u_buf, c->basis, s, e, c->degree, c->K, c->poly_type,
        c->alpha, c->beta, c->normalize, c->jac_a1, c->jac_a2, c->jac_a3,
        c->herm_a1, c->herm_a2, c->herm_s1
    );
}
#endif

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
) {
    if (!x || !w_poly || !y || B <= 0 || D_in <= 0 || D_out <= 0 ||
        degree < 1 || degree > 32 || poly_type < 0 || poly_type > 7 ||
        !isfinite(alpha) || !isfinite(beta) || !valid_base_act(base_act)) {
        return MLX_KANS_ERR_INVALID_ARG;
    }
    if (poly_type == 2) {
        float ap1 = alpha + 1.0f;
        float bp1 = beta + 1.0f;
        if (alpha <= -1.0f || beta <= -1.0f ||
            !isfinite((ap1 + bp1) + 64.0f) || !isfinite(alpha - beta)) {
            return MLX_KANS_ERR_INVALID_ARG;
        }
    }
    if (poly_type == 5 && alpha <= -1.0f) {
        return MLX_KANS_ERR_INVALID_ARG;
    }
    if (poly_type == 7 && (alpha <= -0.5f || alpha == 0.0f || !isfinite(2.0f * alpha + 64.0f))) {
        return MLX_KANS_ERR_INVALID_ARG;
    }

    const int32_t K = degree + 1;
    int32_t DK = 0;
    if (!mul_i32_checked(D_in, K, &DK)) {
        return MLX_KANS_ERR_INVALID_ARG;
    }
    if ((size_t)B > SIZE_MAX / (size_t)DK) {
        return MLX_KANS_ERR_ALLOC;
    }
    const size_t total = (size_t)B * (size_t)DK;
    float* basis = get_basis_scratch(total);
    if (!basis) return MLX_KANS_ERR_ALLOC;

    const size_t n_in = (size_t)B * (size_t)D_in;

    float* u_buf = NULL;
    if (poly_type == 0 || poly_type == 1 || poly_type == 2 || poly_type == 5 || poly_type == 6 || poly_type == 7) {
        u_buf = get_act_scratch(n_in);
        if (!u_buf) return MLX_KANS_ERR_ALLOC;
    }

    float jac_a1[33], jac_a2[33], jac_a3[33];
    float herm_a1[33], herm_a2[33];
    float herm_s1 = 1.0f;
    if (poly_type == 2) {
        double da = (double)alpha, db = (double)beta;
        double dab = da + db;
        double da2_b2 = (da - db) * dab;
        for (int32_t n = 2; n <= degree; ++n) {
            double fn = (double)n;
            double s = 2.0 * fn + dab;
            double den_base = 2.0 * fn * (fn + dab);
            double c0 = den_base * (s - 2.0);
            jac_a1[n] = (float)(((s - 1.0) * da2_b2) / c0);
            jac_a2[n] = (float)(((s - 1.0) * s) / den_base);
            jac_a3[n] = (float)((2.0 * (fn + da - 1.0) * (fn + db - 1.0) * s) / c0);
        }
    } else if ((poly_type == 3 || poly_type == 4) && normalize) {
        float mul_f = (poly_type == 4) ? 2.0f : 1.0f;
        herm_s1 = sqrtf(mul_f);
        for (int32_t n = 2; n <= degree; ++n) {
            float fn = (float)n;
            herm_a1[n] = sqrtf(mul_f / fn);
            herm_a2[n] = sqrtf((fn - 1.0f) / fn);
        }
    } else if (poly_type == 7) {
        double dlam = (double)alpha;
        for (int32_t n = 2; n <= degree; ++n) {
            double fn = (double)n;
            jac_a2[n] = (float)((2.0 * (fn + dlam - 1.0)) / fn);
            jac_a3[n] = (float)((fn + 2.0 * dlam - 2.0) / fn);
        }
    }

#if MLX_KANS_HAS_GCD
    if (n_in >= 8192) {
        size_t chunk = (n_in + 7) / 8;
        size_t actual_tasks = (n_in + chunk - 1) / chunk;
        poly_fill_ctx_t ctx = {
            x, u_buf, basis, n_in, chunk, degree, K, poly_type, normalize,
            alpha, beta, herm_s1, jac_a1, jac_a2, jac_a3, herm_a1, herm_a2
        };
        dispatch_apply_f(actual_tasks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx, poly_fill_worker);
    } else
#endif
    {
        amx_poly_fill_range(
            x, u_buf, basis, 0, n_in, degree, K, poly_type,
            alpha, beta, normalize, jac_a1, jac_a2, jac_a3, herm_a1, herm_a2, herm_s1
        );
    }

    amx_sgemm(B, D_out, DK, basis, w_poly, y, 0.0f);
    return add_base_and_bias_amx(x, w_base, bias, y, B, D_in, D_out, base_act);
}

static void amx_fourier_fill_range(
    const float* x,
    float* s_all,
    float* c_all,
    float* basis,
    size_t start,
    size_t end,
    int32_t G,
    int32_t twoG
) {
#if MLX_KANS_HAS_ACCELERATE
    size_t count = end - start;
    for (size_t off = 0; off < count; ) {
        int chunk = (count - off > (1u << 24)) ? (1 << 24) : (int)(count - off);
        vvsincosf(s_all + start + off, c_all + start + off, x + start + off, &chunk);
        off += (size_t)chunk;
    }
    size_t idx = start;
#if MLX_KANS_USE_NEON
    for (; idx + 4 <= end; idx += 4) {
        float32x4_t vs1 = vld1q_f32(s_all + idx);
        float32x4_t vc1 = vld1q_f32(c_all + idx);
        float32x4_t vck = vc1;
        float32x4_t vsk = vs1;
        float* oc0 = basis + idx * (size_t)twoG;
        float* oc1 = oc0 + twoG;
        float* oc2 = oc1 + twoG;
        float* oc3 = oc2 + twoG;
        float* os0 = oc0 + G;
        float* os1 = oc1 + G;
        float* os2 = oc2 + G;
        float* os3 = oc3 + G;
        oc0[0] = vgetq_lane_f32(vck, 0); oc1[0] = vgetq_lane_f32(vck, 1);
        oc2[0] = vgetq_lane_f32(vck, 2); oc3[0] = vgetq_lane_f32(vck, 3);
        os0[0] = vgetq_lane_f32(vsk, 0); os1[0] = vgetq_lane_f32(vsk, 1);
        os2[0] = vgetq_lane_f32(vsk, 2); os3[0] = vgetq_lane_f32(vsk, 3);
        for (int32_t k = 1; k < G; ++k) {
            float32x4_t vnc = vfmsq_f32(vmulq_f32(vck, vc1), vsk, vs1);
            float32x4_t vns = vfmaq_f32(vmulq_f32(vsk, vc1), vck, vs1);
            vck = vnc;
            vsk = vns;
            oc0[k] = vgetq_lane_f32(vck, 0); oc1[k] = vgetq_lane_f32(vck, 1);
            oc2[k] = vgetq_lane_f32(vck, 2); oc3[k] = vgetq_lane_f32(vck, 3);
            os0[k] = vgetq_lane_f32(vsk, 0); os1[k] = vgetq_lane_f32(vsk, 1);
            os2[k] = vgetq_lane_f32(vsk, 2); os3[k] = vgetq_lane_f32(vsk, 3);
        }
    }
#endif
    for (; idx < end; ++idx) {
        float s1 = s_all[idx];
        float c1 = c_all[idx];
        float* out_c = basis + idx * (size_t)twoG;
        float* out_s = out_c + G;
        float ck = c1, sk = s1;
        out_c[0] = ck;
        out_s[0] = sk;
        for (int32_t k = 1; k < G; ++k) {
            float nc = fmaf(ck, c1, -sk * s1);
            float ns = fmaf(sk, c1, ck * s1);
            ck = nc;
            sk = ns;
            out_c[k] = ck;
            out_s[k] = sk;
        }
    }
#else
    (void)s_all;
    (void)c_all;
    for (size_t idx = start; idx < end; ++idx) {
        float xv = x[idx];
        float s1 = sinf(xv);
        float c1 = cosf(xv);
        float* out_c = basis + idx * (size_t)twoG;
        float* out_s = out_c + G;
        float ck = c1, sk = s1;
        out_c[0] = ck;
        out_s[0] = sk;
        for (int32_t k = 1; k < G; ++k) {
            float nc = ck * c1 - sk * s1;
            float ns = sk * c1 + ck * s1;
            ck = nc;
            sk = ns;
            out_c[k] = ck;
            out_s[k] = sk;
        }
    }
#endif
}

#if MLX_KANS_HAS_GCD
typedef struct {
    const float* x;
    float* s_all;
    float* c_all;
    float* basis;
    size_t n_in, chunk;
    int32_t G, twoG;
} fourier_fill_ctx_t;

static void fourier_fill_worker(void* raw_ctx, size_t idx) {
    const fourier_fill_ctx_t* c = (const fourier_fill_ctx_t*)raw_ctx;
    size_t s = idx * c->chunk;
    if (s >= c->n_in) return;
    size_t e = s + c->chunk;
    if (e > c->n_in) e = c->n_in;
    amx_fourier_fill_range(c->x, c->s_all, c->c_all, c->basis, s, e, c->G, c->twoG);
}
#endif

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
) {
    if (!x || !w_fourier || !y || B <= 0 || D_in <= 0 || D_out <= 0 || G <= 0 ||
        G > INT32_MAX / 2 || !valid_base_act(base_act)) {
        return MLX_KANS_ERR_INVALID_ARG;
    }

    const int32_t twoG = 2 * G;
    int32_t D2G = 0;
    if (!mul_i32_checked(D_in, twoG, &D2G)) {
        return MLX_KANS_ERR_INVALID_ARG;
    }
    if ((size_t)B > SIZE_MAX / (size_t)D2G) {
        return MLX_KANS_ERR_ALLOC;
    }
    const size_t n_in = (size_t)B * (size_t)D_in;
    const size_t total = (size_t)B * (size_t)D2G;

    float* basis = get_basis_scratch(total);
    if (!basis) return MLX_KANS_ERR_ALLOC;

    float* s_all = NULL;
    float* c_all = NULL;
#if MLX_KANS_HAS_ACCELERATE
    float* sc_buf = get_act_scratch(2 * n_in);
    if (!sc_buf) return MLX_KANS_ERR_ALLOC;
    s_all = sc_buf;
    c_all = sc_buf + n_in;
#endif

#if MLX_KANS_HAS_GCD
    if (n_in >= 8192) {
        size_t chunk = (n_in + 7) / 8;
        size_t actual_tasks = (n_in + chunk - 1) / chunk;
        fourier_fill_ctx_t ctx = {x, s_all, c_all, basis, n_in, chunk, G, twoG};
        dispatch_apply_f(actual_tasks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx, fourier_fill_worker);
    } else
#endif
    {
        amx_fourier_fill_range(x, s_all, c_all, basis, 0, n_in, G, twoG);
    }

    amx_sgemm(B, D_out, D2G, basis, w_fourier, y, 0.0f);
    return add_base_and_bias_amx(x, w_base, bias, y, B, D_in, D_out, base_act);
}

static void amx_rational_fill_rows(
    const float* x,
    const float* a,
    const float* b,
    float* h,
    int32_t b_start,
    int32_t b_end,
    int32_t D_in,
    int32_t num_groups,
    int32_t group_size,
    int32_t m_deg,
    int32_t n_deg
) {
    for (int32_t row = b_start; row < b_end; ++row) {
        const float* xr = x + (size_t)row * D_in;
        float* hr = h + (size_t)row * D_in;
        for (int32_t g = 0; g < num_groups; ++g) {
            const float* ag = a + (size_t)g * ((size_t)m_deg + 1);
            const float* bg = b + (size_t)g * n_deg;
            int32_t d_start = g * group_size;
            int32_t d_end = (g == num_groups - 1) ? D_in : (d_start + group_size);
            int32_t d = d_start;
#if MLX_KANS_USE_NEON && defined(__aarch64__)
            float32x4_t vone = vdupq_n_f32(1.0f);
            for (; d + 4 <= d_end; d += 4) {
                float32x4_t vx = vld1q_f32(xr + d);
                float32x4_t vP = vdupq_n_f32(ag[m_deg]);
                for (int32_t i = m_deg - 1; i >= 0; --i) {
                    vP = vfmaq_f32(vdupq_n_f32(ag[i]), vP, vx);
                }
                float32x4_t vS = vdupq_n_f32(bg[n_deg - 1]);
                for (int32_t j = n_deg - 2; j >= 0; --j) {
                    vS = vfmaq_f32(vdupq_n_f32(bg[j]), vS, vx);
                }
                vS = vmulq_f32(vS, vx);
                vst1q_f32(hr + d, vdivq_f32(vP, vaddq_f32(vone, vabsq_f32(vS))));
            }
#endif
            for (; d < d_end; ++d) {
                float xv = xr[d];
                float P = ag[m_deg];
                for (int32_t i = m_deg - 1; i >= 0; --i) {
                    P = fmaf(P, xv, ag[i]);
                }
                float S = bg[n_deg - 1];
                for (int32_t j = n_deg - 2; j >= 0; --j) {
                    S = fmaf(S, xv, bg[j]);
                }
                S *= xv;
                hr[d] = P / (1.0f + fabsf(S));
            }
        }
    }
}

#if MLX_KANS_HAS_GCD
typedef struct {
    const float* x;
    const float* a;
    const float* b;
    float* h;
    int32_t B, D_in, num_groups, group_size, m_deg, n_deg, chunk_b;
} rational_fill_ctx_t;

static void rational_fill_worker(void* raw_ctx, size_t idx) {
    const rational_fill_ctx_t* c = (const rational_fill_ctx_t*)raw_ctx;
    size_t b0_s = idx * (size_t)c->chunk_b;
    if (b0_s >= (size_t)c->B) return;
    size_t b1_s = b0_s + (size_t)c->chunk_b;
    if (b1_s > (size_t)c->B) b1_s = (size_t)c->B;
    amx_rational_fill_rows(
        c->x, c->a, c->b, c->h, (int32_t)b0_s, (int32_t)b1_s,
        c->D_in, c->num_groups, c->group_size, c->m_deg, c->n_deg
    );
}
#endif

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
) {
    if (!x || !a || !b || !weight || !y ||
        B <= 0 || D_in <= 0 || D_out <= 0 ||
        num_groups <= 0 || num_groups > D_in || m_deg < 1 || m_deg > INT32_MAX - 1 || n_deg < 1) {
        return MLX_KANS_ERR_INVALID_ARG;
    }

    const size_t n_in = (size_t)B * (size_t)D_in;
    float* h = get_basis_scratch(n_in);
    if (!h) return MLX_KANS_ERR_ALLOC;

    const int32_t group_size = D_in / num_groups;

#if MLX_KANS_HAS_GCD
    if (B >= 8 && n_in >= 16384) {
        int32_t n_tasks = (B < 8) ? B : 8;
        int32_t chunk_b = (int32_t)(((size_t)B + (size_t)n_tasks - 1) / (size_t)n_tasks);
        size_t actual_tasks = ((size_t)B + (size_t)chunk_b - 1) / (size_t)chunk_b;
        rational_fill_ctx_t ctx = {x, a, b, h, B, D_in, num_groups, group_size, m_deg, n_deg, chunk_b};
        dispatch_apply_f(actual_tasks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx, rational_fill_worker);
    } else
#endif
    {
        amx_rational_fill_rows(x, a, b, h, 0, B, D_in, num_groups, group_size, m_deg, n_deg);
    }

    amx_sgemm(B, D_out, D_in, h, weight, y, 0.0f);
    return add_base_and_bias_amx(x, NULL, bias, y, B, D_in, D_out, 0);
}

static void amx_lut_rows(
    const float* x,
    const float* lut,
    const float* bias,
    float* y,
    int32_t b_start,
    int32_t b_end,
    int32_t D_in,
    int32_t D_out,
    int32_t lut_size,
    float x_mid,
    float scale,
    float half_max_u,
    float max_u,
    int32_t max_i,
    size_t d_stride,
    int32_t interp
) {
    for (int32_t b = b_start; b < b_end; ++b) {
        float* yb = y + (size_t)b * D_out;
        if (bias) {
            memcpy(yb, bias, (size_t)D_out * sizeof(float));
        } else {
            memset(yb, 0, (size_t)D_out * sizeof(float));
        }
    }

    /* Loop d outer, b inner so each lut[d] slice stays hot in L2 cache across all rows.
     * Precompute 16-row micro-batches of (idx, t) and prefetch the next row's LUT slice. */
    int32_t idx_blk[16];
    float t_blk[16];
    for (int32_t d = 0; d < D_in; ++d) {
        const float* lut_d = lut + (size_t)d * d_stride;
        for (int32_t b0 = b_start; b0 < b_end; b0 += 16) {
            int32_t bn = (b0 + 16 <= b_end) ? 16 : (b_end - b0);
            for (int32_t j = 0; j < bn; ++j) {
                float xv = x[(size_t)(b0 + j) * D_in + d];
                float u = fmaf(xv - x_mid, scale, half_max_u);
                if (isnan(u)) {
                    idx_blk[j] = -1;
                    t_blk[j] = 0.0f;
                } else {
                    if (u < 0.0f) u = 0.0f;
                    if (u > max_u) u = max_u;
                    int32_t idx = (int32_t)u;
                    if (idx < 0) idx = 0;
                    if (idx > max_i) idx = max_i;
                    idx_blk[j] = idx;
                    t_blk[j] = u - (float)idx;
                }
            }
            for (int32_t j = 0; j < bn; ++j) {
                float* yb = y + (size_t)(b0 + j) * D_out;
                int32_t idx = idx_blk[j];
                if (idx < 0) {
                    for (int32_t o = 0; o < D_out; ++o) yb[o] = NAN;
                    continue;
                }
#if defined(__GNUC__) || defined(__clang__)
                if (j + 1 < bn && idx_blk[j + 1] >= 0) {
                    const float* next_r0 = lut_d + (size_t)idx_blk[j + 1] * D_out;
                    __builtin_prefetch(next_r0, 0, 1);
                    __builtin_prefetch(next_r0 + D_out, 0, 1);
                }
#endif
                float t = t_blk[j];

                if (interp == 0) {
                    const float* r0 = lut_d + (size_t)idx * D_out;
                    const float* r1 = r0 + D_out;
                    float om_t = 1.0f - t;
                    int32_t o = 0;
#if MLX_KANS_USE_NEON
                    float32x4_t vt = vdupq_n_f32(t);
                    float32x4_t vom = vdupq_n_f32(om_t);
                    for (; o + 8 <= D_out; o += 8) {
                        float32x4_t acca = vfmaq_f32(vld1q_f32(yb + o), vom, vld1q_f32(r0 + o));
                        float32x4_t accb = vfmaq_f32(vld1q_f32(yb + o + 4), vom, vld1q_f32(r0 + o + 4));
                        vst1q_f32(yb + o, vfmaq_f32(acca, vt, vld1q_f32(r1 + o)));
                        vst1q_f32(yb + o + 4, vfmaq_f32(accb, vt, vld1q_f32(r1 + o + 4)));
                    }
                    for (; o + 4 <= D_out; o += 4) {
                        float32x4_t acc = vfmaq_f32(vld1q_f32(yb + o), vom, vld1q_f32(r0 + o));
                        vst1q_f32(yb + o, vfmaq_f32(acc, vt, vld1q_f32(r1 + o)));
                    }
#endif
                    for (; o < D_out; ++o) {
                        yb[o] = fmaf(t, r1[o], fmaf(om_t, r0[o], yb[o]));
                    }
                } else {
                    int32_t i0 = (idx > 0) ? (idx - 1) : 0;
                    int32_t i1 = idx;
                    int32_t i2 = idx + 1;
                    int32_t i3 = (idx + 2 < lut_size) ? (idx + 2) : (lut_size - 1);

                    float t2 = t * t;
                    float t3 = t2 * t;
                    float w0 = 0.5f * (-t + 2.0f * t2 - t3);
                    float w1 = 0.5f * (2.0f - 5.0f * t2 + 3.0f * t3);
                    float w2 = 0.5f * (t + 4.0f * t2 - 3.0f * t3);
                    float w3 = 0.5f * (-t2 + t3);

                    const float* r0 = lut_d + (size_t)i0 * D_out;
                    const float* r1 = lut_d + (size_t)i1 * D_out;
                    const float* r2 = lut_d + (size_t)i2 * D_out;
                    const float* r3 = lut_d + (size_t)i3 * D_out;

                    int32_t o = 0;
#if MLX_KANS_USE_NEON
                    float32x4_t vw0 = vdupq_n_f32(w0);
                    float32x4_t vw1 = vdupq_n_f32(w1);
                    float32x4_t vw2 = vdupq_n_f32(w2);
                    float32x4_t vw3 = vdupq_n_f32(w3);
                    for (; o + 8 <= D_out; o += 8) {
                        float32x4_t acca = vld1q_f32(yb + o);
                        float32x4_t accb = vld1q_f32(yb + o + 4);
                        acca = vfmaq_f32(acca, vw0, vld1q_f32(r0 + o));
                        accb = vfmaq_f32(accb, vw0, vld1q_f32(r0 + o + 4));
                        acca = vfmaq_f32(acca, vw1, vld1q_f32(r1 + o));
                        accb = vfmaq_f32(accb, vw1, vld1q_f32(r1 + o + 4));
                        acca = vfmaq_f32(acca, vw2, vld1q_f32(r2 + o));
                        accb = vfmaq_f32(accb, vw2, vld1q_f32(r2 + o + 4));
                        acca = vfmaq_f32(acca, vw3, vld1q_f32(r3 + o));
                        accb = vfmaq_f32(accb, vw3, vld1q_f32(r3 + o + 4));
                        vst1q_f32(yb + o, acca);
                        vst1q_f32(yb + o + 4, accb);
                    }
                    for (; o + 4 <= D_out; o += 4) {
                        float32x4_t acc = vld1q_f32(yb + o);
                        acc = vfmaq_f32(acc, vw0, vld1q_f32(r0 + o));
                        acc = vfmaq_f32(acc, vw1, vld1q_f32(r1 + o));
                        acc = vfmaq_f32(acc, vw2, vld1q_f32(r2 + o));
                        acc = vfmaq_f32(acc, vw3, vld1q_f32(r3 + o));
                        vst1q_f32(yb + o, acc);
                    }
#endif
                    for (; o < D_out; ++o) {
                        yb[o] += w0 * r0[o] + w1 * r1[o] + w2 * r2[o] + w3 * r3[o];
                    }
                }
            }
        }
    }
}

#if MLX_KANS_HAS_GCD
typedef struct {
    const float* x;
    const float* lut;
    const float* bias;
    float* y;
    int32_t B, D_in, D_out, lut_size, max_i, interp, chunk_b;
    float x_mid, scale, half_max_u, max_u;
    size_t d_stride;
} lut_worker_ctx_t;

static void lut_rows_worker(void* raw_ctx, size_t idx) {
    const lut_worker_ctx_t* c = (const lut_worker_ctx_t*)raw_ctx;
    size_t b0_s = idx * (size_t)c->chunk_b;
    if (b0_s >= (size_t)c->B) return;
    size_t b1_s = b0_s + (size_t)c->chunk_b;
    if (b1_s > (size_t)c->B) b1_s = (size_t)c->B;
    amx_lut_rows(
        c->x, c->lut, c->bias, c->y, (int32_t)b0_s, (int32_t)b1_s,
        c->D_in, c->D_out, c->lut_size,
        c->x_mid, c->scale, c->half_max_u, c->max_u, c->max_i, c->d_stride, c->interp
    );
}
#endif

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
) {
    if (!x || !lut || !y || B <= 0 || D_in <= 0 || D_out <= 0 || lut_size < 2 ||
        lut_size > (1 << 24) + 1 ||
        !isfinite(x_min) || !isfinite(x_max) || !(x_max > x_min) ||
        (interp != 0 && interp != 1)) {
        return MLX_KANS_ERR_INVALID_ARG;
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
    const int32_t max_i = lut_size - 2;
    const size_t d_stride = (size_t)lut_size * (size_t)D_out;

#if MLX_KANS_HAS_GCD
    if (B >= 4 && (size_t)B * (size_t)D_in * (size_t)D_out >= 131072) {
        int32_t n_tasks = (B < 8) ? B : 8;
        int32_t chunk_b = (int32_t)(((size_t)B + (size_t)n_tasks - 1) / (size_t)n_tasks);
        size_t actual_tasks = ((size_t)B + (size_t)chunk_b - 1) / (size_t)chunk_b;
        lut_worker_ctx_t ctx = {
            x, lut, bias, y, B, D_in, D_out, lut_size, max_i, interp, chunk_b,
            x_anchor, scale, u_anchor, max_u, d_stride
        };
        dispatch_apply_f(actual_tasks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx, lut_rows_worker);
        return MLX_KANS_OK;
    }
#endif

    amx_lut_rows(x, lut, bias, y, 0, B, D_in, D_out, lut_size, x_anchor, scale, u_anchor, max_u, max_i, d_stride, interp);
    return MLX_KANS_OK;
}

#if MLX_KANS_HAS_ACCELERATE
static int amx_wav_tiled_rows(
    const float* x,
    const float* w_wav,
    const float* mu,
    const float* scale,
    float* y,
    int32_t b_start,
    int32_t b_end,
    int32_t D_in,
    int32_t D_out,
    int32_t wavelet,
    int32_t tile_d,
    size_t max_tile_E
) {
    const float two_pi = 6.283185307179586f;
    float* inv_s = get_act_scratch(max_tile_E);
    float* work = inv_s ? get_basis_scratch(2 * max_tile_E) : NULL;
    if (!inv_s || !work) return 0;

    memset(y + (size_t)b_start * (size_t)D_out, 0, (size_t)(b_end - b_start) * (size_t)D_out * sizeof(float));

    float* buf0 = work;
    float* buf1 = work + max_tile_E;

    for (int32_t d0 = 0; d0 < D_in; d0 += tile_d) {
        int32_t d1 = (d0 + tile_d < D_in) ? (d0 + tile_d) : D_in;
        int32_t cur_d = d1 - d0;
        size_t tile_E = (size_t)cur_d * (size_t)D_out;
        const float* sc_tile = scale + (size_t)d0 * D_out;
        const float* mu_tile = mu + (size_t)d0 * D_out;
        const float* w_tile = w_wav + (size_t)d0 * D_out;

        size_t e = 0;
#if MLX_KANS_USE_NEON && defined(__aarch64__)
        float32x4_t veps_p = vdupq_n_f32(1e-5f);
        float32x4_t veps_n = vdupq_n_f32(-1e-5f);
        float32x4_t vzero_s = vdupq_n_f32(0.0f);
        float32x4_t vone_s = vdupq_n_f32(1.0f);
        for (; e + 4 <= tile_E; e += 4) {
            float32x4_t vs = vld1q_f32(sc_tile + e);
            uint32x4_t is_nan = vmvnq_u32(vceqq_f32(vs, vs));
            uint32x4_t big = vcgtq_f32(vabsq_f32(vs), veps_p);
            uint32x4_t nonneg = vcgeq_f32(vs, vzero_s);
            float32x4_t clamp_s = vbslq_f32(nonneg, veps_p, veps_n);
            float32x4_t s_safe = vbslq_f32(big, vs, clamp_s);
            float32x4_t rcp = vdivq_f32(vone_s, s_safe);
            vst1q_f32(inv_s + e, vbslq_f32(is_nan, vs, rcp));
        }
#endif
        for (; e < tile_E; ++e) {
            float s = sc_tile[e];
            if (isnan(s)) {
                inv_s[e] = s;
            } else {
                float abs_s = fabsf(s);
                float s_safe = (abs_s > 1e-5f) ? s : ((s >= 0.0f) ? 1e-5f : -1e-5f);
                inv_s[e] = 1.0f / s_safe;
            }
        }

        for (int32_t b = b_start; b < b_end; ++b) {
            const float* xb = x + (size_t)b * D_in + d0;
            float* yb = y + (size_t)b * D_out;

            if (wavelet < 3) {
                for (int32_t ld = 0; ld < cur_d; ++ld) {
                    float xv = xb[ld];
                    const float* m_row = mu_tile + (size_t)ld * D_out;
                    const float* is_row = inv_s + (size_t)ld * D_out;
                    float* b0_row = buf0 + (size_t)ld * D_out;
                    float* b1_row = buf1 + (size_t)ld * D_out;
                    int32_t o = 0;
#if MLX_KANS_USE_NEON
                    float32x4_t vxv = vdupq_n_f32(xv);
                    float32x4_t v135 = vdupq_n_f32(13.5f);
                    float32x4_t vmhalf = vdupq_n_f32(-0.5f);
                    float32x4_t vm110 = vdupq_n_f32(-110.0f);
                    float32x4_t vzero = vdupq_n_f32(0.0f);
                    float32x4_t vone = vdupq_n_f32(1.0f);
                    float32x4_t v5 = vdupq_n_f32(5.0f);
                    for (; o + 4 <= D_out; o += 4) {
                        float32x4_t vt = vmulq_f32(vsubq_f32(vxv, vld1q_f32(m_row + o)), vld1q_f32(is_row + o));
                        uint32x4_t oob = vcgtq_f32(vabsq_f32(vt), v135);
                        float32x4_t vt2 = vmulq_f32(vt, vt);
                        float32x4_t arg = vmulq_f32(vmhalf, vt2);
                        vst1q_f32(b1_row + o, vbslq_f32(oob, vm110, arg));
                        if (wavelet == 0) {
                            vst1q_f32(b0_row + o, vbslq_f32(oob, vzero, vsubq_f32(vone, vt2)));
                        } else if (wavelet == 1) {
                            vst1q_f32(b0_row + o, vbslq_f32(oob, vzero, vmulq_f32(v5, vt)));
                        } else {
                            vst1q_f32(b0_row + o, vbslq_f32(oob, vzero, vnegq_f32(vt)));
                        }
                    }
#endif
                    for (; o < D_out; ++o) {
                        float tv = (xv - m_row[o]) * is_row[o];
                        int oob = fabsf(tv) > 13.5f;
                        float tv2 = tv * tv;
                        b1_row[o] = oob ? -110.0f : (-0.5f * tv2);
                        b0_row[o] = oob ? 0.0f : ((wavelet == 0) ? (1.0f - tv2) : ((wavelet == 1) ? (5.0f * tv) : (-tv)));
                    }
                }

                for (size_t off = 0; off < tile_E; ) {
                    int chunk = (tile_E - off > (1u << 24)) ? (1 << 24) : (int)(tile_E - off);
                    vvexpf(buf1 + off, buf1 + off, &chunk);
                    if (wavelet == 1) {
                        vvcosf(buf0 + off, buf0 + off, &chunk);
                    }
                    off += (size_t)chunk;
                }

                for (int32_t ld = 0; ld < cur_d; ++ld) {
                    const float* w_row = w_tile + (size_t)ld * D_out;
                    const float* b0_row = buf0 + (size_t)ld * D_out;
                    const float* b1_row = buf1 + (size_t)ld * D_out;
                    int32_t o = 0;
#if MLX_KANS_USE_NEON
                    for (; o + 8 <= D_out; o += 8) {
                        float32x4_t psi_a = vmulq_f32(vld1q_f32(b0_row + o), vld1q_f32(b1_row + o));
                        float32x4_t psi_b = vmulq_f32(vld1q_f32(b0_row + o + 4), vld1q_f32(b1_row + o + 4));
                        vst1q_f32(yb + o, vfmaq_f32(vld1q_f32(yb + o), vld1q_f32(w_row + o), psi_a));
                        vst1q_f32(yb + o + 4, vfmaq_f32(vld1q_f32(yb + o + 4), vld1q_f32(w_row + o + 4), psi_b));
                    }
                    for (; o + 4 <= D_out; o += 4) {
                        float32x4_t psi = vmulq_f32(vld1q_f32(b0_row + o), vld1q_f32(b1_row + o));
                        vst1q_f32(yb + o, vfmaq_f32(vld1q_f32(yb + o), vld1q_f32(w_row + o), psi));
                    }
#endif
                    for (; o < D_out; ++o) {
                        yb[o] = fmaf(w_row[o], b0_row[o] * b1_row[o], yb[o]);
                    }
                }
            } else {
                for (int32_t ld = 0; ld < cur_d; ++ld) {
                    float xv = xb[ld];
                    const float* m_row = mu_tile + (size_t)ld * D_out;
                    const float* is_row = inv_s + (size_t)ld * D_out;
                    float* u_row = buf0 + (size_t)ld * D_out;
                    float* s_row = buf1 + (size_t)ld * D_out;
                    int32_t o = 0;
#if MLX_KANS_USE_NEON
                    float32x4_t vxv = vdupq_n_f32(xv);
                    float32x4_t v2pi = vdupq_n_f32(two_pi);
                    float32x4_t vinf = vdupq_n_f32(INFINITY);
                    float32x4_t v1e3 = vdupq_n_f32(1e-3f);
                    float32x4_t vzero = vdupq_n_f32(0.0f);
                    for (; o + 4 <= D_out; o += 4) {
                        float32x4_t vu = vmulq_f32(v2pi, vmulq_f32(vsubq_f32(vxv, vld1q_f32(m_row + o)), vld1q_f32(is_row + o)));
                        float32x4_t vau = vabsq_f32(vu);
                        uint32x4_t skip = vorrq_u32(vceqq_f32(vau, vinf), vcltq_f32(vau, v1e3));
                        vst1q_f32(u_row + o, vu);
                        vst1q_f32(s_row + o, vbslq_f32(skip, vzero, vu));
                    }
#endif
                    for (; o < D_out; ++o) {
                        float u = two_pi * ((xv - m_row[o]) * is_row[o]);
                        u_row[o] = u;
                        s_row[o] = (isinf(u) || fabsf(u) < 1e-3f) ? 0.0f : u;
                    }
                }

                for (size_t off = 0; off < tile_E; ) {
                    int chunk = (tile_E - off > (1u << 24)) ? (1 << 24) : (int)(tile_E - off);
                    vvsinf(buf1 + off, buf1 + off, &chunk);
                    off += (size_t)chunk;
                }

                for (int32_t ld = 0; ld < cur_d; ++ld) {
                    const float* w_row = w_tile + (size_t)ld * D_out;
                    const float* u_row = buf0 + (size_t)ld * D_out;
                    const float* s_row = buf1 + (size_t)ld * D_out;
                    int32_t o = 0;
#if MLX_KANS_USE_NEON && defined(__aarch64__)
                    float32x4_t vinf = vdupq_n_f32(INFINITY);
                    float32x4_t v1e3 = vdupq_n_f32(1e-3f);
                    float32x4_t vzero = vdupq_n_f32(0.0f);
                    float32x4_t vone = vdupq_n_f32(1.0f);
                    float32x4_t vinv6 = vdupq_n_f32(1.0f / 6.0f);
                    for (; o + 4 <= D_out; o += 4) {
                        float32x4_t vu = vld1q_f32(u_row + o);
                        float32x4_t vs = vld1q_f32(s_row + o);
                        float32x4_t vau = vabsq_f32(vu);
                        uint32x4_t is_inf = vceqq_f32(vau, vinf);
                        uint32x4_t is_small = vcltq_f32(vau, v1e3);
                        float32x4_t taylor = vmlsq_f32(vone, vmulq_f32(vu, vu), vinv6);
                        float32x4_t psi = vbslq_f32(is_inf, vzero, vbslq_f32(is_small, taylor, vdivq_f32(vs, vu)));
                        vst1q_f32(yb + o, vfmaq_f32(vld1q_f32(yb + o), vld1q_f32(w_row + o), psi));
                    }
#endif
                    for (; o < D_out; ++o) {
                        float u = u_row[o];
                        float psi = isinf(u) ? 0.0f : ((fabsf(u) < 1e-3f) ? (1.0f - (u * u) * (1.0f / 6.0f)) : (s_row[o] / u));
                        yb[o] = fmaf(w_row[o], psi, yb[o]);
                    }
                }
            }
        }
    }
    return 1;
}

#if MLX_KANS_HAS_GCD
typedef struct {
    const float* x;
    const float* w_wav;
    const float* mu;
    const float* scale;
    float* y;
    int32_t B, D_in, D_out, wavelet, tile_d, chunk_b;
    size_t max_tile_E;
    atomic_int alloc_failed;
} wav_worker_ctx_t;

static void wav_rows_worker(void* raw_ctx, size_t idx) {
    wav_worker_ctx_t* c = (wav_worker_ctx_t*)raw_ctx;
    size_t b0_s = idx * (size_t)c->chunk_b;
    if (b0_s >= (size_t)c->B) return;
    size_t b1_s = b0_s + (size_t)c->chunk_b;
    if (b1_s > (size_t)c->B) b1_s = (size_t)c->B;
    if (!amx_wav_tiled_rows(
            c->x, c->w_wav, c->mu, c->scale, c->y, (int32_t)b0_s, (int32_t)b1_s,
            c->D_in, c->D_out, c->wavelet, c->tile_d, c->max_tile_E)) {
        atomic_store_explicit(&c->alloc_failed, 1, memory_order_relaxed);
    }
}
#endif
#endif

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
) {
    if (!x || !w_wav || !mu || !scale || !y || B <= 0 || D_in <= 0 || D_out <= 0 ||
        wavelet < 0 || wavelet > 3 || !valid_base_act(base_act)) {
        return MLX_KANS_ERR_INVALID_ARG;
    }

    const float two_pi = 6.283185307179586f;

#if MLX_KANS_HAS_ACCELERATE
    int32_t tile_d = (D_out >= 2048) ? 1 : (2048 / D_out);
    if (tile_d > D_in) tile_d = D_in;
    if (tile_d < 1) tile_d = 1;
    const size_t max_tile_E = (size_t)tile_d * (size_t)D_out;

    if (max_tile_E <= (SIZE_MAX / 2)) {
#if MLX_KANS_HAS_GCD
        if (B >= 4 && (size_t)B * (size_t)D_in * (size_t)D_out >= 131072) {
            int32_t n_tasks = (B < 8) ? B : 8;
            int32_t chunk_b = (int32_t)(((size_t)B + (size_t)n_tasks - 1) / (size_t)n_tasks);
            size_t actual_tasks = ((size_t)B + (size_t)chunk_b - 1) / (size_t)chunk_b;
            wav_worker_ctx_t ctx;
            ctx.x = x; ctx.w_wav = w_wav; ctx.mu = mu; ctx.scale = scale; ctx.y = y;
            ctx.B = B; ctx.D_in = D_in; ctx.D_out = D_out; ctx.wavelet = wavelet;
            ctx.tile_d = tile_d; ctx.chunk_b = chunk_b; ctx.max_tile_E = max_tile_E;
            atomic_init(&ctx.alloc_failed, 0);
            dispatch_apply_f(actual_tasks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &ctx, wav_rows_worker);
            if (!atomic_load_explicit(&ctx.alloc_failed, memory_order_relaxed)) {
                return add_base_and_bias_amx(x, w_base, bias, y, B, D_in, D_out, base_act);
            }
        } else
#endif
        if (amx_wav_tiled_rows(x, w_wav, mu, scale, y, 0, B, D_in, D_out, wavelet, tile_d, max_tile_E)) {
            return add_base_and_bias_amx(x, w_base, bias, y, B, D_in, D_out, base_act);
        }
    }
#endif

    for (int32_t b = 0; b < B; ++b) {
        const float* xb = x + (size_t)b * D_in;
        float* yb = y + (size_t)b * D_out;
        memset(yb, 0, (size_t)D_out * sizeof(float));

        for (int32_t d = 0; d < D_in; ++d) {
            float xv = xb[d];
            const float* w_row = w_wav + (size_t)d * D_out;
            const float* m_row = mu + (size_t)d * D_out;
            const float* s_row = scale + (size_t)d * D_out;
            for (int32_t o = 0; o < D_out; ++o) {
                float s = s_row[o];
                float abs_s = fabsf(s);
                float s_safe = isnan(s) ? s : ((abs_s > 1e-5f) ? s : ((s >= 0.0f) ? 1e-5f : -1e-5f));
                float t = (xv - m_row[o]) / s_safe;
                float psi;
                if (wavelet < 3 && fabsf(t) > 13.5f) {
                    psi = 0.0f;
                } else if (wavelet == 0) {
                    float t2 = t * t;
                    psi = (1.0f - t2) * expf(-0.5f * t2);
                } else if (wavelet == 1) {
                    psi = cosf(5.0f * t) * expf(-0.5f * t * t);
                } else if (wavelet == 2) {
                    psi = -t * expf(-0.5f * t * t);
                } else {
                    float u = two_pi * t;
                    if (isinf(u)) {
                        psi = 0.0f;
                    } else {
                        psi = (fabsf(u) < 1e-3f) ? (1.0f - (u * u) * (1.0f / 6.0f)) : (sinf(u) / u);
                    }
                }
                yb[o] = fmaf(w_row[o], psi, yb[o]);
            }
        }
    }

    return add_base_and_bias_amx(x, w_base, bias, y, B, D_in, D_out, base_act);
}
