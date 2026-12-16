#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "mlx_kans.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static NSMutableDictionary<NSString*, id<MTLLibrary>>* g_libraries = nil;
static NSMutableDictionary<NSString*, id<MTLComputePipelineState>>* g_pipelines = nil;

static id get_metal_lock(void) {
    static id lock = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        lock = [[NSObject alloc] init];
    });
    return lock;
}

static inline int calc_f32_bytes2(int32_t a, int32_t b, size_t* out) {
    if (a <= 0 || b <= 0) return 0;
    size_t sa = (size_t)a, sb = (size_t)b;
    if (sa > (SIZE_MAX / sizeof(float)) / sb) return 0;
    *out = sa * sb * sizeof(float);
    return 1;
}

static inline int calc_f32_bytes3(int32_t a, int32_t b, int32_t c, size_t* out) {
    if (a <= 0 || b <= 0 || c <= 0) return 0;
    size_t sa = (size_t)a, sb = (size_t)b, sc = (size_t)c;
    if (sa > (SIZE_MAX / sizeof(float)) / sb) return 0;
    size_t ab = sa * sb;
    if (ab > (SIZE_MAX / sizeof(float)) / sc) return 0;
    *out = ab * sc * sizeof(float);
    return 1;
}

static const char* kStandaloneMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

inline float apply_base_act(float x, int act) {
    if (isnan(x)) return x;
    if (act == 1) {
        if (x < -40.0f) return 0.0f;
        return x / (1.0f + fast::exp(-min(x, 40.0f)));
    }
    if (act == 2) {
        if (x < -20.0f) return 0.0f;
        if (x > 20.0f) return x;
        const float c = 0.7978845608f;
        float u = clamp(c * (x + 0.044715f * x * x * x), -20.0f, 20.0f);
        return 0.5f * x * (1.0f + fast::tanh(u));
    }
    if (act == 3) return fast::tanh(clamp(x, -20.0f, 20.0f));
    if (act == 4) return (x < 0.0f) ? 0.0f : x;
    if (act == 5) return x;
    return 0.0f;
}

struct BSplineParams {
    int B;
    int D_in;
    int D_out;
    int G;
    int k;
    int base_act;
    int has_w_base;
    int has_bias;
};

kernel void mlx_kans_bspline_fwd_direct(
    device const float* x       [[buffer(0)]],
    device const float* grid    [[buffer(1)]],
    device const float* w_spl   [[buffer(2)]],
    device const float* w_base  [[buffer(3)]],
    device const float* bias    [[buffer(4)]],
    device float* y             [[buffer(5)]],
    constant BSplineParams& p   [[buffer(6)]],
    uint2 gid                   [[thread_position_in_grid]]
) {
    int o = int(gid.x);
    int b = int(gid.y);
    if (o >= p.D_out || b >= p.B) return;

    const int K = p.G + p.k;
    const int grid_stride = p.G + 2 * p.k + 1;
    const int k = p.k;
    float acc = p.has_bias ? bias[o] : 0.0f;

    device const float* xb = x + ulong(b) * ulong(p.D_in);
    device const float* w_spl_o = w_spl + ulong(o) * ulong(p.D_in) * ulong(K);
    device const float* w_base_o = w_base + ulong(o) * ulong(p.D_in);

    float N[16];
    float left[16];
    float right[16];

    for (int d = 0; d < p.D_in; ++d) {
        float xv = xb[d];
        if (p.has_w_base && p.base_act > 0) {
            acc = fma(w_base_o[d], apply_base_act(xv, p.base_act), acc);
        }
        device const float* t = grid + ulong(d) * ulong(grid_stride);
        if (!(xv >= t[k] && xv <= t[p.G + k])) {
            continue;
        }
        int lo = k;
        int hi = p.G + k - 1;
        if (xv >= t[hi + 1]) {
            lo = hi;
        } else {
            while (lo < hi) {
                int mid = lo + ((hi - lo + 1) >> 1);
                if (xv < t[mid]) hi = mid - 1;
                else lo = mid;
            }
        }
        int s = lo;

        N[0] = 1.0f;
        for (int j = 1; j <= k; ++j) {
            left[j] = xv - t[s + 1 - j];
            right[j] = t[s + j] - xv;
            float saved = 0.0f;
            for (int r = 0; r < j; ++r) {
                float denom = right[r + 1] + left[j - r];
                float tmp = (fabs(denom) > 1.17549435e-38f) ? (N[r] / denom) : 0.0f;
                N[r] = saved + right[r + 1] * tmp;
                saved = left[j - r] * tmp;
            }
            N[j] = saved;
        }

        int base_idx = s - k;
        device const float* w_od = w_spl_o + ulong(d) * ulong(K) + ulong(base_idx);
        for (int j = 0; j <= k; ++j) {
            acc = fma(N[j], w_od[j], acc);
        }
    }

    y[ulong(b) * ulong(p.D_out) + ulong(o)] = acc;
}

struct LUTParams {
    int B;
    int D_in;
    int D_out;
    int lut_size;
    float x_mid;
    float scale;
    int has_bias;
};

kernel void mlx_kans_lut_fwd_direct(
    device const float* x       [[buffer(0)]],
    device const float* lut     [[buffer(1)]],
    device const float* bias    [[buffer(2)]],
    device float* y             [[buffer(3)]],
    constant LUTParams& p       [[buffer(4)]],
    uint2 gid                   [[thread_position_in_grid]]
) {
    int o = int(gid.x);
    int b = int(gid.y);
    if (o >= p.D_out || b >= p.B) return;

    float acc = p.has_bias ? bias[o] : 0.0f;
    device const float* xb = x + ulong(b) * ulong(p.D_in);
    device const float* lut_o = lut + ulong(o) * ulong(p.D_in) * ulong(p.lut_size);
    float max_u = float(p.lut_size - 1);
    float half_max_u = 0.5f * max_u;
    int max_i = p.lut_size - 2;

    for (int d = 0; d < p.D_in; ++d) {
        float u_raw = fma(xb[d] - p.x_mid, p.scale, half_max_u);
        if (isnan(u_raw)) {
            acc = NAN;
            break;
        }
        float u = clamp(u_raw, 0.0f, max_u);
        int idx = clamp(int(u), 0, max_i);
        float frac = u - float(idx);
        device const float* tbl = lut_o + ulong(d) * ulong(p.lut_size);
        float v0 = tbl[idx];
        float v1 = tbl[idx + 1];
        float om_frac = 1.0f - frac;
        acc = fma(om_frac, v0, acc);
        acc = fma(frac, v1, acc);
    }
    y[ulong(b) * ulong(p.D_out) + ulong(o)] = acc;
}

struct ChebyParams {
    int B;
    int D_in;
    int D_out;
    int degree;
    int kind; // 1 = T_n, 2 = U_n
    int has_bias;
};

kernel void mlx_kans_cheby_fwd_direct(
    device const float* x       [[buffer(0)]],
    device const float* coef    [[buffer(1)]],
    device const float* bias    [[buffer(2)]],
    device float* y             [[buffer(3)]],
    constant ChebyParams& p     [[buffer(4)]],
    uint2 gid                   [[thread_position_in_grid]]
) {
    int o = int(gid.x);
    int b = int(gid.y);
    if (o >= p.D_out || b >= p.B) return;

    const int K = p.degree + 1;
    float acc = p.has_bias ? bias[o] : 0.0f;
    device const float* xb = x + ulong(b) * ulong(p.D_in);
    device const float* coef_o = coef + ulong(o) * ulong(p.D_in) * ulong(K);

    for (int d = 0; d < p.D_in; ++d) {
        float u = isnan(xb[d]) ? xb[d] : fast::tanh(clamp(xb[d], -20.0f, 20.0f));
        float two_u = 2.0f * u;
        device const float* c = coef_o + ulong(d) * ulong(K);
        float t0 = 1.0f;
        acc = fma(c[0], t0, acc);
        if (p.degree >= 1) {
            float t1 = (p.kind == 2) ? two_u : u;
            acc = fma(c[1], t1, acc);
            for (int n = 2; n <= p.degree; ++n) {
                float tn = fma(two_u, t1, -t0);
                acc = fma(c[n], tn, acc);
                t0 = t1;
                t1 = tn;
            }
        }
    }
    y[ulong(b) * ulong(p.D_out) + ulong(o)] = acc;
}
)METAL";

static mlx_kans_status_t ensure_metal_initialized(void) {
    @synchronized(get_metal_lock()) {
        if (g_device != nil && g_queue != nil && g_libraries[@"builtin_direct"] != nil) {
            return MLX_KANS_OK;
        }
        @autoreleasepool {
            if (g_device == nil) {
                g_device = MTLCreateSystemDefaultDevice();
                if (g_device == nil) {
                    return MLX_KANS_ERR_METAL_UNAVAILABLE;
                }
            }
            if (g_queue == nil) {
                g_queue = [g_device newCommandQueue];
                if (g_queue == nil) {
                    g_device = nil;
                    return MLX_KANS_ERR_METAL_UNAVAILABLE;
                }
            }
            if (g_libraries == nil) {
                g_libraries = [[NSMutableDictionary alloc] init];
            }
            if (g_pipelines == nil) {
                g_pipelines = [[NSMutableDictionary alloc] init];
            }

            if (g_libraries[@"builtin_direct"] == nil) {
                char err[512];
                mlx_kans_status_t st = mlx_kans_metal_compile_source("builtin_direct", kStandaloneMetalSource, err, sizeof(err));
                if (st != MLX_KANS_OK) {
                    return st;
                }
            }
        }
        return MLX_KANS_OK;
    }
}

static id<MTLComputePipelineState> get_pipeline(NSString* lib_key, NSString* fn_name) {
    @synchronized(get_metal_lock()) {
        NSString* cache_key = [NSString stringWithFormat:@"%@::%@", lib_key, fn_name];
        id<MTLComputePipelineState> pso = g_pipelines[cache_key];
        if (pso != nil) return pso;

        id<MTLLibrary> lib = g_libraries[lib_key];
        if (lib == nil) return nil;
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (fn == nil) return nil;

        NSError* error = nil;
        pso = [g_device newComputePipelineStateWithFunction:fn error:&error];
        if (pso != nil) {
            g_pipelines[cache_key] = pso;
        }
        return pso;
    }
}

mlx_kans_status_t mlx_kans_metal_init(const char* metal_dir) {
    (void)metal_dir;
    return ensure_metal_initialized();
}

mlx_kans_status_t mlx_kans_metal_get_device_info(mlx_kans_metal_device_info_t* out_info) {
    if (!out_info) return MLX_KANS_ERR_INVALID_ARG;
    mlx_kans_status_t st = ensure_metal_initialized();
    if (st != MLX_KANS_OK) return st;

    @autoreleasepool {
        memset(out_info, 0, sizeof(*out_info));
        const char* name = [[g_device name] UTF8String];
        if (name) {
            strncpy(out_info->device_name, name, sizeof(out_info->device_name) - 1);
        }
        out_info->recommended_max_working_set_bytes = (uint64_t)[g_device recommendedMaxWorkingSetSize];
        if (@available(macOS 10.14, *)) {
            out_info->max_buffer_length = (uint64_t)[g_device maxBufferLength];
        } else {
            out_info->max_buffer_length = 0;
        }
        MTLSize max_tg = [g_device maxThreadsPerThreadgroup];
        out_info->max_threads_per_threadgroup = (uint32_t)max_tg.width;
        if (@available(macOS 10.15, *)) {
            out_info->has_unified_memory = [g_device hasUnifiedMemory] ? 1u : 0u;
        } else {
            out_info->has_unified_memory = 0u;
        }
        id<MTLComputePipelineState> pso = get_pipeline(@"builtin_direct", @"mlx_kans_lut_fwd_direct");
        out_info->simd_width = pso ? (uint32_t)[pso threadExecutionWidth] : 32u;
    }
    return MLX_KANS_OK;
}

mlx_kans_status_t mlx_kans_metal_compile_source(
    const char* lib_key,
    const char* source_code,
    char* err_buf,
    size_t err_buf_size
) {
    if (!lib_key || !source_code) return MLX_KANS_ERR_INVALID_ARG;

    @synchronized(get_metal_lock()) {
        if (g_device == nil) {
            g_device = MTLCreateSystemDefaultDevice();
            if (g_device == nil) return MLX_KANS_ERR_METAL_UNAVAILABLE;
            g_queue = [g_device newCommandQueue];
            if (g_queue == nil) {
                g_device = nil;
                return MLX_KANS_ERR_METAL_UNAVAILABLE;
            }
            g_libraries = [[NSMutableDictionary alloc] init];
            g_pipelines = [[NSMutableDictionary alloc] init];
        }

        @autoreleasepool {
            NSString* key = [NSString stringWithUTF8String:lib_key];
            NSString* src = [NSString stringWithUTF8String:source_code];
            if (key == nil || src == nil) {
                return MLX_KANS_ERR_INVALID_ARG;
            }
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_15_0)
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeSafe;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
            }
#else
            opts.fastMathEnabled = NO;
#endif
            NSError* error = nil;
            id<MTLLibrary> lib = [g_device newLibraryWithSource:src options:opts error:&error];
            if (lib == nil) {
                if (err_buf && err_buf_size > 0) {
                    const char* msg = error ? [[error localizedDescription] UTF8String] : "Unknown Metal compile error";
                    strncpy(err_buf, msg ? msg : "Metal compile error", err_buf_size - 1);
                    err_buf[err_buf_size - 1] = '\0';
                }
                return MLX_KANS_ERR_METAL_COMPILE;
            }
            g_libraries[key] = lib;
            /* Evict any stale compiled pipeline states belonging to this library key */
            NSString* prefix = [NSString stringWithFormat:@"%@::", key];
            NSMutableArray<NSString*>* stale = [[NSMutableArray alloc] init];
            for (NSString* pkey in g_pipelines) {
                if ([pkey hasPrefix:prefix]) {
                    [stale addObject:pkey];
                }
            }
            for (NSString* pkey in stale) {
                [g_pipelines removeObjectForKey:pkey];
            }
        }
    }
    return MLX_KANS_OK;
}

static inline MTLSize choose_tg_2d_metal(id<MTLComputePipelineState> pso, NSUInteger gx, NSUInteger gy) {
    NSUInteger max_tg = [pso maxTotalThreadsPerThreadgroup];
    NSUInteger tw = (gx < 32) ? gx : 32;
    if (tw < 1) tw = 1;
    if (tw > max_tg) tw = max_tg;
    NSUInteger th = (gy < 8) ? gy : 8;
    if (th < 1) th = 1;
    while (tw * th > max_tg && th > 1) {
        th >>= 1;
    }
    return MTLSizeMake(tw, th, 1);
}

typedef struct {
    int32_t B, D_in, D_out, G, k, base_act, has_w_base, has_bias;
} BSplineParamsHost;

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
) {
    if (!x || !grid || !w_spl || !y || B <= 0 || D_in <= 0 || D_out <= 0 || G <= 0 ||
        k < 1 || k > 15 || G > INT32_MAX - 2 * k - 1 ||
        base_act < 0 || base_act > MLX_KANS_ACT_IDENTITY) {
        return MLX_KANS_ERR_INVALID_ARG;
    }
    size_t x_bytes, grid_bytes, w_spl_bytes, w_base_bytes = sizeof(float), y_bytes;
    if (!calc_f32_bytes2(B, D_in, &x_bytes) ||
        !calc_f32_bytes2(D_in, G + 2 * k + 1, &grid_bytes) ||
        !calc_f32_bytes3(D_out, D_in, G + k, &w_spl_bytes) ||
        (w_base && !calc_f32_bytes2(D_out, D_in, &w_base_bytes)) ||
        !calc_f32_bytes2(B, D_out, &y_bytes)) {
        return MLX_KANS_ERR_ALLOC;
    }
    const size_t bias_bytes = bias ? ((size_t)D_out * sizeof(float)) : sizeof(float);

    mlx_kans_status_t st = ensure_metal_initialized();
    if (st != MLX_KANS_OK) return st;

    @autoreleasepool {
        id<MTLComputePipelineState> pso = get_pipeline(@"builtin_direct", @"mlx_kans_bspline_fwd_direct");
        if (pso == nil) return MLX_KANS_ERR_METAL_COMPILE;

        float dummy = 0.0f;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        id<MTLBuffer> bx = [g_device newBufferWithBytes:x length:x_bytes options:opts];
        id<MTLBuffer> bg = [g_device newBufferWithBytes:grid length:grid_bytes options:opts];
        id<MTLBuffer> bws = [g_device newBufferWithBytes:w_spl length:w_spl_bytes options:opts];
        id<MTLBuffer> bwb = [g_device newBufferWithBytes:(w_base ? w_base : &dummy) length:w_base_bytes options:opts];
        id<MTLBuffer> bb = [g_device newBufferWithBytes:(bias ? bias : &dummy) length:bias_bytes options:opts];
        id<MTLBuffer> by = [g_device newBufferWithLength:y_bytes options:opts];
        if (!bx || !bg || !bws || !bwb || !bb || !by) {
            return MLX_KANS_ERR_ALLOC;
        }

        BSplineParamsHost params = {B, D_in, D_out, G, k, base_act, w_base != NULL ? 1 : 0, bias != NULL ? 1 : 0};

        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!cb || !enc) {
            return MLX_KANS_ERR_METAL_EXEC;
        }
        [enc setComputePipelineState:pso];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bg offset:0 atIndex:1];
        [enc setBuffer:bws offset:0 atIndex:2];
        [enc setBuffer:bwb offset:0 atIndex:3];
        [enc setBuffer:bb offset:0 atIndex:4];
        [enc setBuffer:by offset:0 atIndex:5];
        [enc setBytes:&params length:sizeof(params) atIndex:6];

        MTLSize gridSize = MTLSizeMake((NSUInteger)D_out, (NSUInteger)B, 1);
        MTLSize tgSize = choose_tg_2d_metal(pso, (NSUInteger)D_out, (NSUInteger)B);
        [enc dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
        [enc endEncoding];

        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            return MLX_KANS_ERR_METAL_EXEC;
        }
        memcpy(y, [by contents], y_bytes);
    }
    return MLX_KANS_OK;
}

typedef struct {
    int32_t B, D_in, D_out, lut_size;
    float x_mid, scale;
    int32_t has_bias;
} LUTParamsHost;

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
) {
    if (!x || !lut || !y || B <= 0 || D_in <= 0 || D_out <= 0 || lut_size < 2 ||
        lut_size > (1 << 24) + 1 ||
        !isfinite(x_min) || !isfinite(x_max) || !(x_max > x_min)) {
        return MLX_KANS_ERR_INVALID_ARG;
    }
    const float x_mid = (float)(0.5 * ((double)x_min + (double)x_max));
    const float scale = (float)((double)(lut_size - 1) / ((double)x_max - (double)x_min));
    if (!isfinite(x_mid) || !isfinite(scale) || !(scale > 0.0f)) {
        return MLX_KANS_ERR_INVALID_ARG;
    }
    size_t x_bytes, lut_bytes, y_bytes;
    if (!calc_f32_bytes2(B, D_in, &x_bytes) ||
        !calc_f32_bytes3(D_out, D_in, lut_size, &lut_bytes) ||
        !calc_f32_bytes2(B, D_out, &y_bytes)) {
        return MLX_KANS_ERR_ALLOC;
    }
    const size_t bias_bytes = bias ? ((size_t)D_out * sizeof(float)) : sizeof(float);

    mlx_kans_status_t st = ensure_metal_initialized();
    if (st != MLX_KANS_OK) return st;

    @autoreleasepool {
        id<MTLComputePipelineState> pso = get_pipeline(@"builtin_direct", @"mlx_kans_lut_fwd_direct");
        if (pso == nil) return MLX_KANS_ERR_METAL_COMPILE;

        float dummy = 0.0f;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        id<MTLBuffer> bx = [g_device newBufferWithBytes:x length:x_bytes options:opts];
        id<MTLBuffer> bl = [g_device newBufferWithBytes:lut length:lut_bytes options:opts];
        id<MTLBuffer> bb = [g_device newBufferWithBytes:(bias ? bias : &dummy) length:bias_bytes options:opts];
        id<MTLBuffer> by = [g_device newBufferWithLength:y_bytes options:opts];
        if (!bx || !bl || !bb || !by) {
            return MLX_KANS_ERR_ALLOC;
        }

        LUTParamsHost params = {
            B, D_in, D_out, lut_size,
            x_mid,
            scale,
            bias != NULL ? 1 : 0
        };

        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!cb || !enc) {
            return MLX_KANS_ERR_METAL_EXEC;
        }
        [enc setComputePipelineState:pso];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bl offset:0 atIndex:1];
        [enc setBuffer:bb offset:0 atIndex:2];
        [enc setBuffer:by offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];

        [enc dispatchThreads:MTLSizeMake((NSUInteger)D_out, (NSUInteger)B, 1)
             threadsPerThreadgroup:choose_tg_2d_metal(pso, (NSUInteger)D_out, (NSUInteger)B)];
        [enc endEncoding];

        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            return MLX_KANS_ERR_METAL_EXEC;
        }
        memcpy(y, [by contents], y_bytes);
    }
    return MLX_KANS_OK;
}

typedef struct {
    int32_t B, D_in, D_out, degree, kind, has_bias;
} ChebyParamsHost;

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
) {
    if (!x || !coef || !y || B <= 0 || D_in <= 0 || D_out <= 0 ||
        degree < 1 || degree > 64 || (kind != 1 && kind != 2)) {
        return MLX_KANS_ERR_INVALID_ARG;
    }
    size_t x_bytes, coef_bytes, y_bytes;
    if (!calc_f32_bytes2(B, D_in, &x_bytes) ||
        !calc_f32_bytes3(D_out, D_in, degree + 1, &coef_bytes) ||
        !calc_f32_bytes2(B, D_out, &y_bytes)) {
        return MLX_KANS_ERR_ALLOC;
    }
    const size_t bias_bytes = bias ? ((size_t)D_out * sizeof(float)) : sizeof(float);

    mlx_kans_status_t st = ensure_metal_initialized();
    if (st != MLX_KANS_OK) return st;

    @autoreleasepool {
        id<MTLComputePipelineState> pso = get_pipeline(@"builtin_direct", @"mlx_kans_cheby_fwd_direct");
        if (pso == nil) return MLX_KANS_ERR_METAL_COMPILE;

        float dummy = 0.0f;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        id<MTLBuffer> bx = [g_device newBufferWithBytes:x length:x_bytes options:opts];
        id<MTLBuffer> bc = [g_device newBufferWithBytes:coef length:coef_bytes options:opts];
        id<MTLBuffer> bb = [g_device newBufferWithBytes:(bias ? bias : &dummy) length:bias_bytes options:opts];
        id<MTLBuffer> by = [g_device newBufferWithLength:y_bytes options:opts];
        if (!bx || !bc || !bb || !by) {
            return MLX_KANS_ERR_ALLOC;
        }

        ChebyParamsHost params = {B, D_in, D_out, degree, kind, bias != NULL ? 1 : 0};

        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!cb || !enc) {
            return MLX_KANS_ERR_METAL_EXEC;
        }
        [enc setComputePipelineState:pso];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bc offset:0 atIndex:1];
        [enc setBuffer:bb offset:0 atIndex:2];
        [enc setBuffer:by offset:0 atIndex:3];
        [enc setBytes:&params length:sizeof(params) atIndex:4];

        [enc dispatchThreads:MTLSizeMake((NSUInteger)D_out, (NSUInteger)B, 1)
             threadsPerThreadgroup:choose_tg_2d_metal(pso, (NSUInteger)D_out, (NSUInteger)B)];
        [enc endEncoding];

        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            return MLX_KANS_ERR_METAL_EXEC;
        }
        memcpy(y, [by contents], y_bytes);
    }
    return MLX_KANS_OK;
}
