#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "mlx_kans.h"

#include <float.h>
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

static const char* kStandaloneMetalSource =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "\n"
    "inline float apply_base_act(float x, int act) {\n"
    "    if (isnan(x)) return x;\n"
    "    if (act == 1) {\n"
    "        if (x < -40.0f) return 0.0f;\n"
    "        return x / (1.0f + fast::exp(-min(x, 40.0f)));\n"
    "    }\n"
    "    if (act == 2) {\n"
    "        if (x < -20.0f) return 0.0f;\n"
    "        if (x > 20.0f) return x;\n"
    "        const float c = 0.7978845608f;\n"
    "        float u = clamp(c * (x + 0.044715f * x * x * x), -20.0f, 20.0f);\n"
    "        return 0.5f * x * (1.0f + fast::tanh(u));\n"
    "    }\n"
    "    if (act == 3) return fast::tanh(clamp(x, -20.0f, 20.0f));\n"
    "    if (act == 4) return (x < 0.0f) ? 0.0f : x;\n"
    "    if (act == 5) return x;\n"
    "    return 0.0f;\n"
    "}\n"
    "\n"
    "inline float kan_scale_p64(float v) {\n"
    "    uint bits = as_type<uint>(v);\n"
    "    uint exp = (bits >> 23) & 0xFFu;\n"
    "    uint mant = bits & 0x7FFFFFu;\n"
    "    if (exp == 0u) {\n"
    "        if (mant == 0u) return v;\n"
    "        float mag = float(mant) * 2.5849394142282115e-26f;\n"
    "        return (bits & 0x80000000u) ? -mag : mag;\n"
    "    }\n"
    "    return v * 1.8446744073709552e19f;\n"
    "}\n"
    "\n"
    "inline int kan_f32_ord(float v) {\n"
    "    uint u = as_type<uint>(v);\n"
    "    if ((u & 0x7FFFFFFFu) == 0u) return 0;\n"
    "    return (u & 0x80000000u) ? -int(u & 0x7FFFFFFFu) : int(u);\n"
    "}\n"
    "\n"
    "inline void bspline_span_weights(float x, float t_lo, float t_hi, thread float& wr, thread float& wl) {\n"
    "    float m = fmax(fabs(x), fmax(fabs(t_lo), fabs(t_hi)));\n"
    "    if (m < 1.0f) {\n"
    "        x = kan_scale_p64(x);\n"
    "        t_lo = kan_scale_p64(t_lo);\n"
    "        t_hi = kan_scale_p64(t_hi);\n"
    "    }\n"
    "    float l = x - t_lo;\n"
    "    float r = t_hi - x;\n"
    "    float d = l + r;\n"
    "    if (isinf(d) || isinf(l) || isinf(r)) {\n"
    "        l = 0.25f * x - 0.25f * t_lo;\n"
    "        r = 0.25f * t_hi - 0.25f * x;\n"
    "        d = l + r;\n"
    "    }\n"
    "    if (fabs(d) > 1.17549435e-38f) {\n"
    "        wr = r / d;\n"
    "        wl = l / d;\n"
    "    } else {\n"
    "        wr = 0.0f;\n"
    "        wl = 0.0f;\n"
    "    }\n"
    "}\n"
    "\n"
    "struct BSplineParams {\n"
    "    int B;\n"
    "    int D_in;\n"
    "    int D_out;\n"
    "    int G;\n"
    "    int k;\n"
    "    int base_act;\n"
    "    int has_w_base;\n"
    "    int has_bias;\n"
    "};\n"
    "\n"
    "kernel void mlx_kans_bspline_fwd_direct(\n"
    "    device const float* x       [[buffer(0)]],\n"
    "    device const float* grid    [[buffer(1)]],\n"
    "    device const float* w_spl   [[buffer(2)]],\n"
    "    device const float* w_base  [[buffer(3)]],\n"
    "    device const float* bias    [[buffer(4)]],\n"
    "    device float* y             [[buffer(5)]],\n"
    "    constant BSplineParams& p   [[buffer(6)]],\n"
    "    uint2 gid                   [[thread_position_in_grid]]\n"
    ") {\n"
    "    int o = int(gid.x);\n"
    "    int b = int(gid.y);\n"
    "    if (o >= p.D_out || b >= p.B) return;\n"
    "\n"
    "    const int K = p.G + p.k;\n"
    "    const int grid_stride = p.G + 2 * p.k + 1;\n"
    "    const int k = p.k;\n"
    "    float acc = p.has_bias ? bias[o] : 0.0f;\n"
    "\n"
    "    device const float* xb = x + ulong(b) * ulong(p.D_in);\n"
    "    device const float* w_spl_o = w_spl + ulong(o) * ulong(p.D_in) * ulong(K);\n"
    "    device const float* w_base_o = w_base + ulong(o) * ulong(p.D_in);\n"
    "\n"
    "    float N[16];\n"
    "\n"
    "    for (int d = 0; d < p.D_in; ++d) {\n"
    "        float xv = xb[d];\n"
    "        if (p.has_w_base && p.base_act > 0) {\n"
    "            acc = fma(w_base_o[d], apply_base_act(xv, p.base_act), acc);\n"
    "        }\n"
    "        if (isnan(xv)) {\n"
    "            acc += xv;\n"
    "            continue;\n"
    "        }\n"
    "        device const float* t = grid + ulong(d) * ulong(grid_stride);\n"
    "        int ox = kan_f32_ord(xv);\n"
    "        if (!(ox >= kan_f32_ord(t[k]) && ox <= kan_f32_ord(t[p.G + k]))) {\n"
    "            continue;\n"
    "        }\n"
    "        int lo = k;\n"
    "        int hi = p.G + k - 1;\n"
    "        if (ox <= kan_f32_ord(t[lo])) {\n"
    "            while (lo < hi && kan_f32_ord(t[lo]) == kan_f32_ord(t[lo + 1])) lo++;\n"
    "        } else if (ox >= kan_f32_ord(t[hi + 1])) {\n"
    "            while (hi > lo && kan_f32_ord(t[hi]) == kan_f32_ord(t[hi + 1])) hi--;\n"
    "            lo = hi;\n"
    "        } else {\n"
    "            while (lo < hi) {\n"
    "                int mid = lo + ((hi - lo + 1) >> 1);\n"
    "                if (ox < kan_f32_ord(t[mid])) hi = mid - 1;\n"
    "                else lo = mid;\n"
    "            }\n"
    "        }\n"
    "        int s = lo;\n"
    "\n"
    "        N[0] = 1.0f;\n"
    "        for (int j = 1; j <= k; ++j) {\n"
    "            float saved = 0.0f;\n"
    "            for (int r = 0; r < j; ++r) {\n"
    "                float nr = N[r];\n"
    "                float wr, wl;\n"
    "                bspline_span_weights(xv, t[s + 1 - j + r], t[s + r + 1], wr, wl);\n"
    "                N[r] = saved + nr * wr;\n"
    "                saved = nr * wl;\n"
    "            }\n"
    "            N[j] = saved;\n"
    "        }\n"
    "\n"
    "        int base_idx = s - k;\n"
    "        device const float* w_od = w_spl_o + ulong(d) * ulong(K) + ulong(base_idx);\n"
    "        for (int j = 0; j <= k; ++j) {\n"
    "            acc = fma(N[j], w_od[j], acc);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    y[ulong(b) * ulong(p.D_out) + ulong(o)] = acc;\n"
    "}\n"
    "\n"
    "struct LUTParams {\n"
    "    int B;\n"
    "    int D_in;\n"
    "    int D_out;\n"
    "    int lut_size;\n"
    "    float x_anchor;\n"
    "    float scale;\n"
    "    float u_anchor;\n"
    "    int has_bias;\n"
    "};\n"
    "\n"
    "kernel void mlx_kans_lut_fwd_direct(\n"
    "    device const float* x       [[buffer(0)]],\n"
    "    device const float* lut     [[buffer(1)]],\n"
    "    device const float* bias    [[buffer(2)]],\n"
    "    device float* y             [[buffer(3)]],\n"
    "    constant LUTParams& p       [[buffer(4)]],\n"
    "    uint2 gid                   [[thread_position_in_grid]]\n"
    ") {\n"
    "    int o = int(gid.x);\n"
    "    int b = int(gid.y);\n"
    "    if (o >= p.D_out || b >= p.B) return;\n"
    "\n"
    "    float acc = p.has_bias ? bias[o] : 0.0f;\n"
    "    device const float* xb = x + ulong(b) * ulong(p.D_in);\n"
    "    device const float* lut_o = lut + ulong(o) * ulong(p.D_in) * ulong(p.lut_size);\n"
    "    float max_u = float(p.lut_size - 1);\n"
    "    int max_i = p.lut_size - 2;\n"
    "    const bool prescale = (p.scale > 1e20f) && (fabs(p.x_anchor) < 1e15f);\n"
    "    const float eff_anchor = prescale ? kan_scale_p64(p.x_anchor) : p.x_anchor;\n"
    "    const float eff_scale = prescale ? (p.scale * 5.421010862427522e-20f) : p.scale;\n"
    "\n"
    "    for (int d = 0; d < p.D_in; ++d) {\n"
    "        float xv = xb[d];\n"
    "        float u_raw = prescale\n"
    "            ? fma(kan_scale_p64(xv) - eff_anchor, eff_scale, p.u_anchor)\n"
    "            : fma(xv - p.x_anchor, p.scale, p.u_anchor);\n"
    "        if (isnan(u_raw)) {\n"
    "            acc = NAN;\n"
    "            break;\n"
    "        }\n"
    "        float u = clamp(u_raw, 0.0f, max_u);\n"
    "        int idx = clamp(int(u), 0, max_i);\n"
    "        float frac = u - float(idx);\n"
    "        device const float* tbl = lut_o + ulong(d) * ulong(p.lut_size);\n"
    "        float v0 = tbl[idx];\n"
    "        float v1 = tbl[idx + 1];\n"
    "        float om_frac = 1.0f - frac;\n"
    "        acc = fma(om_frac, v0, acc);\n"
    "        acc = fma(frac, v1, acc);\n"
    "    }\n"
    "    y[ulong(b) * ulong(p.D_out) + ulong(o)] = acc;\n"
    "}\n"
    "\n"
    "struct ChebyParams {\n"
    "    int B;\n"
    "    int D_in;\n"
    "    int D_out;\n"
    "    int degree;\n"
    "    int kind;\n"
    "    int has_bias;\n"
    "};\n"
    "\n"
    "kernel void mlx_kans_cheby_fwd_direct(\n"
    "    device const float* x       [[buffer(0)]],\n"
    "    device const float* coef    [[buffer(1)]],\n"
    "    device const float* bias    [[buffer(2)]],\n"
    "    device float* y             [[buffer(3)]],\n"
    "    constant ChebyParams& p     [[buffer(4)]],\n"
    "    uint2 gid                   [[thread_position_in_grid]]\n"
    ") {\n"
    "    int o = int(gid.x);\n"
    "    int b = int(gid.y);\n"
    "    if (o >= p.D_out || b >= p.B) return;\n"
    "\n"
    "    const int K = p.degree + 1;\n"
    "    float acc = p.has_bias ? bias[o] : 0.0f;\n"
    "    device const float* xb = x + ulong(b) * ulong(p.D_in);\n"
    "    device const float* coef_o = coef + ulong(o) * ulong(p.D_in) * ulong(K);\n"
    "\n"
    "    for (int d = 0; d < p.D_in; ++d) {\n"
    "        float u = isnan(xb[d]) ? xb[d] : fast::tanh(clamp(xb[d], -20.0f, 20.0f));\n"
    "        float two_u = 2.0f * u;\n"
    "        device const float* c = coef_o + ulong(d) * ulong(K);\n"
    "        float t0 = 1.0f;\n"
    "        acc = fma(c[0], t0, acc);\n"
    "        if (p.degree >= 1) {\n"
    "            float t1 = (p.kind == 2) ? two_u : u;\n"
    "            acc = fma(c[1], t1, acc);\n"
    "            for (int n = 2; n <= p.degree; ++n) {\n"
    "                float tn = fma(two_u, t1, -t0);\n"
    "                acc = fma(c[n], tn, acc);\n"
    "                t0 = t1;\n"
    "                t1 = tn;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    y[ulong(b) * ulong(p.D_out) + ulong(o)] = acc;\n"
    "}\n";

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

static mlx_kans_status_t get_metal_context(
    id<MTLDevice>* out_dev,
    id<MTLCommandQueue>* out_queue
) {
    mlx_kans_status_t st = ensure_metal_initialized();
    if (st != MLX_KANS_OK) return st;
    @synchronized(get_metal_lock()) {
        if (g_device == nil || g_queue == nil) {
            return MLX_KANS_ERR_METAL_UNAVAILABLE;
        }
        if (out_dev) *out_dev = g_device;
        if (out_queue) *out_queue = g_queue;
    }
    return MLX_KANS_OK;
}

/* metal_dir is reserved and ignored (standalone Metal kernels are embedded) for ABI compatibility. */
mlx_kans_status_t mlx_kans_metal_init(const char* metal_dir) {
    (void)metal_dir;
    return ensure_metal_initialized();
}

mlx_kans_status_t mlx_kans_metal_get_device_info(mlx_kans_metal_device_info_t* out_info) {
    if (!out_info) return MLX_KANS_ERR_INVALID_ARG;
    id<MTLDevice> dev = nil;
    mlx_kans_status_t st = get_metal_context(&dev, NULL);
    if (st != MLX_KANS_OK) return st;

    @autoreleasepool {
        memset(out_info, 0, sizeof(*out_info));
        const char* name = [[dev name] UTF8String];
        if (name) {
            strncpy(out_info->device_name, name, sizeof(out_info->device_name) - 1);
        }
        out_info->recommended_max_working_set_bytes = (uint64_t)[dev recommendedMaxWorkingSetSize];
        if (@available(macOS 10.14, *)) {
            out_info->max_buffer_length = (uint64_t)[dev maxBufferLength];
        } else {
            out_info->max_buffer_length = 0;
        }
        MTLSize max_tg = [dev maxThreadsPerThreadgroup];
        out_info->max_threads_per_threadgroup = (uint32_t)max_tg.width;
        if (@available(macOS 10.15, *)) {
            out_info->has_unified_memory = [dev hasUnifiedMemory] ? 1u : 0u;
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
    mlx_kans_status_t gst = mlx_kans_validate_bspline_grid(grid, D_in, G, k);
    if (gst != MLX_KANS_OK) {
        return gst;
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

    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    mlx_kans_status_t st = get_metal_context(&dev, &queue);
    if (st != MLX_KANS_OK) return st;

    @autoreleasepool {
        id<MTLComputePipelineState> pso = get_pipeline(@"builtin_direct", @"mlx_kans_bspline_fwd_direct");
        if (pso == nil) return MLX_KANS_ERR_METAL_COMPILE;

        float dummy = 0.0f;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        id<MTLBuffer> bx = [dev newBufferWithBytes:x length:x_bytes options:opts];
        id<MTLBuffer> bg = [dev newBufferWithBytes:grid length:grid_bytes options:opts];
        id<MTLBuffer> bws = [dev newBufferWithBytes:w_spl length:w_spl_bytes options:opts];
        id<MTLBuffer> bwb = [dev newBufferWithBytes:(w_base ? w_base : &dummy) length:w_base_bytes options:opts];
        id<MTLBuffer> bb = [dev newBufferWithBytes:(bias ? bias : &dummy) length:bias_bytes options:opts];
        id<MTLBuffer> by = [dev newBufferWithLength:y_bytes options:opts];
        if (!bx || !bg || !bws || !bwb || !bb || !by) {
            return MLX_KANS_ERR_ALLOC;
        }

        BSplineParamsHost params = {B, D_in, D_out, G, k, base_act, w_base != NULL ? 1 : 0, bias != NULL ? 1 : 0};

        id<MTLCommandBuffer> cb = [queue commandBuffer];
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
    float x_anchor, scale, u_anchor;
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
    if (!isfinite(x_mid) || !isfinite(scale) || !(scale >= FLT_MIN)) {
        return MLX_KANS_ERR_INVALID_ARG;
    }
    const int use_lo = isfinite(x_max - x_min);
    const float x_anchor = use_lo ? x_min : x_mid;
    const float u_anchor = use_lo ? 0.0f : (0.5f * (float)(lut_size - 1));
    size_t x_bytes, lut_bytes, y_bytes;
    if (!calc_f32_bytes2(B, D_in, &x_bytes) ||
        !calc_f32_bytes3(D_out, D_in, lut_size, &lut_bytes) ||
        !calc_f32_bytes2(B, D_out, &y_bytes)) {
        return MLX_KANS_ERR_ALLOC;
    }
    const size_t bias_bytes = bias ? ((size_t)D_out * sizeof(float)) : sizeof(float);

    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    mlx_kans_status_t st = get_metal_context(&dev, &queue);
    if (st != MLX_KANS_OK) return st;

    @autoreleasepool {
        id<MTLComputePipelineState> pso = get_pipeline(@"builtin_direct", @"mlx_kans_lut_fwd_direct");
        if (pso == nil) return MLX_KANS_ERR_METAL_COMPILE;

        float dummy = 0.0f;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        id<MTLBuffer> bx = [dev newBufferWithBytes:x length:x_bytes options:opts];
        id<MTLBuffer> bl = [dev newBufferWithBytes:lut length:lut_bytes options:opts];
        id<MTLBuffer> bb = [dev newBufferWithBytes:(bias ? bias : &dummy) length:bias_bytes options:opts];
        id<MTLBuffer> by = [dev newBufferWithLength:y_bytes options:opts];
        if (!bx || !bl || !bb || !by) {
            return MLX_KANS_ERR_ALLOC;
        }

        LUTParamsHost params = {
            B, D_in, D_out, lut_size,
            x_anchor,
            scale,
            u_anchor,
            bias != NULL ? 1 : 0
        };

        id<MTLCommandBuffer> cb = [queue commandBuffer];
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

    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    mlx_kans_status_t st = get_metal_context(&dev, &queue);
    if (st != MLX_KANS_OK) return st;

    @autoreleasepool {
        id<MTLComputePipelineState> pso = get_pipeline(@"builtin_direct", @"mlx_kans_cheby_fwd_direct");
        if (pso == nil) return MLX_KANS_ERR_METAL_COMPILE;

        float dummy = 0.0f;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        id<MTLBuffer> bx = [dev newBufferWithBytes:x length:x_bytes options:opts];
        id<MTLBuffer> bc = [dev newBufferWithBytes:coef length:coef_bytes options:opts];
        id<MTLBuffer> bb = [dev newBufferWithBytes:(bias ? bias : &dummy) length:bias_bytes options:opts];
        id<MTLBuffer> by = [dev newBufferWithLength:y_bytes options:opts];
        if (!bx || !bc || !bb || !by) {
            return MLX_KANS_ERR_ALLOC;
        }

        ChebyParamsHost params = {B, D_in, D_out, degree, kind, bias != NULL ? 1 : 0};

        id<MTLCommandBuffer> cb = [queue commandBuffer];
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
