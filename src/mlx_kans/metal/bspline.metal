// mlx_kans/metal/bspline.metal
// Cox-de Boor B-Spline KAN kernels for Apple Silicon Metal.
// - Unrolled register paths for k=1, 2, 3 and general loop for k >= 4
// - Sparse basis forward + analytical basis backward for GEMM path
// - Vec4 fused forward & SIMD-cooperative backward for fused path

// @header
inline bool bspline_in_domain(float x, float lo, float hi) {
    if (metal::isnan(x)) return false;
    int ox = kan_f32_ord(x);
    return ox >= kan_f32_ord(lo) && ox <= kan_f32_ord(hi);
}

template <typename GridPtr>
inline int bspline_find_span(GridPtr t, int G, int k, float x) {
    int lo = k;
    int hi = G + k - 1;
    int ox = kan_f32_ord(x);
    if (ox <= kan_f32_ord(float(t[lo]))) {
        while (lo < hi && kan_f32_ord(float(t[lo])) == kan_f32_ord(float(t[lo + 1]))) lo++;
        return lo;
    }
    if (ox >= kan_f32_ord(float(t[hi + 1]))) {
        while (hi > lo && kan_f32_ord(float(t[hi])) == kan_f32_ord(float(t[hi + 1]))) hi--;
        return hi;
    }
    while (lo < hi) {
        int mid = lo + ((hi - lo + 1) >> 1);
        if (ox < kan_f32_ord(float(t[mid]))) {
            hi = mid - 1;
        } else {
            lo = mid;
        }
    }
    return lo;
}

inline void bspline_span_weights(float x, float t_lo, float t_hi, thread float& wr, thread float& wl) {
    float m = metal::fmax(metal::fabs(x), metal::fmax(metal::fabs(t_lo), metal::fabs(t_hi)));
    if (m < 1.0f) {
        x = kan_scale_p64(x);
        t_lo = kan_scale_p64(t_lo);
        t_hi = kan_scale_p64(t_hi);
    }
    float l = x - t_lo;
    float r = t_hi - x;
    float d = l + r;
    if (metal::isinf(d) || metal::isinf(l) || metal::isinf(r)) {
        l = 0.25f * x - 0.25f * t_lo;
        r = 0.25f * t_hi - 0.25f * x;
        d = l + r;
    }
    if (metal::fabs(d) > 1.17549435e-38f) {
        wr = r / d;
        wl = l / d;
    } else {
        wr = 0.0f;
        wl = 0.0f;
    }
}

inline float safe_span_div(float num, float hi, float lo) {
    float m = metal::fmax(metal::fabs(hi), metal::fabs(lo));
    if (m < 1e-30f) {
        const float S = 1.8446744073709552e19f; // 2^64
        float d = kan_scale_p64(hi) - kan_scale_p64(lo);
        return (metal::fabs(d) > 1.17549435e-38f) ? ((num / d) * S) : 0.0f;
    }
    float d = hi - lo;
    if (metal::isinf(d)) {
        d = 0.5f * hi - 0.5f * lo;
        num *= 0.5f;
    }
    return (metal::fabs(d) > 1.17549435e-38f) ? (num / d) : 0.0f;
}

template <int K_DEG, typename GridPtr>
inline void bspline_eval_nonzero(GridPtr t, int s, float x, thread float* N) {
    if (K_DEG == 1) {
        bspline_span_weights(x, t[s], t[s + 1], N[0], N[1]);
    } else if (K_DEG == 2) {
        float n0, n1;
        bspline_span_weights(x, t[s], t[s + 1], n0, n1);

        float wr0, wl0, wr1, wl1;
        bspline_span_weights(x, t[s - 1], t[s + 1], wr0, wl0);
        bspline_span_weights(x, t[s], t[s + 2], wr1, wl1);
        N[0] = n0 * wr0;
        N[1] = n0 * wl0 + n1 * wr1;
        N[2] = n1 * wl1;
    } else if (K_DEG == 3) {
        float a0, a1;
        bspline_span_weights(x, t[s], t[s + 1], a0, a1);

        float wr20, wl20, wr21, wl21;
        bspline_span_weights(x, t[s - 1], t[s + 1], wr20, wl20);
        bspline_span_weights(x, t[s], t[s + 2], wr21, wl21);
        float b0 = a0 * wr20;
        float b1 = a0 * wl20 + a1 * wr21;
        float b2 = a1 * wl21;

        float wr30, wl30, wr31, wl31, wr32, wl32;
        bspline_span_weights(x, t[s - 2], t[s + 1], wr30, wl30);
        bspline_span_weights(x, t[s - 1], t[s + 2], wr31, wl31);
        bspline_span_weights(x, t[s], t[s + 3], wr32, wl32);
        N[0] = b0 * wr30;
        N[1] = b0 * wl30 + b1 * wr31;
        N[2] = b1 * wl31 + b2 * wr32;
        N[3] = b2 * wl32;
    } else {
        N[0] = 1.0f;
        for (int j = 1; j <= K_DEG; ++j) {
            float saved = 0.0f;
            for (int r = 0; r < j; ++r) {
                float nr = N[r];
                float wr, wl;
                bspline_span_weights(x, t[s + 1 - j + r], t[s + r + 1], wr, wl);
                N[r] = saved + nr * wr;
                saved = nr * wl;
            }
            N[j] = saved;
        }
    }
}

template <int K_DEG, typename GridPtr>
inline void bspline_eval_nonzero_deriv(GridPtr t, int s, float x, thread float* dN) {
    if (K_DEG == 1) {
        float inv = safe_span_div(1.0f, t[s + 1], t[s]);
        dN[0] = -inv;
        dN[1] = inv;
    } else if (K_DEG == 2) {
        float n0, n1;
        bspline_span_weights(x, t[s], t[s + 1], n0, n1);
        float t0 = safe_span_div(2.0f * n0, t[s + 1], t[s - 1]);
        float t1 = safe_span_div(2.0f * n1, t[s + 2], t[s]);
        dN[0] = -t0;
        dN[1] = t0 - t1;
        dN[2] = t1;
    } else if (K_DEG == 3) {
        float a0, a1;
        bspline_span_weights(x, t[s], t[s + 1], a0, a1);

        float wr20, wl20, wr21, wl21;
        bspline_span_weights(x, t[s - 1], t[s + 1], wr20, wl20);
        bspline_span_weights(x, t[s], t[s + 2], wr21, wl21);
        float b0 = a0 * wr20;
        float b1 = a0 * wl20 + a1 * wr21;
        float b2 = a1 * wl21;

        float t0 = safe_span_div(3.0f * b0, t[s + 1], t[s - 2]);
        float t1 = safe_span_div(3.0f * b1, t[s + 2], t[s - 1]);
        float t2 = safe_span_div(3.0f * b2, t[s + 3], t[s]);
        dN[0] = -t0;
        dN[1] = t0 - t1;
        dN[2] = t1 - t2;
        dN[3] = t2;
    } else {
        float Nprev[K_DEG + 1];
        Nprev[0] = 1.0f;
        for (int j = 1; j < K_DEG; ++j) {
            float saved = 0.0f;
            for (int r = 0; r < j; ++r) {
                float nr = Nprev[r];
                float wr, wl;
                bspline_span_weights(x, t[s + 1 - j + r], t[s + r + 1], wr, wl);
                Nprev[r] = saved + nr * wr;
                saved = nr * wl;
            }
            Nprev[j] = saved;
        }
        const float fk = float(K_DEG);
        for (int r = 0; r <= K_DEG; ++r) {
            float term1 = (r > 0) ? safe_span_div(fk * Nprev[r - 1], t[s + r], t[s - K_DEG + r]) : 0.0f;
            float term2 = (r < K_DEG) ? safe_span_div(fk * Nprev[r], t[s + r + 1], t[s - K_DEG + r + 1]) : 0.0f;
            dN[r] = term1 - term2;
        }
    }
}

// @kernel: bspline_basis_fwd
// Evaluates full sparse B-spline basis [B, D_in, K] in one register-only kernel
// Inputs: x [B, D_in], grid [D_in, G+2k+1]
// Outputs: basis [B, D_in, K]
// Grid: (D_in, B, 1)
// Template: T, K_DEG
{
    int d = int(thread_position_in_grid.x);
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int grid_stride = grid_shape[1];
    int G = grid_stride - 2 * K_DEG - 1;
    int K = G + K_DEG;

    if (d >= D_in || b >= B) return;

    size_t bd = size_t(b) * size_t(D_in) + size_t(d);
    device T* out = basis + bd * size_t(K);
    float xv = float(x[bd]);
    auto t = grid + size_t(d) * size_t(grid_stride);
    if (metal::isnan(xv)) {
        for (int c = 0; c < K; ++c) out[c] = T(xv);
    } else if (bspline_in_domain(xv, float(t[K_DEG]), float(t[G + K_DEG]))) {
        int s = bspline_find_span(t, G, K_DEG, xv);
        float N[K_DEG + 1];
        bspline_eval_nonzero<K_DEG>(t, s, xv, N);
        int base = s - K_DEG;
        if ((K & 3) == 0) {
            for (int c = 0; c < K; c += 4) kan_store_f4(out + c, float4(0.0f));
            for (int j = 0; j <= K_DEG; ++j) out[base + j] = T(N[j]);
        } else {
            for (int c = 0; c < base; ++c) out[c] = T(0.0f);
            for (int j = 0; j <= K_DEG; ++j) out[base + j] = T(N[j]);
            for (int c = base + K_DEG + 1; c < K; ++c) out[c] = T(0.0f);
        }
    } else if ((K & 3) == 0) {
        for (int c = 0; c < K; c += 4) kan_store_f4(out + c, float4(0.0f));
    } else {
        for (int c = 0; c < K; ++c) out[c] = T(0.0f);
    }
}

// @kernel: bspline_basis_bwd_dx
// Sparse analytical derivative from dBasis [B, D_in, K] -> dX [B, D_in]
// Reads only K_DEG + 1 entries of dBasis per (b, d).
// Inputs: x [B, D_in], grid [D_in, G+2k+1], dbasis [B, D_in, K]
// Outputs: dx [B, D_in]
// Grid: (D_in, B, 1)
// Template: T, K_DEG
{
    int d = int(thread_position_in_grid.x);
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int grid_stride = grid_shape[1];
    int G = grid_stride - 2 * K_DEG - 1;
    int K = G + K_DEG;

    if (d >= D_in || b >= B) return;

    size_t bd = size_t(b) * size_t(D_in) + size_t(d);
    float xv = float(x[bd]);
    auto t = grid + size_t(d) * size_t(grid_stride);
    float acc = 0.0f;
    if (metal::isnan(xv)) {
        acc = xv;
    } else if (bspline_in_domain(xv, float(t[K_DEG]), float(t[G + K_DEG]))) {
        int s = bspline_find_span(t, G, K_DEG, xv);
        float dN[K_DEG + 1];
        bspline_eval_nonzero_deriv<K_DEG>(t, s, xv, dN);
        int base = s - K_DEG;
        auto db = dbasis + bd * size_t(K) + size_t(base);
        for (int j = 0; j <= K_DEG; ++j) {
            acc = metal::fma(float(db[j]), dN[j], acc);
        }
    }
    dx[bd] = T(acc);
}

// @kernel: bspline_basis_act_fwd
// Fused sparse B-spline basis [B, D_in, K] + base activation act_x [B, D_in] in one kernel.
// Inputs: x [B, D_in], grid [D_in, G+2k+1]
// Outputs: basis [B, D_in, K], act_x [B, D_in]
// Grid: (D_in, B, 1)
// Template: T, K_DEG, ACT
{
    int d = int(thread_position_in_grid.x);
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int grid_stride = grid_shape[1];
    int G = grid_stride - 2 * K_DEG - 1;
    int K = G + K_DEG;

    if (d >= D_in || b >= B) return;

    size_t bd = size_t(b) * size_t(D_in) + size_t(d);
    float xv = float(x[bd]);
    act_x[bd] = T(kan_base_act<ACT>(xv));

    device T* out = basis + bd * size_t(K);
    auto t = grid + size_t(d) * size_t(grid_stride);
    if (metal::isnan(xv)) {
        for (int c = 0; c < K; ++c) out[c] = T(xv);
    } else if (bspline_in_domain(xv, float(t[K_DEG]), float(t[G + K_DEG]))) {
        int s = bspline_find_span(t, G, K_DEG, xv);
        float N[K_DEG + 1];
        bspline_eval_nonzero<K_DEG>(t, s, xv, N);
        int base = s - K_DEG;
        if ((K & 3) == 0) {
            for (int c = 0; c < K; c += 4) kan_store_f4(out + c, float4(0.0f));
            for (int j = 0; j <= K_DEG; ++j) out[base + j] = T(N[j]);
        } else {
            for (int c = 0; c < base; ++c) out[c] = T(0.0f);
            for (int j = 0; j <= K_DEG; ++j) out[base + j] = T(N[j]);
            for (int c = base + K_DEG + 1; c < K; ++c) out[c] = T(0.0f);
        }
    } else if ((K & 3) == 0) {
        for (int c = 0; c < K; c += 4) kan_store_f4(out + c, float4(0.0f));
    } else {
        for (int c = 0; c < K; ++c) out[c] = T(0.0f);
    }
}

// @kernel: bspline_basis_act_bwd_dx
// Fused sparse B-spline + base activation analytical dX in one kernel.
// Inputs: x [B, D_in], grid [D_in, G+2k+1], dbasis [B, D_in, K], dact_x [B, D_in]
// Outputs: dx [B, D_in]
// Grid: (D_in, B, 1)
// Template: T, K_DEG, ACT
{
    int d = int(thread_position_in_grid.x);
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int grid_stride = grid_shape[1];
    int G = grid_stride - 2 * K_DEG - 1;
    int K = G + K_DEG;

    if (d >= D_in || b >= B) return;

    size_t bd = size_t(b) * size_t(D_in) + size_t(d);
    float xv = float(x[bd]);
    auto t = grid + size_t(d) * size_t(grid_stride);
    float acc = float(dact_x[bd]) * kan_base_act_deriv<ACT>(xv);
    if (metal::isnan(xv)) {
        acc = xv;
    } else if (bspline_in_domain(xv, float(t[K_DEG]), float(t[G + K_DEG]))) {
        int s = bspline_find_span(t, G, K_DEG, xv);
        float dN[K_DEG + 1];
        bspline_eval_nonzero_deriv<K_DEG>(t, s, xv, dN);
        int base = s - K_DEG;
        auto db = dbasis + bd * size_t(K) + size_t(base);
        for (int j = 0; j <= K_DEG; ++j) {
            acc = metal::fma(float(db[j]), dN[j], acc);
        }
    }
    dx[bd] = T(acc);
}

// @kernel: bspline_fwd_fused
// 4-output-per-thread vectorized fused sparse forward (for inference and small B).
// Inputs: x [B, D_in], grid [D_in, G+2k+1], w_spl [D_in, K, D_out], w_base [D_in, D_out], bias [D_out]
// Outputs: y [B, D_out]
// Grid: ((D_out + 3) / 4, B, 1)
// Template: T, K_DEG, ACT, HAS_BIAS
{
    int o0 = int(thread_position_in_grid.x) * 4;
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int K = w_spl_shape[1];
    int D_out = w_spl_shape[2];
    int G = K - K_DEG;
    int grid_stride = G + 2 * K_DEG + 1;

    if (o0 >= D_out || b >= B) return;

    int rem = metal::min(4, D_out - o0);
    float acc0 = (HAS_BIAS && rem > 0) ? float(bias[o0]) : 0.0f;
    float acc1 = (HAS_BIAS && rem > 1) ? float(bias[o0 + 1]) : 0.0f;
    float acc2 = (HAS_BIAS && rem > 2) ? float(bias[o0 + 2]) : 0.0f;
    float acc3 = (HAS_BIAS && rem > 3) ? float(bias[o0 + 3]) : 0.0f;

    auto xb = x + size_t(b) * size_t(D_in);
    float N[K_DEG + 1];

    if (rem == 4 && ((D_out & 3) == 0)) {
        float4 acc = float4(acc0, acc1, acc2, acc3);
        for (int d = 0; d < D_in; ++d) {
            float xv = float(xb[d]);
            if (ACT > 0) {
                float act_v = kan_base_act<ACT>(xv);
                acc = metal::fma(kan_load_f4(w_base + size_t(d) * size_t(D_out) + size_t(o0)), float4(act_v), acc);
            }
            auto t = grid + size_t(d) * size_t(grid_stride);
            if (metal::isnan(xv)) {
                acc += float4(xv);
            } else if (bspline_in_domain(xv, float(t[K_DEG]), float(t[G + K_DEG]))) {
                int s = bspline_find_span(t, G, K_DEG, xv);
                bspline_eval_nonzero<K_DEG>(t, s, xv, N);
                size_t w_row = (size_t(d) * size_t(K) + size_t(s - K_DEG)) * size_t(D_out) + size_t(o0);
                for (int j = 0; j <= K_DEG; ++j) {
                    acc = metal::fma(float4(N[j]), kan_load_f4(w_spl + w_row + size_t(j) * size_t(D_out)), acc);
                }
            }
        }
        kan_store_f4(y + size_t(b) * size_t(D_out) + size_t(o0), acc);
    } else if (rem == 4) {
        for (int d = 0; d < D_in; ++d) {
            float xv = float(xb[d]);
            if (ACT > 0) {
                float act_v = kan_base_act<ACT>(xv);
                size_t wb_off = size_t(d) * size_t(D_out) + size_t(o0);
                acc0 = metal::fma(float(w_base[wb_off]), act_v, acc0);
                acc1 = metal::fma(float(w_base[wb_off + 1]), act_v, acc1);
                acc2 = metal::fma(float(w_base[wb_off + 2]), act_v, acc2);
                acc3 = metal::fma(float(w_base[wb_off + 3]), act_v, acc3);
            }
            auto t = grid + size_t(d) * size_t(grid_stride);
            if (metal::isnan(xv)) {
                acc0 += xv; acc1 += xv; acc2 += xv; acc3 += xv;
            } else if (bspline_in_domain(xv, float(t[K_DEG]), float(t[G + K_DEG]))) {
                int s = bspline_find_span(t, G, K_DEG, xv);
                bspline_eval_nonzero<K_DEG>(t, s, xv, N);
                size_t w_row = (size_t(d) * size_t(K) + size_t(s - K_DEG)) * size_t(D_out) + size_t(o0);
                for (int j = 0; j <= K_DEG; ++j) {
                    float nj = N[j];
                    size_t r = w_row + size_t(j) * size_t(D_out);
                    acc0 = metal::fma(nj, float(w_spl[r]), acc0);
                    acc1 = metal::fma(nj, float(w_spl[r + 1]), acc1);
                    acc2 = metal::fma(nj, float(w_spl[r + 2]), acc2);
                    acc3 = metal::fma(nj, float(w_spl[r + 3]), acc3);
                }
            }
        }
        size_t y_off = size_t(b) * size_t(D_out) + size_t(o0);
        y[y_off] = T(acc0);
        y[y_off + 1] = T(acc1);
        y[y_off + 2] = T(acc2);
        y[y_off + 3] = T(acc3);
    } else {
        for (int d = 0; d < D_in; ++d) {
            float xv = float(xb[d]);
            if (ACT > 0) {
                float act_v = kan_base_act<ACT>(xv);
                size_t wb_off = size_t(d) * size_t(D_out) + size_t(o0);
                if (rem > 0) acc0 = metal::fma(float(w_base[wb_off]), act_v, acc0);
                if (rem > 1) acc1 = metal::fma(float(w_base[wb_off + 1]), act_v, acc1);
                if (rem > 2) acc2 = metal::fma(float(w_base[wb_off + 2]), act_v, acc2);
            }
            auto t = grid + size_t(d) * size_t(grid_stride);
            if (metal::isnan(xv)) {
                if (rem > 0) acc0 += xv;
                if (rem > 1) acc1 += xv;
                if (rem > 2) acc2 += xv;
            } else if (bspline_in_domain(xv, float(t[K_DEG]), float(t[G + K_DEG]))) {
                int s = bspline_find_span(t, G, K_DEG, xv);
                bspline_eval_nonzero<K_DEG>(t, s, xv, N);
                size_t w_row = (size_t(d) * size_t(K) + size_t(s - K_DEG)) * size_t(D_out) + size_t(o0);
                for (int j = 0; j <= K_DEG; ++j) {
                    float nj = N[j];
                    size_t r = w_row + size_t(j) * size_t(D_out);
                    if (rem > 0) acc0 = metal::fma(nj, float(w_spl[r]), acc0);
                    if (rem > 1) acc1 = metal::fma(nj, float(w_spl[r + 1]), acc1);
                    if (rem > 2) acc2 = metal::fma(nj, float(w_spl[r + 2]), acc2);
                }
            }
        }
        size_t y_off = size_t(b) * size_t(D_out) + size_t(o0);
        if (rem > 0) y[y_off] = T(acc0);
        if (rem > 1) y[y_off + 1] = T(acc1);
        if (rem > 2) y[y_off + 2] = T(acc2);
    }
}

// @kernel: bspline_bwd_dx
// SIMD-cooperative exact analytical dX kernel (32 lanes per (b, d), no atomics).
// Inputs: x [B, D_in], grid [D_in, G+2k+1], w_spl [D_in, K, D_out], w_base [D_in, D_out], dy [B, D_out]
// Outputs: dx [B, D_in]
// Grid: (32 * D_in, B, 1), Threadgroup: (32, tg_y, 1)
// Template: T, K_DEG, ACT
{
    int lane = int(thread_index_in_simdgroup);
    int d = int(thread_position_in_grid.x) >> 5;
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int K = w_spl_shape[1];
    int D_out = w_spl_shape[2];
    int G = K - K_DEG;
    int grid_stride = G + 2 * K_DEG + 1;

    if (d >= D_in || b >= B) return;

    size_t bd = size_t(b) * size_t(D_in) + size_t(d);
    float xv = float(x[bd]);
    if (metal::isnan(xv)) {
        if (lane == 0) {
            dx[bd] = T(xv);
        }
        return;
    }
    auto t = grid + size_t(d) * size_t(grid_stride);
    bool active = (bspline_in_domain(xv, float(t[K_DEG]), float(t[G + K_DEG])));
    int base = 0;
    float dN[K_DEG + 1];
    if (active) {
        int s = bspline_find_span(t, G, K_DEG, xv);
        bspline_eval_nonzero_deriv<K_DEG>(t, s, xv, dN);
        base = s - K_DEG;
    }

    float base_deriv = (ACT > 0) ? kan_base_act_deriv<ACT>(xv) : 0.0f;
    auto dy_b = dy + size_t(b) * size_t(D_out);

    float partial = 0.0f;
    for (int o = lane; o < D_out; o += 32) {
        float g = float(dy_b[o]);
        float local_d = (ACT > 0) ? (float(w_base[size_t(d) * size_t(D_out) + size_t(o)]) * base_deriv) : 0.0f;
        if (active) {
            size_t w_row = (size_t(d) * size_t(K) + size_t(base)) * size_t(D_out) + size_t(o);
            for (int j = 0; j <= K_DEG; ++j) {
                local_d = metal::fma(dN[j], float(w_spl[w_row + size_t(j) * size_t(D_out)]), local_d);
            }
        }
        partial = metal::fma(g, local_d, partial);
    }

    float total = metal::simd_sum(partial);
    if (lane == 0) {
        dx[bd] = T(total);
    }
}

// @kernel: bspline_bwd_dw
// Chunked-batch sparse dW_spline kernel (used only when backend=="fused")
// Inputs: x [B, D_in], grid [D_in, G+2k+1], dy [B, D_out]
// Outputs: dw_spl [D_in, K, D_out] (atomic float)
// Grid: (D_out, D_in, num_chunks)
// Template: T, K_DEG, CHUNK_B
{
    int o = int(thread_position_in_grid.x);
    int d = int(thread_position_in_grid.y);
    int chunk = int(thread_position_in_grid.z);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int D_out = dy_shape[1];
    int grid_stride = grid_shape[1];
    int G = grid_stride - 2 * K_DEG - 1;
    int K = G + K_DEG;

    if (o >= D_out || d >= D_in) return;

    int b_start = chunk * CHUNK_B;
    int b_end = metal::min(b_start + CHUNK_B, B);
    if (b_start >= B) return;

    auto t = grid + size_t(d) * size_t(grid_stride);
    float N[K_DEG + 1];
    size_t dst_base = size_t(d) * size_t(K) * size_t(D_out) + size_t(o);

    for (int b = b_start; b < b_end; ++b) {
        float xv = float(x[size_t(b) * size_t(D_in) + size_t(d)]);
        if (metal::isnan(xv)) {
            for (int c = 0; c < K; ++c) {
                metal::atomic_fetch_add_explicit(
                    &dw_spl[dst_base + size_t(c) * size_t(D_out)], xv, metal::memory_order_relaxed
                );
            }
        } else if (bspline_in_domain(xv, float(t[K_DEG]), float(t[G + K_DEG]))) {
            int s = bspline_find_span(t, G, K_DEG, xv);
            bspline_eval_nonzero<K_DEG>(t, s, xv, N);
            float g = float(dy[size_t(b) * size_t(D_out) + size_t(o)]);
            int base = s - K_DEG;
            for (int j = 0; j <= K_DEG; ++j) {
                metal::atomic_fetch_add_explicit(
                    &dw_spl[dst_base + size_t(base + j) * size_t(D_out)], g * N[j], metal::memory_order_relaxed
                );
            }
        }
    }
}
