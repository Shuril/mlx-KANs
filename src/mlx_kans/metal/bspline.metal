// mlx_kans/metal/bspline.metal
// Cox-de Boor B-Spline KAN kernels for Apple Silicon Metal.
// - Unrolled register paths for k=1, 2, 3 and general loop for k >= 4
// - Sparse basis forward + analytical basis backward for GEMM path
// - Vec4 fused forward & SIMD-cooperative backward for fused path

// @header
template <typename GridPtr>
inline int bspline_find_span(GridPtr t, int G, int k, float x) {
    int lo = k;
    int hi = G + k - 1;
    if (x <= t[lo]) {
        while (lo < hi && t[lo] == t[lo + 1]) lo++;
        return lo;
    }
    if (x >= t[hi + 1]) {
        while (hi > lo && t[hi] == t[hi + 1]) hi--;
        return hi;
    }
    while (lo < hi) {
        int mid = lo + ((hi - lo + 1) >> 1);
        if (x < t[mid]) {
            hi = mid - 1;
        } else {
            lo = mid;
        }
    }
    return lo;
}

inline float safe_div(float a, float b) {
    return (metal::fabs(b) > 1.17549435e-38f) ? (a / b) : 0.0f;
}

template <int K_DEG, typename GridPtr>
inline void bspline_eval_nonzero(GridPtr t, int s, float x, thread float* N) {
    if (K_DEG == 1) {
        float l1 = x - t[s];
        float r1 = t[s + 1] - x;
        float inv = safe_div(1.0f, r1 + l1);
        N[0] = r1 * inv;
        N[1] = l1 * inv;
    } else if (K_DEG == 2) {
        float l1 = x - t[s];
        float r1 = t[s + 1] - x;
        float inv1 = safe_div(1.0f, r1 + l1);
        float n0 = r1 * inv1;
        float n1 = l1 * inv1;

        float l2 = x - t[s - 1];
        float r2 = t[s + 2] - x;
        float t0 = safe_div(n0, r1 + l2);
        float t1 = safe_div(n1, r2 + l1);
        N[0] = r1 * t0;
        N[1] = l2 * t0 + r2 * t1;
        N[2] = l1 * t1;
    } else if (K_DEG == 3) {
        float l1 = x - t[s];
        float r1 = t[s + 1] - x;
        float inv1 = safe_div(1.0f, r1 + l1);
        float a0 = r1 * inv1;
        float a1 = l1 * inv1;

        float l2 = x - t[s - 1];
        float r2 = t[s + 2] - x;
        float q0 = safe_div(a0, r1 + l2);
        float q1 = safe_div(a1, r2 + l1);
        float b0 = r1 * q0;
        float b1 = l2 * q0 + r2 * q1;
        float b2 = l1 * q1;

        float l3 = x - t[s - 2];
        float r3 = t[s + 3] - x;
        float u0 = safe_div(b0, r1 + l3);
        float u1 = safe_div(b1, r2 + l2);
        float u2 = safe_div(b2, r3 + l1);
        N[0] = r1 * u0;
        N[1] = l3 * u0 + r2 * u1;
        N[2] = l2 * u1 + r3 * u2;
        N[3] = l1 * u2;
    } else {
        float left[K_DEG + 1];
        float right[K_DEG + 1];
        N[0] = 1.0f;
        for (int j = 1; j <= K_DEG; ++j) {
            left[j] = x - t[s + 1 - j];
            right[j] = t[s + j] - x;
            float saved = 0.0f;
            for (int r = 0; r < j; ++r) {
                float tmp = safe_div(N[r], right[r + 1] + left[j - r]);
                N[r] = saved + right[r + 1] * tmp;
                saved = left[j - r] * tmp;
            }
            N[j] = saved;
        }
    }
}

template <int K_DEG, typename GridPtr>
inline void bspline_eval_nonzero_deriv(GridPtr t, int s, float x, thread float* dN) {
    if (K_DEG == 1) {
        float inv = safe_div(1.0f, t[s + 1] - t[s]);
        dN[0] = -inv;
        dN[1] = inv;
    } else if (K_DEG == 2) {
        float l1 = x - t[s];
        float r1 = t[s + 1] - x;
        float inv1 = safe_div(1.0f, r1 + l1);
        float n0 = r1 * inv1;
        float n1 = l1 * inv1;
        float t0 = safe_div(n0, t[s + 1] - t[s - 1]);
        float t1 = safe_div(n1, t[s + 2] - t[s]);
        dN[0] = -2.0f * t0;
        dN[1] = 2.0f * (t0 - t1);
        dN[2] = 2.0f * t1;
    } else if (K_DEG == 3) {
        float l1 = x - t[s];
        float r1 = t[s + 1] - x;
        float inv1 = safe_div(1.0f, r1 + l1);
        float a0 = r1 * inv1;
        float a1 = l1 * inv1;

        float l2 = x - t[s - 1];
        float r2 = t[s + 2] - x;
        float q0 = safe_div(a0, r1 + l2);
        float q1 = safe_div(a1, r2 + l1);
        float b0 = r1 * q0;
        float b1 = l2 * q0 + r2 * q1;
        float b2 = l1 * q1;

        float t0 = safe_div(b0, t[s + 1] - t[s - 2]);
        float t1 = safe_div(b1, t[s + 2] - t[s - 1]);
        float t2 = safe_div(b2, t[s + 3] - t[s]);
        dN[0] = -3.0f * t0;
        dN[1] = 3.0f * (t0 - t1);
        dN[2] = 3.0f * (t1 - t2);
        dN[3] = 3.0f * t2;
    } else {
        float left[K_DEG + 1];
        float right[K_DEG + 1];
        float Nprev[K_DEG + 1];
        Nprev[0] = 1.0f;
        for (int j = 1; j < K_DEG; ++j) {
            left[j] = x - t[s + 1 - j];
            right[j] = t[s + j] - x;
            float saved = 0.0f;
            for (int r = 0; r < j; ++r) {
                float tmp = safe_div(Nprev[r], right[r + 1] + left[j - r]);
                Nprev[r] = saved + right[r + 1] * tmp;
                saved = left[j - r] * tmp;
            }
            Nprev[j] = saved;
        }
        const float fk = float(K_DEG);
        for (int r = 0; r <= K_DEG; ++r) {
            float term1 = (r > 0) ? safe_div(Nprev[r - 1], t[s + r] - t[s - K_DEG + r]) : 0.0f;
            float term2 = (r < K_DEG) ? safe_div(Nprev[r], t[s + r + 1] - t[s - K_DEG + r + 1]) : 0.0f;
            dN[r] = fk * (term1 - term2);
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
    } else if (xv >= t[K_DEG] && xv <= t[G + K_DEG]) {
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
    } else if (xv >= t[K_DEG] && xv <= t[G + K_DEG]) {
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
    } else if (xv >= t[K_DEG] && xv <= t[G + K_DEG]) {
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
    } else if (xv >= t[K_DEG] && xv <= t[G + K_DEG]) {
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
            } else if (xv >= t[K_DEG] && xv <= t[G + K_DEG]) {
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
            } else if (xv >= t[K_DEG] && xv <= t[G + K_DEG]) {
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
            } else if (xv >= t[K_DEG] && xv <= t[G + K_DEG]) {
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
    bool active = (xv >= t[K_DEG] && xv <= t[G + K_DEG]);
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
        } else if (xv >= t[K_DEG] && xv <= t[G + K_DEG]) {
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
