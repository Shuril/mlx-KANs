// mlx_kans/metal/relukan.metal
// Sparse-support ReLU-KAN kernels (basis+GEMM and fused forward paths).
// Basis R_i(x) = C * [ReLU(e_i - x) * ReLU(x - s_i)]^2, where C = 16 / W^4.

// @header
inline float relukan_pos(float xv, float x_anchor, float u_anchor, float inv_h) {
    if (inv_h > 1e20f && metal::fabs(x_anchor) < 1e15f) {
        const float INV_S = 5.421010862427522e-20f; // 2^-64
        return metal::fma(kan_scale_p64(xv) - kan_scale_p64(x_anchor), inv_h * INV_S, u_anchor);
    }
    return metal::fma(xv - x_anchor, inv_h, u_anchor);
}

// @kernel: relukan_basis_fwd
// Evaluates sparse ReLU-KAN basis [B, D_in, K] in ONE zero-spill kernel
// Inputs: x [B, D_in], params [5]: [x_anchor, u_anchor, inv_h, inv_W, float(K)]
// Outputs: basis [B, D_in, K]
// Grid: (D_in, B, 1)
// Template: T, K_PHASE
{
    int d = int(thread_position_in_grid.x);
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int K = int(params[4]);

    if (d >= D_in || b >= B) return;

    float x_anchor = params[0];
    float u_anchor = params[1];
    float inv_h = params[2];

    size_t bd = size_t(b) * size_t(D_in) + size_t(d);
    device T* out = basis + bd * size_t(K);
    float xv = float(x[bd]);
    if (metal::isnan(xv)) {
        for (int i = 0; i < K; ++i) out[i] = T(xv);
        return;
    }
    float pos = relukan_pos(xv, x_anchor, u_anchor, inv_h);
    if (pos > -float(K_PHASE + 1) && pos < float(K + 1)) {
        int i0 = int(metal::floor(pos));
        int i_start = metal::max(0, i0);
        int i_end = metal::min(K - 1, i0 + K_PHASE);
        float inv_kp1 = 1.0f / float(K_PHASE + 1);
        if ((K & 3) == 0) {
            for (int i = 0; i < K; i += 4) kan_store_f4(out + i, float4(0.0f));
            for (int i = i_start; i <= i_end; ++i) {
                float t1 = (float(i + 1) - pos) * inv_kp1;
                float t2 = 1.0f - t1;
                if (t1 > 0.0f && t2 > 0.0f) {
                    float q = 4.0f * t1 * t2;
                    out[i] = T(q * q);
                }
            }
        } else {
            for (int i = 0; i < i_start; ++i) out[i] = T(0.0f);
            for (int i = i_start; i <= i_end; ++i) {
                float t1 = (float(i + 1) - pos) * inv_kp1;
                float t2 = 1.0f - t1;
                if (t1 > 0.0f && t2 > 0.0f) {
                    float q = 4.0f * t1 * t2;
                    out[i] = T(q * q);
                } else {
                    out[i] = T(0.0f);
                }
            }
            for (int i = i_end + 1; i < K; ++i) out[i] = T(0.0f);
        }
    } else if ((K & 3) == 0) {
        for (int i = 0; i < K; i += 4) kan_store_f4(out + i, float4(0.0f));
    } else {
        for (int i = 0; i < K; ++i) out[i] = T(0.0f);
    }
}

// @kernel: relukan_basis_bwd_dx
// Sparse analytical dX from dBasis [B, D_in, K] (reads only k+1 active intervals)
// Inputs: x [B, D_in], dbasis [B, D_in, K], params [5]
// Outputs: dx [B, D_in]
// Grid: (D_in, B, 1)
// Template: T, K_PHASE
{
    int d = int(thread_position_in_grid.x);
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int K = dbasis_shape[2];

    if (d >= D_in || b >= B) return;

    float x_anchor = params[0];
    float u_anchor = params[1];
    float inv_h = params[2];
    float inv_W = params[3];

    size_t bd = size_t(b) * size_t(D_in) + size_t(d);
    float xv = float(x[bd]);
    float pos = relukan_pos(xv, x_anchor, u_anchor, inv_h);
    float acc = 0.0f;
    if (metal::isnan(xv)) {
        acc = xv;
    } else if (pos > -float(K_PHASE + 1) && pos < float(K + 1)) {
        int i0 = int(metal::floor(pos));
        int i_start = metal::max(0, i0);
        int i_end = metal::min(K - 1, i0 + K_PHASE);

        float inv_kp1 = 1.0f / float(K_PHASE + 1);
        auto db = dbasis + bd * size_t(K);
        for (int i = i_start; i <= i_end; ++i) {
            float t1 = (float(i + 1) - pos) * inv_kp1;
            float t2 = 1.0f - t1;
            if (t1 > 0.0f && t2 > 0.0f) {
                float q = 4.0f * t1 * t2;
                float dR = 8.0f * inv_W * q * (t1 - t2);
                acc = metal::fma(float(db[i]), dR, acc);
            }
        }
    }
    dx[bd] = T(acc);
}

// @kernel: relukan_basis_act_fwd
// Fused sparse ReLU-KAN basis [B, D_in, K] + base activation act_x [B, D_in] in one kernel.
// Inputs: x [B, D_in], params [5]: [x_anchor, u_anchor, inv_h, inv_W, float(K)]
// Outputs: basis [B, D_in, K], act_x [B, D_in]
// Grid: (D_in, B, 1)
// Template: T, K_PHASE, ACT
{
    int d = int(thread_position_in_grid.x);
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int K = int(params[4]);

    if (d >= D_in || b >= B) return;

    float x_anchor = params[0];
    float u_anchor = params[1];
    float inv_h = params[2];

    size_t bd = size_t(b) * size_t(D_in) + size_t(d);
    float xv = float(x[bd]);
    act_x[bd] = T(kan_base_act<ACT>(xv));

    device T* out = basis + bd * size_t(K);
    if (metal::isnan(xv)) {
        for (int i = 0; i < K; ++i) out[i] = T(xv);
        return;
    }
    float pos = relukan_pos(xv, x_anchor, u_anchor, inv_h);
    if (pos > -float(K_PHASE + 1) && pos < float(K + 1)) {
        int i0 = int(metal::floor(pos));
        int i_start = metal::max(0, i0);
        int i_end = metal::min(K - 1, i0 + K_PHASE);
        float inv_kp1 = 1.0f / float(K_PHASE + 1);
        if ((K & 3) == 0) {
            for (int i = 0; i < K; i += 4) kan_store_f4(out + i, float4(0.0f));
            for (int i = i_start; i <= i_end; ++i) {
                float t1 = (float(i + 1) - pos) * inv_kp1;
                float t2 = 1.0f - t1;
                if (t1 > 0.0f && t2 > 0.0f) {
                    float q = 4.0f * t1 * t2;
                    out[i] = T(q * q);
                }
            }
        } else {
            for (int i = 0; i < i_start; ++i) out[i] = T(0.0f);
            for (int i = i_start; i <= i_end; ++i) {
                float t1 = (float(i + 1) - pos) * inv_kp1;
                float t2 = 1.0f - t1;
                if (t1 > 0.0f && t2 > 0.0f) {
                    float q = 4.0f * t1 * t2;
                    out[i] = T(q * q);
                } else {
                    out[i] = T(0.0f);
                }
            }
            for (int i = i_end + 1; i < K; ++i) out[i] = T(0.0f);
        }
    } else if ((K & 3) == 0) {
        for (int i = 0; i < K; i += 4) kan_store_f4(out + i, float4(0.0f));
    } else {
        for (int i = 0; i < K; ++i) out[i] = T(0.0f);
    }
}

// @kernel: relukan_basis_act_bwd_dx
// Fused sparse ReLU-KAN + base activation analytical dX in one kernel.
// Inputs: x [B, D_in], dbasis [B, D_in, K], dact_x [B, D_in], params [5]
// Outputs: dx [B, D_in]
// Grid: (D_in, B, 1)
// Template: T, K_PHASE, ACT
{
    int d = int(thread_position_in_grid.x);
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int K = dbasis_shape[2];

    if (d >= D_in || b >= B) return;

    float x_anchor = params[0];
    float u_anchor = params[1];
    float inv_h = params[2];
    float inv_W = params[3];

    size_t bd = size_t(b) * size_t(D_in) + size_t(d);
    float xv = float(x[bd]);
    float pos = relukan_pos(xv, x_anchor, u_anchor, inv_h);
    float acc = float(dact_x[bd]) * kan_base_act_deriv<ACT>(xv);
    if (metal::isnan(xv)) {
        acc = xv;
    } else if (pos > -float(K_PHASE + 1) && pos < float(K + 1)) {
        int i0 = int(metal::floor(pos));
        int i_start = metal::max(0, i0);
        int i_end = metal::min(K - 1, i0 + K_PHASE);

        float inv_kp1 = 1.0f / float(K_PHASE + 1);
        auto db = dbasis + bd * size_t(K);
        for (int i = i_start; i <= i_end; ++i) {
            float t1 = (float(i + 1) - pos) * inv_kp1;
            float t2 = 1.0f - t1;
            if (t1 > 0.0f && t2 > 0.0f) {
                float q = 4.0f * t1 * t2;
                float dR = 8.0f * inv_W * q * (t1 - t2);
                acc = metal::fma(float(db[i]), dR, acc);
            }
        }
    }
    dx[bd] = T(acc);
}

// @kernel: relukan_fwd_fused
// Vec4 fused sparse forward for small batch inference
// Inputs: x [B, D_in], w_relu [D_in, K, D_out], w_base [D_in, D_out], bias [D_out], params [5]
// Outputs: y [B, D_out]
// Grid: ((D_out + 3) / 4, B, 1)
// Template: T, K_PHASE, ACT, HAS_BIAS
{
    int o0 = int(thread_position_in_grid.x) * 4;
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int K = w_relu_shape[1];
    int D_out = w_relu_shape[2];

    if (o0 >= D_out || b >= B) return;

    float x_anchor = params[0];
    float u_anchor = params[1];
    float inv_h = params[2];

    int rem = metal::min(4, D_out - o0);
    float acc0 = (HAS_BIAS && rem > 0) ? float(bias[o0]) : 0.0f;
    float acc1 = (HAS_BIAS && rem > 1) ? float(bias[o0 + 1]) : 0.0f;
    float acc2 = (HAS_BIAS && rem > 2) ? float(bias[o0 + 2]) : 0.0f;
    float acc3 = (HAS_BIAS && rem > 3) ? float(bias[o0 + 3]) : 0.0f;
    auto xb = x + size_t(b) * size_t(D_in);

    if (rem == 4 && ((D_out & 3) == 0)) {
        float4 acc = float4(acc0, acc1, acc2, acc3);
        for (int d = 0; d < D_in; ++d) {
            float xv = float(xb[d]);
            if (ACT > 0) {
                float act_v = kan_base_act<ACT>(xv);
                acc = metal::fma(kan_load_f4(w_base + size_t(d) * size_t(D_out) + size_t(o0)), float4(act_v), acc);
            }
            float pos = relukan_pos(xv, x_anchor, u_anchor, inv_h);
            if (metal::isnan(xv)) {
                acc += float4(xv);
            } else if (pos > -float(K_PHASE + 1) && pos < float(K + 1)) {
                int i0 = int(metal::floor(pos));
                int i_start = metal::max(0, i0);
                int i_end = metal::min(K - 1, i0 + K_PHASE);
                float inv_kp1 = 1.0f / float(K_PHASE + 1);
                size_t w_d = size_t(d) * size_t(K) * size_t(D_out) + size_t(o0);
                for (int i = i_start; i <= i_end; ++i) {
                    float t1 = (float(i + 1) - pos) * inv_kp1;
                    float t2 = 1.0f - t1;
                    if (t1 > 0.0f && t2 > 0.0f) {
                        float q = 4.0f * t1 * t2;
                        float r = q * q;
                        acc = metal::fma(float4(r), kan_load_f4(w_relu + w_d + size_t(i) * size_t(D_out)), acc);
                    }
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
            float pos = relukan_pos(xv, x_anchor, u_anchor, inv_h);
            if (metal::isnan(xv)) {
                acc0 += xv; acc1 += xv; acc2 += xv; acc3 += xv;
            } else if (pos > -float(K_PHASE + 1) && pos < float(K + 1)) {
                int i0 = int(metal::floor(pos));
                int i_start = metal::max(0, i0);
                int i_end = metal::min(K - 1, i0 + K_PHASE);
                float inv_kp1 = 1.0f / float(K_PHASE + 1);
                size_t w_d = size_t(d) * size_t(K) * size_t(D_out) + size_t(o0);
                for (int i = i_start; i <= i_end; ++i) {
                    float t1 = (float(i + 1) - pos) * inv_kp1;
                    float t2 = 1.0f - t1;
                    if (t1 > 0.0f && t2 > 0.0f) {
                        float q = 4.0f * t1 * t2;
                        float r = q * q;
                        size_t row = w_d + size_t(i) * size_t(D_out);
                        acc0 = metal::fma(r, float(w_relu[row]), acc0);
                        acc1 = metal::fma(r, float(w_relu[row + 1]), acc1);
                        acc2 = metal::fma(r, float(w_relu[row + 2]), acc2);
                        acc3 = metal::fma(r, float(w_relu[row + 3]), acc3);
                    }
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
            float pos = relukan_pos(xv, x_anchor, u_anchor, inv_h);
            if (metal::isnan(xv)) {
                if (rem > 0) acc0 += xv;
                if (rem > 1) acc1 += xv;
                if (rem > 2) acc2 += xv;
            } else if (pos > -float(K_PHASE + 1) && pos < float(K + 1)) {
                int i0 = int(metal::floor(pos));
                int i_start = metal::max(0, i0);
                int i_end = metal::min(K - 1, i0 + K_PHASE);
                float inv_kp1 = 1.0f / float(K_PHASE + 1);
                size_t w_d = size_t(d) * size_t(K) * size_t(D_out) + size_t(o0);
                for (int i = i_start; i <= i_end; ++i) {
                    float t1 = (float(i + 1) - pos) * inv_kp1;
                    float t2 = 1.0f - t1;
                    if (t1 > 0.0f && t2 > 0.0f) {
                        float q = 4.0f * t1 * t2;
                        float r = q * q;
                        size_t row = w_d + size_t(i) * size_t(D_out);
                        if (rem > 0) acc0 = metal::fma(r, float(w_relu[row]), acc0);
                        if (rem > 1) acc1 = metal::fma(r, float(w_relu[row + 1]), acc1);
                        if (rem > 2) acc2 = metal::fma(r, float(w_relu[row + 2]), acc2);
                    }
                }
            }
        }
        size_t y_off = size_t(b) * size_t(D_out) + size_t(o0);
        if (rem > 0) y[y_off] = T(acc0);
        if (rem > 1) y[y_off + 1] = T(acc1);
        if (rem > 2) y[y_off + 2] = T(acc2);
    }
}
