// mlx_kans/metal/polynomial.metal
// Register-streaming orthogonal and classical polynomial KAN kernels.
// Each 3-term recurrence uses 3 scalar registers (p0, p1, pn) with no local arrays.
// POLY_TYPE template:
//   0 = Chebyshev 1st kind T_n(tanh(x))
//   1 = Chebyshev 2nd kind U_n(tanh(x))
//   2 = Jacobi P_n^(alpha, beta)(tanh(x)) [covers Legendre (0,0)]
//   3 = Probabilists' Hermite He_n(x)
//   4 = Physicists' Hermite H_n(x)
//   5 = Generalized Laguerre L_n^(alpha)(softplus(x))
//   6 = Bernstein B_{i,deg}(sigmoid(x))
//   7 = Gegenbauer (Ultraspherical) C_n^(alpha)(tanh(x)), alpha = lambda

// @header
template <typename T, int POLY_TYPE, int NORMALIZE>
inline void poly_eval_basis(float xv, float alpha, float beta, int degree, device T* out) {
    if (POLY_TYPE == 0 || POLY_TYPE == 1) {
        float u = kan_tanh(xv);
        float two_u = 2.0f * u;
        float p0 = 1.0f;
        out[0] = T(p0);
        if (degree >= 1) {
            float p1 = (POLY_TYPE == 1) ? two_u : u;
            out[1] = T(p1);
            for (int n = 2; n <= degree; ++n) {
                float pn = metal::fma(two_u, p1, -p0);
                out[n] = T(pn);
                p0 = p1;
                p1 = pn;
            }
        }
    } else if (POLY_TYPE == 2) {
        float u = kan_tanh(xv);
        float p0 = 1.0f;
        out[0] = T(p0);
        if (degree >= 1) {
            float a_p1 = alpha + 1.0f;
            float b_p1 = beta + 1.0f;
            float ab_p2 = a_p1 + b_p1;
            float ab = alpha + beta;
            float a_minus_b = alpha - beta;
            float p1 = metal::fma(0.5f * ab_p2, u, 0.5f * a_minus_b);
            out[1] = T(p1);
            for (int n = 2; n <= degree; ++n) {
                float fn = float(n);
                float fn_m2 = float(n - 2);
                float s2 = 2.0f * fn_m2 + ab_p2;
                float s1 = s2 + 1.0f;
                float s = s2 + 2.0f;
                float inv_fn = 1.0f / fn;
                float inv_2n = 0.5f * inv_fn;
                float nab = fn_m2 + ab_p2;
                float r_s1_s2 = s1 / s2;
                float r_s_s2 = s / s2;
                float r_s_nab = s / nab;
                float a1 = (a_minus_b == 0.0f) ? 0.0f : ((r_s1_s2 * a_minus_b) * (ab / nab) * inv_2n);
                float a2 = (s1 * inv_2n) * r_s_nab;
                float p_a = fn_m2 + a_p1;
                float p_b = fn_m2 + b_p1;
                float p_hi = metal::fmax(p_a, p_b);
                float p_lo = metal::fmin(p_a, p_b);
                float a3 = (p_hi / nab) * (p_lo * inv_fn) * r_s_s2;
                float pn = metal::fma(metal::fma(a2, u, a1), p1, -a3 * p0);
                out[n] = T(pn);
                p0 = p1;
                p1 = pn;
            }
        }
    } else if (POLY_TYPE == 3 || POLY_TYPE == 4) {
        float mul_f = (POLY_TYPE == 4) ? 2.0f : 1.0f;
        if (NORMALIZE) {
            float p0 = 1.0f;
            out[0] = T(p0);
            if (degree >= 1) {
                float sq_m = metal::sqrt(mul_f);
                float p1 = sq_m * xv;
                out[1] = T(p1);
                for (int n = 2; n <= degree; ++n) {
                    float fn = float(n);
                    float inv_sq = metal::rsqrt(fn);
                    float pn = metal::fma((sq_m * inv_sq) * xv, p1, -(metal::sqrt(fn - 1.0f) * inv_sq) * p0);
                    out[n] = T(pn);
                    p0 = p1;
                    p1 = pn;
                }
            }
        } else {
            float p0 = 1.0f;
            out[0] = T(p0);
            if (degree >= 1) {
                float p1 = (POLY_TYPE == 4) ? (2.0f * xv) : xv;
                out[1] = T(p1);
                for (int n = 2; n <= degree; ++n) {
                    float fn_1 = float(n - 1);
                    float pn = (POLY_TYPE == 4)
                        ? (2.0f * xv * p1 - 2.0f * fn_1 * p0)
                        : (xv * p1 - fn_1 * p0);
                    out[n] = T(pn);
                    p0 = p1;
                    p1 = pn;
                }
            }
        }
    } else if (POLY_TYPE == 5) {
        float z = kan_softplus(xv);
        if (NORMALIZE && z > 174.0f) {
            for (int n = 0; n <= degree; ++n) out[n] = T(0.0f);
        } else {
            float damp = NORMALIZE ? metal::exp(-0.5f * z) : 1.0f;
            float p0 = damp;
            out[0] = T(p0);
            if (degree >= 1) {
                float p1 = (1.0f + alpha - z) * damp;
                out[1] = T(p1);
                for (int n = 2; n <= degree; ++n) {
                    float fn = float(n);
                    float pn = ((2.0f * fn - 1.0f + alpha - z) * p1 - (fn - 1.0f + alpha) * p0) / fn;
                    out[n] = T(pn);
                    p0 = p1;
                    p1 = pn;
                }
            }
        }
    } else if (POLY_TYPE == 7) {
        float u = kan_tanh(xv);
        float p0 = 1.0f;
        out[0] = T(p0);
        if (degree >= 1) {
            float two_lam = 2.0f * alpha;
            float p1 = two_lam * u;
            out[1] = T(p1);
            for (int n = 2; n <= degree; ++n) {
                float fn = float(n);
                float inv_n = 1.0f / fn;
                float c1 = (2.0f * (fn + alpha - 1.0f)) * inv_n;
                float c2 = (fn + two_lam - 2.0f) * inv_n;
                float pn = metal::fma(c1 * u, p1, -c2 * p0);
                out[n] = T(pn);
                p0 = p1;
                p1 = pn;
            }
        }
    } else {
        float u = kan_sigmoid(xv);
        float om = 1.0f - u;
        float p[33];
        p[0] = 1.0f;
        for (int n = 1; n <= degree; ++n) {
            p[n] = u * p[n - 1];
            for (int i = n - 1; i >= 1; --i) {
                p[i] = metal::fma(om, p[i], u * p[i - 1]);
            }
            p[0] = om * p[0];
        }
        for (int i = 0; i <= degree; ++i) out[i] = T(p[i]);
    }
}

template <int POLY_TYPE, int NORMALIZE, typename DBPtr>
inline float poly_eval_bwd_dx(float xv, float alpha, float beta, int degree, DBPtr db) {
    float acc = 0.0f;
    if (POLY_TYPE == 0 || POLY_TYPE == 1) {
        float u = kan_tanh(xv);
        float du_dx = 1.0f - u * u;
        if (du_dx == 0.0f) return 0.0f;
        float two_u = 2.0f * u;
        float p0 = 1.0f, dp0 = 0.0f;
        if (degree >= 1) {
            float p1 = (POLY_TYPE == 1) ? two_u : u;
            float dp1 = (POLY_TYPE == 1) ? 2.0f : 1.0f;
            acc = metal::fma(float(db[1]), dp1, acc);
            for (int n = 2; n <= degree; ++n) {
                float pn = metal::fma(two_u, p1, -p0);
                float dpn = 2.0f * p1 + two_u * dp1 - dp0;
                acc = metal::fma(float(db[n]), dpn, acc);
                p0 = p1; p1 = pn;
                dp0 = dp1; dp1 = dpn;
            }
        }
        acc *= du_dx;
    } else if (POLY_TYPE == 2) {
        float u = kan_tanh(xv);
        float du_dx = 1.0f - u * u;
        if (du_dx == 0.0f) return 0.0f;
        float p0 = 1.0f, dp0 = 0.0f;
        if (degree >= 1) {
            float a_p1 = alpha + 1.0f;
            float b_p1 = beta + 1.0f;
            float ab_p2 = a_p1 + b_p1;
            float ab = alpha + beta;
            float a_minus_b = alpha - beta;
            float p1 = metal::fma(0.5f * ab_p2, u, 0.5f * a_minus_b);
            float dp1 = 0.5f * ab_p2;
            acc = metal::fma(float(db[1]), dp1, acc);
            for (int n = 2; n <= degree; ++n) {
                float fn = float(n);
                float fn_m2 = float(n - 2);
                float s2 = 2.0f * fn_m2 + ab_p2;
                float s1 = s2 + 1.0f;
                float s = s2 + 2.0f;
                float inv_fn = 1.0f / fn;
                float inv_2n = 0.5f * inv_fn;
                float nab = fn_m2 + ab_p2;
                float r_s1_s2 = s1 / s2;
                float r_s_s2 = s / s2;
                float r_s_nab = s / nab;
                float a1 = (a_minus_b == 0.0f) ? 0.0f : ((r_s1_s2 * a_minus_b) * (ab / nab) * inv_2n);
                float a2 = (s1 * inv_2n) * r_s_nab;
                float p_a = fn_m2 + a_p1;
                float p_b = fn_m2 + b_p1;
                float p_hi = metal::fmax(p_a, p_b);
                float p_lo = metal::fmin(p_a, p_b);
                float a3 = (p_hi / nab) * (p_lo * inv_fn) * r_s_s2;
                float a12 = metal::fma(a2, u, a1);
                float pn = metal::fma(a12, p1, -a3 * p0);
                float dpn = metal::fma(a2, p1, metal::fma(a12, dp1, -a3 * dp0));
                acc = metal::fma(float(db[n]), dpn, acc);
                p0 = p1; p1 = pn;
                dp0 = dp1; dp1 = dpn;
            }
        }
        acc *= du_dx;
    } else if (POLY_TYPE == 3 || POLY_TYPE == 4) {
        float mul_f = (POLY_TYPE == 4) ? 2.0f : 1.0f;
        if (NORMALIZE) {
            float p0 = 1.0f;
            if (degree >= 1) {
                float s_m = metal::sqrt(mul_f);
                float p1 = s_m * xv;
                acc = metal::fma(float(db[1]), s_m, acc);
                for (int n = 2; n <= degree; ++n) {
                    float fn = float(n);
                    float inv_sq = metal::rsqrt(fn);
                    float pn = metal::fma((s_m * inv_sq) * xv, p1, -(metal::sqrt(fn - 1.0f) * inv_sq) * p0);
                    float dpn = (s_m * metal::sqrt(fn)) * p1;
                    acc = metal::fma(float(db[n]), dpn, acc);
                    p0 = p1; p1 = pn;
                }
            }
        } else {
            float p0 = 1.0f;
            if (degree >= 1) {
                float p1 = (POLY_TYPE == 4) ? (2.0f * xv) : xv;
                acc = metal::fma(float(db[1]), mul_f, acc);
                for (int n = 2; n <= degree; ++n) {
                    float fn = float(n);
                    float pn = (POLY_TYPE == 4)
                        ? (2.0f * xv * p1 - 2.0f * (fn - 1.0f) * p0)
                        : (xv * p1 - (fn - 1.0f) * p0);
                    float dpn = mul_f * fn * p1;
                    acc = metal::fma(float(db[n]), dpn, acc);
                    p0 = p1; p1 = pn;
                }
            }
        }
    } else if (POLY_TYPE == 5) {
        float z = kan_softplus(xv);
        if (NORMALIZE && z > 174.0f) {
            acc = 0.0f;
        } else {
            float dz_dx = (xv < -40.0f) ? 0.0f : kan_sigmoid(xv);
            if (dz_dx == 0.0f) return 0.0f;
            float damp = NORMALIZE ? metal::exp(-0.5f * z) : 1.0f;
            float p0 = damp;
            float dp0 = NORMALIZE ? (-0.5f * p0) : 0.0f;
            if (NORMALIZE) {
                acc = metal::fma(float(db[0]), dp0, acc);
            }
            if (degree >= 1) {
                float c1 = 1.0f + alpha - z;
                float p1 = c1 * p0;
                float dp1 = -p0 + c1 * dp0;
                acc = metal::fma(float(db[1]), dp1, acc);
                for (int n = 2; n <= degree; ++n) {
                    float fn = float(n);
                    float coeff = 2.0f * fn - 1.0f + alpha - z;
                    float prev_c = fn - 1.0f + alpha;
                    float inv_n = 1.0f / fn;
                    float pn = (coeff * p1 - prev_c * p0) * inv_n;
                    float dpn = (-p1 + coeff * dp1 - prev_c * dp0) * inv_n;
                    acc = metal::fma(float(db[n]), dpn, acc);
                    p0 = p1; p1 = pn;
                    dp0 = dp1; dp1 = dpn;
                }
            }
            acc *= dz_dx;
        }
    } else if (POLY_TYPE == 7) {
        float u = kan_tanh(xv);
        float du_dx = 1.0f - u * u;
        if (du_dx == 0.0f) return 0.0f;
        float p0 = 1.0f, dp0 = 0.0f;
        if (degree >= 1) {
            float two_lam = 2.0f * alpha;
            float p1 = two_lam * u;
            float dp1 = two_lam;
            acc = metal::fma(float(db[1]), dp1, acc);
            for (int n = 2; n <= degree; ++n) {
                float fn = float(n);
                float inv_n = 1.0f / fn;
                float c1 = (2.0f * (fn + alpha - 1.0f)) * inv_n;
                float c2 = (fn + two_lam - 2.0f) * inv_n;
                float pn = metal::fma(c1 * u, p1, -c2 * p0);
                float dpn = c1 * (p1 + u * dp1) - c2 * dp0;
                acc = metal::fma(float(db[n]), dpn, acc);
                p0 = p1; p1 = pn;
                dp0 = dp1; dp1 = dpn;
            }
        }
        acc *= du_dx;
    } else {
        float u = kan_sigmoid(xv);
        float om = 1.0f - u;
        float du_dx = (xv < -40.0f || xv > 40.0f) ? 0.0f : (u * om);
        if (du_dx == 0.0f) return 0.0f;
        float p[33];
        p[0] = 1.0f;
        for (int n = 1; n < degree; ++n) {
            p[n] = u * p[n - 1];
            for (int i = n - 1; i >= 1; --i) {
                p[i] = metal::fma(om, p[i], u * p[i - 1]);
            }
            p[0] = om * p[0];
        }
        float fd = float(degree);
        for (int i = 0; i <= degree; ++i) {
            float left = (i > 0) ? p[i - 1] : 0.0f;
            float right = (i < degree) ? p[i] : 0.0f;
            acc = metal::fma(float(db[i]), fd * (left - right) * du_dx, acc);
        }
    }
    return acc;
}

// @kernel: poly_basis_fwd
// Zero-spill streaming polynomial basis [B, D_in, K]
// Inputs: x [B, D_in], params [3] ([alpha, beta, float(K)])
// Outputs: basis [B, D_in, K]
// Grid: (D_in, B, 1)
// Template: T, POLY_TYPE, NORMALIZE
{
    int d = int(thread_position_in_grid.x);
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int K = int(params[2]);
    if (d >= D_in || b >= B) return;
    size_t bd = size_t(b) * size_t(D_in) + size_t(d);
    poly_eval_basis<T, POLY_TYPE, NORMALIZE>(float(x[bd]), params[0], params[1], K - 1, basis + bd * size_t(K));
}

// @kernel: poly_basis_act_fwd
// Fused zero-spill polynomial basis [B, D_in, K] + base activation act_x [B, D_in]
// Inputs: x [B, D_in], params [3] ([alpha, beta, float(K)])
// Outputs: basis [B, D_in, K], act_x [B, D_in]
// Grid: (D_in, B, 1)
// Template: T, POLY_TYPE, NORMALIZE, ACT
{
    int d = int(thread_position_in_grid.x);
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int K = int(params[2]);
    if (d >= D_in || b >= B) return;
    size_t bd = size_t(b) * size_t(D_in) + size_t(d);
    float xv = float(x[bd]);
    act_x[bd] = T(kan_base_act<ACT>(xv));
    poly_eval_basis<T, POLY_TYPE, NORMALIZE>(xv, params[0], params[1], K - 1, basis + bd * size_t(K));
}

// @kernel: poly_basis_bwd_dx
// On-the-fly register-streaming analytical derivative dX from dBasis [B, D_in, K].
// Inputs: x [B, D_in], dbasis [B, D_in, K], params [3]
// Outputs: dx [B, D_in]
// Grid: (D_in, B, 1)
// Template: T, POLY_TYPE, NORMALIZE
{
    int d = int(thread_position_in_grid.x);
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int K = dbasis_shape[2];
    if (d >= D_in || b >= B) return;
    size_t bd = size_t(b) * size_t(D_in) + size_t(d);
    dx[bd] = T(poly_eval_bwd_dx<POLY_TYPE, NORMALIZE>(float(x[bd]), params[0], params[1], K - 1, dbasis + bd * size_t(K)));
}

// @kernel: poly_basis_act_bwd_dx
// Fused analytical backward from dBasis [B, D_in, K] + dAct_x [B, D_in] -> dX [B, D_in]
// Inputs: x [B, D_in], dbasis [B, D_in, K], dact_x [B, D_in], params [3]
// Outputs: dx [B, D_in]
// Grid: (D_in, B, 1)
// Template: T, POLY_TYPE, NORMALIZE, ACT
{
    int d = int(thread_position_in_grid.x);
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int K = dbasis_shape[2];
    if (d >= D_in || b >= B) return;
    size_t bd = size_t(b) * size_t(D_in) + size_t(d);
    float xv = float(x[bd]);
    float acc = float(dact_x[bd]) * kan_base_act_deriv<ACT>(xv)
              + poly_eval_bwd_dx<POLY_TYPE, NORMALIZE>(xv, params[0], params[1], K - 1, dbasis + bd * size_t(K));
    dx[bd] = T(acc);
}

// @kernel: poly_fwd_fused
// Vec4 4-output-per-thread streaming fused forward without basis materialization (4x fewer recurrences).
// Inputs: x [B, D_in], w_poly [D_in, K, D_out], w_base [D_in, D_out], bias [D_out], params [3]
// Outputs: y [B, D_out]
// Grid: ((D_out + 3) / 4, B, 1)
// Template: T, POLY_TYPE, NORMALIZE, ACT, HAS_BIAS
{
    int o0 = int(thread_position_in_grid.x) * 4;
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int K = w_poly_shape[1];
    int D_out = w_poly_shape[2];
    int degree = K - 1;

    if (o0 >= D_out || b >= B) return;

    int rem = metal::min(4, D_out - o0);
    float acc0 = (HAS_BIAS && rem > 0) ? float(bias[o0]) : 0.0f;
    float acc1 = (HAS_BIAS && rem > 1) ? float(bias[o0 + 1]) : 0.0f;
    float acc2 = (HAS_BIAS && rem > 2) ? float(bias[o0 + 2]) : 0.0f;
    float acc3 = (HAS_BIAS && rem > 3) ? float(bias[o0 + 3]) : 0.0f;
    auto xb = x + size_t(b) * size_t(D_in);
    float alpha = params[0];
    float beta = params[1];

#define ACCUM_POLY4(val_, row_) do { \
        size_t _r = (row_); \
        float _v = (val_); \
        if (rem == 4) { \
            acc0 = metal::fma(_v, float(w_poly[_r]), acc0); \
            acc1 = metal::fma(_v, float(w_poly[_r + 1]), acc1); \
            acc2 = metal::fma(_v, float(w_poly[_r + 2]), acc2); \
            acc3 = metal::fma(_v, float(w_poly[_r + 3]), acc3); \
        } else { \
            if (rem > 0) acc0 = metal::fma(_v, float(w_poly[_r]), acc0); \
            if (rem > 1) acc1 = metal::fma(_v, float(w_poly[_r + 1]), acc1); \
            if (rem > 2) acc2 = metal::fma(_v, float(w_poly[_r + 2]), acc2); \
        } \
    } while (0)

    for (int d = 0; d < D_in; ++d) {
        float xv = float(xb[d]);
        if (ACT > 0) {
            float act_v = kan_base_act<ACT>(xv);
            size_t wb_off = size_t(d) * size_t(D_out) + size_t(o0);
            if (rem == 4) {
                acc0 = metal::fma(float(w_base[wb_off]), act_v, acc0);
                acc1 = metal::fma(float(w_base[wb_off + 1]), act_v, acc1);
                acc2 = metal::fma(float(w_base[wb_off + 2]), act_v, acc2);
                acc3 = metal::fma(float(w_base[wb_off + 3]), act_v, acc3);
            } else {
                if (rem > 0) acc0 = metal::fma(float(w_base[wb_off]), act_v, acc0);
                if (rem > 1) acc1 = metal::fma(float(w_base[wb_off + 1]), act_v, acc1);
                if (rem > 2) acc2 = metal::fma(float(w_base[wb_off + 2]), act_v, acc2);
            }
        }
        size_t w_row = size_t(d) * size_t(K) * size_t(D_out) + size_t(o0);
        if (POLY_TYPE == 0 || POLY_TYPE == 1) {
            float u = kan_tanh(xv);
            float two_u = 2.0f * u;
            float p0 = 1.0f;
            ACCUM_POLY4(p0, w_row);
            if (degree >= 1) {
                float p1 = (POLY_TYPE == 1) ? two_u : u;
                ACCUM_POLY4(p1, w_row + size_t(D_out));
                for (int n = 2; n <= degree; ++n) {
                    float pn = metal::fma(two_u, p1, -p0);
                    ACCUM_POLY4(pn, w_row + size_t(n) * size_t(D_out));
                    p0 = p1; p1 = pn;
                }
            }
        } else if (POLY_TYPE == 2) {
            float u = kan_tanh(xv);
            float p0 = 1.0f;
            ACCUM_POLY4(p0, w_row);
            if (degree >= 1) {
                float a_p1 = alpha + 1.0f;
                float b_p1 = beta + 1.0f;
                float ab_p2 = a_p1 + b_p1;
                float ab = alpha + beta;
                float a_minus_b = alpha - beta;
                float p1 = metal::fma(0.5f * ab_p2, u, 0.5f * a_minus_b);
                ACCUM_POLY4(p1, w_row + size_t(D_out));
                for (int n = 2; n <= degree; ++n) {
                    float fn = float(n);
                    float fn_m2 = float(n - 2);
                    float s2 = 2.0f * fn_m2 + ab_p2;
                    float s1 = s2 + 1.0f;
                    float s = s2 + 2.0f;
                    float inv_fn = 1.0f / fn;
                    float inv_2n = 0.5f * inv_fn;
                    float nab = fn_m2 + ab_p2;
                    float r_s1_s2 = s1 / s2;
                    float r_s_s2 = s / s2;
                    float r_s_nab = s / nab;
                    float a1 = (a_minus_b == 0.0f) ? 0.0f : ((r_s1_s2 * a_minus_b) * (ab / nab) * inv_2n);
                    float a2 = (s1 * inv_2n) * r_s_nab;
                    float p_a = fn_m2 + a_p1;
                    float p_b = fn_m2 + b_p1;
                    float p_hi = metal::fmax(p_a, p_b);
                    float p_lo = metal::fmin(p_a, p_b);
                    float a3 = (p_hi / nab) * (p_lo * inv_fn) * r_s_s2;
                    float pn = metal::fma(metal::fma(a2, u, a1), p1, -a3 * p0);
                    ACCUM_POLY4(pn, w_row + size_t(n) * size_t(D_out));
                    p0 = p1; p1 = pn;
                }
            }
        } else if (POLY_TYPE == 3 || POLY_TYPE == 4) {
            float mul_f = (POLY_TYPE == 4) ? 2.0f : 1.0f;
            if (NORMALIZE) {
                float p0 = 1.0f;
                ACCUM_POLY4(p0, w_row);
                if (degree >= 1) {
                    float sq_m = metal::sqrt(mul_f);
                    float p1 = sq_m * xv;
                    ACCUM_POLY4(p1, w_row + size_t(D_out));
                    for (int n = 2; n <= degree; ++n) {
                        float fn = float(n);
                        float inv_sq = metal::rsqrt(fn);
                        float pn = metal::fma((sq_m * inv_sq) * xv, p1, -(metal::sqrt(fn - 1.0f) * inv_sq) * p0);
                        ACCUM_POLY4(pn, w_row + size_t(n) * size_t(D_out));
                        p0 = p1; p1 = pn;
                    }
                }
            } else {
                float p0 = 1.0f;
                ACCUM_POLY4(p0, w_row);
                if (degree >= 1) {
                    float p1 = (POLY_TYPE == 4) ? (2.0f * xv) : xv;
                    ACCUM_POLY4(p1, w_row + size_t(D_out));
                    for (int n = 2; n <= degree; ++n) {
                        float fn_1 = float(n - 1);
                        float pn = (POLY_TYPE == 4)
                            ? (2.0f * xv * p1 - 2.0f * fn_1 * p0)
                            : (xv * p1 - fn_1 * p0);
                        ACCUM_POLY4(pn, w_row + size_t(n) * size_t(D_out));
                        p0 = p1; p1 = pn;
                    }
                }
            }
        } else if (POLY_TYPE == 5) {
            float z = kan_softplus(xv);
            if (!(NORMALIZE && z > 174.0f)) {
                float damp = NORMALIZE ? metal::exp(-0.5f * z) : 1.0f;
                float p0 = damp;
                ACCUM_POLY4(p0, w_row);
                if (degree >= 1) {
                    float p1 = (1.0f + alpha - z) * damp;
                    ACCUM_POLY4(p1, w_row + size_t(D_out));
                    for (int n = 2; n <= degree; ++n) {
                        float fn = float(n);
                        float pn = ((2.0f * fn - 1.0f + alpha - z) * p1 - (fn - 1.0f + alpha) * p0) / fn;
                        ACCUM_POLY4(pn, w_row + size_t(n) * size_t(D_out));
                        p0 = p1; p1 = pn;
                    }
                }
            }
        } else if (POLY_TYPE == 7) {
            float u = kan_tanh(xv);
            float p0 = 1.0f;
            ACCUM_POLY4(p0, w_row);
            if (degree >= 1) {
                float two_lam = 2.0f * alpha;
                float p1 = two_lam * u;
                ACCUM_POLY4(p1, w_row + size_t(D_out));
                for (int n = 2; n <= degree; ++n) {
                    float fn = float(n);
                    float inv_n = 1.0f / fn;
                    float c1 = (2.0f * (fn + alpha - 1.0f)) * inv_n;
                    float c2 = (fn + two_lam - 2.0f) * inv_n;
                    float pn = metal::fma(c1 * u, p1, -c2 * p0);
                    ACCUM_POLY4(pn, w_row + size_t(n) * size_t(D_out));
                    p0 = p1; p1 = pn;
                }
            }
        } else {
            float u = kan_sigmoid(xv);
            float om = 1.0f - u;
            float p[33];
            p[0] = 1.0f;
            for (int n = 1; n <= degree; ++n) {
                p[n] = u * p[n - 1];
                for (int i = n - 1; i >= 1; --i) p[i] = metal::fma(om, p[i], u * p[i - 1]);
                p[0] = om * p[0];
            }
            for (int n = 0; n <= degree; ++n) {
                ACCUM_POLY4(p[n], w_row + size_t(n) * size_t(D_out));
            }
        }
    }
#undef ACCUM_POLY4
    size_t y_off = size_t(b) * size_t(D_out) + size_t(o0);
    if (rem == 4) {
        y[y_off] = T(acc0);
        y[y_off + 1] = T(acc1);
        y[y_off + 2] = T(acc2);
        y[y_off + 3] = T(acc3);
    } else {
        if (rem > 0) y[y_off] = T(acc0);
        if (rem > 1) y[y_off + 1] = T(acc1);
        if (rem > 2) y[y_off + 2] = T(acc2);
    }
}
