// mlx_kans/metal/wavelet.metal
// WavKAN (Bozorgasl & Chen, 2024) zero-3D-allocation fused forward & backward.
// Parameter layout: w_wav, mu, scale, w_base all [D_in, D_out] (coalesced across D_out).
// WAVELET_TYPE template:
//   0 = Mexican Hat (Ricker): (1 - t^2) * exp(-0.5 * t^2)
//   1 = Morlet:               cos(5t) * exp(-0.5 * t^2)
//   2 = DoG:                  -t * exp(-0.5 * t^2)
//   3 = Shannon (sinc(2t)):   sin(2*pi*t) / (2*pi*t)

// @header
template <int WTYPE>
inline float eval_wavelet_fwd(float t) {
    if (WTYPE < 3 && metal::fabs(t) > 13.5f) {
        return 0.0f;
    }
    if (WTYPE == 0) {
        float t2 = t * t;
        return (1.0f - t2) * metal::exp(-0.5f * t2);
    } else if (WTYPE == 1) {
        return metal::cos(5.0f * t) * metal::exp(-0.5f * t * t);
    } else if (WTYPE == 2) {
        return -t * metal::exp(-0.5f * t * t);
    } else {
        const float two_pi = 6.283185307179586f;
        float u = two_pi * t;
        if (metal::isinf(u)) {
            return 0.0f;
        } else if (metal::fabs(u) < 0.5f) {
            float u2 = u * u;
            return 1.0f - u2 * (1.0f / 6.0f - u2 * (1.0f / 120.0f - u2 * (1.0f / 5040.0f - u2 * (1.0f / 362880.0f))));
        } else {
            return metal::precise::sin(u) / u;
        }
    }
}

template <int WTYPE>
inline float eval_wavelet_deriv(float t) {
    if (WTYPE < 3 && metal::fabs(t) > 13.5f) {
        return 0.0f;
    }
    if (WTYPE == 0) {
        float t2 = t * t;
        return t * (t2 - 3.0f) * metal::exp(-0.5f * t2);
    } else if (WTYPE == 1) {
        float t2 = t * t;
        float e = metal::exp(-0.5f * t2);
        float c5, s5;
        s5 = metal::sincos(5.0f * t, c5);
        return (-5.0f * s5 - t * c5) * e;
    } else if (WTYPE == 2) {
        float t2 = t * t;
        return (t2 - 1.0f) * metal::exp(-0.5f * t2);
    } else {
        const float two_pi = 6.283185307179586f;
        float u = two_pi * t;
        if (metal::isinf(u)) {
            return 0.0f;
        } else if (metal::fabs(u) < 0.5f) {
            float u2 = u * u;
            return -two_pi * u * (1.0f / 3.0f - u2 * (1.0f / 30.0f - u2 * (1.0f / 840.0f - u2 * (1.0f / 45360.0f))));
        } else {
            float cu, su;
            su = metal::precise::sincos(u, cu);
            return (two_pi / u) * (cu - su / u);
        }
    }
}

template <int WTYPE>
inline void eval_wavelet(float t, thread float& psi, thread float& dpsi) {
    if (WTYPE < 3 && metal::fabs(t) > 13.5f) {
        psi = 0.0f;
        dpsi = 0.0f;
        return;
    }
    if (WTYPE == 0) {
        float t2 = t * t;
        float e = metal::exp(-0.5f * t2);
        psi = (1.0f - t2) * e;
        dpsi = t * (t2 - 3.0f) * e;
    } else if (WTYPE == 1) {
        float t2 = t * t;
        float e = metal::exp(-0.5f * t2);
        float c5, s5;
        s5 = metal::sincos(5.0f * t, c5);
        psi = c5 * e;
        dpsi = (-5.0f * s5 - t * c5) * e;
    } else if (WTYPE == 2) {
        float t2 = t * t;
        float e = metal::exp(-0.5f * t2);
        psi = -t * e;
        dpsi = (t2 - 1.0f) * e;
    } else {
        const float two_pi = 6.283185307179586f;
        float u = two_pi * t;
        if (metal::isinf(u)) {
            psi = 0.0f;
            dpsi = 0.0f;
        } else if (metal::fabs(u) < 0.5f) {
            float u2 = u * u;
            psi = 1.0f - u2 * (1.0f / 6.0f - u2 * (1.0f / 120.0f - u2 * (1.0f / 5040.0f - u2 * (1.0f / 362880.0f))));
            dpsi = -two_pi * u * (1.0f / 3.0f - u2 * (1.0f / 30.0f - u2 * (1.0f / 840.0f - u2 * (1.0f / 45360.0f))));
        } else {
            float cu, su;
            su = metal::precise::sincos(u, cu);
            psi = su / u;
            dpsi = (two_pi / u) * (cu - psi);
        }
    }
}

inline float safe_scale(float s) {
    if (metal::isnan(s)) return s;
    float abs_s = metal::fabs(s);
    return (abs_s > 1e-5f) ? s : ((s >= 0.0f) ? 1e-5f : -1e-5f);
}

inline float wavelet_arg(float diff, float s_safe, float inv_s) {
    return (metal::fabs(s_safe) > 1e37f) ? (diff / s_safe) : (diff * inv_s);
}

inline float wavelet_w_div_s(float w, float s_safe, float inv_s) {
    return (metal::fabs(s_safe) > 1e37f) ? (w / s_safe) : (w * inv_s);
}

// @kernel: wavkan_fwd_fused
// 2D register-tiled (TILE_B batch rows x 4 outputs) fused forward:
// shares w_wav, mu, safe_inv_scale(scale), w_base across TILE_B batch rows.
// Inputs: x [B, D_in], w_wav [D_in, D_out], mu [D_in, D_out], scale [D_in, D_out], w_base [D_in, D_out], bias [D_out]
// Outputs: y [B, D_out]
// Grid: ((D_out + 3) / 4, (B + TILE_B - 1) / TILE_B, 1)
// Template: T, WTYPE, ACT, HAS_BIAS, TILE_B
{
    int o0 = int(thread_position_in_grid.x) * 4;
    int b0 = int(thread_position_in_grid.y) * TILE_B;
    int B = x_shape[0];
    int D_in = x_shape[1];
    int D_out = w_wav_shape[1];

    if (o0 >= D_out || b0 >= B) return;

    int rem_o = metal::min(4, D_out - o0);
    int rem_b = metal::min(TILE_B, B - b0);

    float b_0 = (HAS_BIAS && rem_o > 0) ? float(bias[o0]) : 0.0f;
    float b_1 = (HAS_BIAS && rem_o > 1) ? float(bias[o0 + 1]) : 0.0f;
    float b_2 = (HAS_BIAS && rem_o > 2) ? float(bias[o0 + 2]) : 0.0f;
    float b_3 = (HAS_BIAS && rem_o > 3) ? float(bias[o0 + 3]) : 0.0f;

    if (TILE_B == 4 && rem_o == 4 && rem_b == 4) {
        bool aligned4 = ((D_out & 3) == 0);
        float4 a0 = float4(b_0, b_1, b_2, b_3);
        float4 a1 = a0, a2 = a0, a3 = a0;
        auto xb0 = x + size_t(b0) * size_t(D_in);
        auto xb1 = xb0 + size_t(D_in);
        auto xb2 = xb1 + size_t(D_in);
        auto xb3 = xb2 + size_t(D_in);
        for (int d = 0; d < D_in; ++d) {
            float x0 = float(xb0[d]), x1 = float(xb1[d]), x2 = float(xb2[d]), x3 = float(xb3[d]);
            size_t idx = size_t(d) * size_t(D_out) + size_t(o0);
            if (ACT > 0) {
                float act0 = kan_base_act<ACT>(x0), act1 = kan_base_act<ACT>(x1);
                float act2 = kan_base_act<ACT>(x2), act3 = kan_base_act<ACT>(x3);
                float4 wb = aligned4
                    ? kan_load_f4(w_base + idx)
                    : float4(float(w_base[idx]), float(w_base[idx + 1]), float(w_base[idx + 2]), float(w_base[idx + 3]));
                a0 = metal::fma(wb, float4(act0), a0);
                a1 = metal::fma(wb, float4(act1), a1);
                a2 = metal::fma(wb, float4(act2), a2);
                a3 = metal::fma(wb, float4(act3), a3);
            }
            float4 ww = aligned4
                ? kan_load_f4(w_wav + idx)
                : float4(float(w_wav[idx]), float(w_wav[idx + 1]), float(w_wav[idx + 2]), float(w_wav[idx + 3]));
            float4 mv = aligned4
                ? kan_load_f4(mu + idx)
                : float4(float(mu[idx]), float(mu[idx + 1]), float(mu[idx + 2]), float(mu[idx + 3]));
            float4 sv = aligned4
                ? kan_load_f4(scale + idx)
                : float4(float(scale[idx]), float(scale[idx + 1]), float(scale[idx + 2]), float(scale[idx + 3]));
            float ss0 = safe_scale(sv.x), ss1 = safe_scale(sv.y);
            float ss2 = safe_scale(sv.z), ss3 = safe_scale(sv.w);
            float is0 = 1.0f / ss0, is1 = 1.0f / ss1;
            float is2 = 1.0f / ss2, is3 = 1.0f / ss3;

            a0 = metal::fma(ww, float4(
                eval_wavelet_fwd<WTYPE>(wavelet_arg(x0 - mv.x, ss0, is0)),
                eval_wavelet_fwd<WTYPE>(wavelet_arg(x0 - mv.y, ss1, is1)),
                eval_wavelet_fwd<WTYPE>(wavelet_arg(x0 - mv.z, ss2, is2)),
                eval_wavelet_fwd<WTYPE>(wavelet_arg(x0 - mv.w, ss3, is3))), a0);
            a1 = metal::fma(ww, float4(
                eval_wavelet_fwd<WTYPE>(wavelet_arg(x1 - mv.x, ss0, is0)),
                eval_wavelet_fwd<WTYPE>(wavelet_arg(x1 - mv.y, ss1, is1)),
                eval_wavelet_fwd<WTYPE>(wavelet_arg(x1 - mv.z, ss2, is2)),
                eval_wavelet_fwd<WTYPE>(wavelet_arg(x1 - mv.w, ss3, is3))), a1);
            a2 = metal::fma(ww, float4(
                eval_wavelet_fwd<WTYPE>(wavelet_arg(x2 - mv.x, ss0, is0)),
                eval_wavelet_fwd<WTYPE>(wavelet_arg(x2 - mv.y, ss1, is1)),
                eval_wavelet_fwd<WTYPE>(wavelet_arg(x2 - mv.z, ss2, is2)),
                eval_wavelet_fwd<WTYPE>(wavelet_arg(x2 - mv.w, ss3, is3))), a2);
            a3 = metal::fma(ww, float4(
                eval_wavelet_fwd<WTYPE>(wavelet_arg(x3 - mv.x, ss0, is0)),
                eval_wavelet_fwd<WTYPE>(wavelet_arg(x3 - mv.y, ss1, is1)),
                eval_wavelet_fwd<WTYPE>(wavelet_arg(x3 - mv.z, ss2, is2)),
                eval_wavelet_fwd<WTYPE>(wavelet_arg(x3 - mv.w, ss3, is3))), a3);
        }
        size_t y_off = size_t(b0) * size_t(D_out) + size_t(o0);
        if (aligned4) {
            kan_store_f4(y + y_off, a0); y_off += size_t(D_out);
            kan_store_f4(y + y_off, a1); y_off += size_t(D_out);
            kan_store_f4(y + y_off, a2); y_off += size_t(D_out);
            kan_store_f4(y + y_off, a3);
        } else {
            y[y_off] = T(a0.x); y[y_off + 1] = T(a0.y); y[y_off + 2] = T(a0.z); y[y_off + 3] = T(a0.w);
            y_off += size_t(D_out);
            y[y_off] = T(a1.x); y[y_off + 1] = T(a1.y); y[y_off + 2] = T(a1.z); y[y_off + 3] = T(a1.w);
            y_off += size_t(D_out);
            y[y_off] = T(a2.x); y[y_off + 1] = T(a2.y); y[y_off + 2] = T(a2.z); y[y_off + 3] = T(a2.w);
            y_off += size_t(D_out);
            y[y_off] = T(a3.x); y[y_off + 1] = T(a3.y); y[y_off + 2] = T(a3.z); y[y_off + 3] = T(a3.w);
        }
    } else if (TILE_B == 2 && rem_o == 4 && rem_b == 2) {
        float a00 = b_0, a01 = b_1, a02 = b_2, a03 = b_3;
        float a10 = b_0, a11 = b_1, a12 = b_2, a13 = b_3;
        auto xb0 = x + size_t(b0) * size_t(D_in);
        auto xb1 = xb0 + size_t(D_in);
        for (int d = 0; d < D_in; ++d) {
            float x0 = float(xb0[d]), x1 = float(xb1[d]);
            size_t idx = size_t(d) * size_t(D_out) + size_t(o0);
            if (ACT > 0) {
                float act0 = kan_base_act<ACT>(x0), act1 = kan_base_act<ACT>(x1);
                float wb0 = float(w_base[idx]), wb1 = float(w_base[idx + 1]);
                float wb2 = float(w_base[idx + 2]), wb3 = float(w_base[idx + 3]);
                a00 = metal::fma(wb0, act0, a00); a01 = metal::fma(wb1, act0, a01); a02 = metal::fma(wb2, act0, a02); a03 = metal::fma(wb3, act0, a03);
                a10 = metal::fma(wb0, act1, a10); a11 = metal::fma(wb1, act1, a11); a12 = metal::fma(wb2, act1, a12); a13 = metal::fma(wb3, act1, a13);
            }
            float ww0 = float(w_wav[idx]), ww1 = float(w_wav[idx + 1]);
            float ww2 = float(w_wav[idx + 2]), ww3 = float(w_wav[idx + 3]);
            float m0 = float(mu[idx]), m1 = float(mu[idx + 1]);
            float m2 = float(mu[idx + 2]), m3 = float(mu[idx + 3]);
            float ss0 = safe_scale(float(scale[idx])), ss1 = safe_scale(float(scale[idx + 1]));
            float ss2 = safe_scale(float(scale[idx + 2])), ss3 = safe_scale(float(scale[idx + 3]));
            float is0 = 1.0f / ss0, is1 = 1.0f / ss1;
            float is2 = 1.0f / ss2, is3 = 1.0f / ss3;

            a00 = metal::fma(ww0, eval_wavelet_fwd<WTYPE>(wavelet_arg(x0 - m0, ss0, is0)), a00);
            a01 = metal::fma(ww1, eval_wavelet_fwd<WTYPE>(wavelet_arg(x0 - m1, ss1, is1)), a01);
            a02 = metal::fma(ww2, eval_wavelet_fwd<WTYPE>(wavelet_arg(x0 - m2, ss2, is2)), a02);
            a03 = metal::fma(ww3, eval_wavelet_fwd<WTYPE>(wavelet_arg(x0 - m3, ss3, is3)), a03);

            a10 = metal::fma(ww0, eval_wavelet_fwd<WTYPE>(wavelet_arg(x1 - m0, ss0, is0)), a10);
            a11 = metal::fma(ww1, eval_wavelet_fwd<WTYPE>(wavelet_arg(x1 - m1, ss1, is1)), a11);
            a12 = metal::fma(ww2, eval_wavelet_fwd<WTYPE>(wavelet_arg(x1 - m2, ss2, is2)), a12);
            a13 = metal::fma(ww3, eval_wavelet_fwd<WTYPE>(wavelet_arg(x1 - m3, ss3, is3)), a13);
        }
        size_t y_off = size_t(b0) * size_t(D_out) + size_t(o0);
        y[y_off] = T(a00); y[y_off + 1] = T(a01); y[y_off + 2] = T(a02); y[y_off + 3] = T(a03);
        y_off += size_t(D_out);
        y[y_off] = T(a10); y[y_off + 1] = T(a11); y[y_off + 2] = T(a12); y[y_off + 3] = T(a13);
    } else {
        for (int rb = 0; rb < rem_b; ++rb) {
            int b = b0 + rb;
            float acc0 = b_0, acc1 = b_1, acc2 = b_2, acc3 = b_3;
            auto xb = x + size_t(b) * size_t(D_in);
            if (rem_o == 4) {
                for (int d = 0; d < D_in; ++d) {
                    float xv = float(xb[d]);
                    size_t idx = size_t(d) * size_t(D_out) + size_t(o0);
                    if (ACT > 0) {
                        float act_v = kan_base_act<ACT>(xv);
                        acc0 = metal::fma(float(w_base[idx]), act_v, acc0);
                        acc1 = metal::fma(float(w_base[idx + 1]), act_v, acc1);
                        acc2 = metal::fma(float(w_base[idx + 2]), act_v, acc2);
                        acc3 = metal::fma(float(w_base[idx + 3]), act_v, acc3);
                    }
                    acc0 = metal::fma(float(w_wav[idx]), eval_wavelet_fwd<WTYPE>((xv - float(mu[idx])) / safe_scale(float(scale[idx]))), acc0);
                    acc1 = metal::fma(float(w_wav[idx + 1]), eval_wavelet_fwd<WTYPE>((xv - float(mu[idx + 1])) / safe_scale(float(scale[idx + 1]))), acc1);
                    acc2 = metal::fma(float(w_wav[idx + 2]), eval_wavelet_fwd<WTYPE>((xv - float(mu[idx + 2])) / safe_scale(float(scale[idx + 2]))), acc2);
                    acc3 = metal::fma(float(w_wav[idx + 3]), eval_wavelet_fwd<WTYPE>((xv - float(mu[idx + 3])) / safe_scale(float(scale[idx + 3]))), acc3);
                }
                size_t y_off = size_t(b) * size_t(D_out) + size_t(o0);
                y[y_off] = T(acc0); y[y_off + 1] = T(acc1); y[y_off + 2] = T(acc2); y[y_off + 3] = T(acc3);
            } else {
                for (int d = 0; d < D_in; ++d) {
                    float xv = float(xb[d]);
                    size_t idx = size_t(d) * size_t(D_out) + size_t(o0);
                    if (ACT > 0) {
                        float act_v = kan_base_act<ACT>(xv);
                        if (rem_o > 0) acc0 = metal::fma(float(w_base[idx]), act_v, acc0);
                        if (rem_o > 1) acc1 = metal::fma(float(w_base[idx + 1]), act_v, acc1);
                        if (rem_o > 2) acc2 = metal::fma(float(w_base[idx + 2]), act_v, acc2);
                    }
                    if (rem_o > 0) acc0 = metal::fma(float(w_wav[idx]), eval_wavelet_fwd<WTYPE>((xv - float(mu[idx])) / safe_scale(float(scale[idx]))), acc0);
                    if (rem_o > 1) acc1 = metal::fma(float(w_wav[idx + 1]), eval_wavelet_fwd<WTYPE>((xv - float(mu[idx + 1])) / safe_scale(float(scale[idx + 1]))), acc1);
                    if (rem_o > 2) acc2 = metal::fma(float(w_wav[idx + 2]), eval_wavelet_fwd<WTYPE>((xv - float(mu[idx + 2])) / safe_scale(float(scale[idx + 2]))), acc2);
                }
                size_t y_off = size_t(b) * size_t(D_out) + size_t(o0);
                if (rem_o > 0) y[y_off] = T(acc0);
                if (rem_o > 1) y[y_off + 1] = T(acc1);
                if (rem_o > 2) y[y_off + 2] = T(acc2);
            }
        }
    }
}

// @kernel: wavkan_bwd_dx
// 4-batch-tiled SIMD-cooperative analytical dX kernel (32 lanes per (b_tile, d), no atomics).
// Shares w_wav, mu, safe_inv_scale(scale), and w_base loads across 4 batch rows.
// Inputs: x [B, D_in], w_wav [D_in, D_out], mu [D_in, D_out], scale [D_in, D_out], w_base [D_in, D_out], dy [B, D_out]
// Outputs: dx [B, D_in]
// Grid: (32 * D_in, (B + 3) / 4, 1), Threadgroup: (32, tg_y, 1)
// Template: T, WTYPE, ACT
{
    int lane = int(thread_index_in_simdgroup);
    int d = int(thread_position_in_grid.x) >> 5;
    int b0 = int(thread_position_in_grid.y) * 4;
    int B = x_shape[0];
    int D_in = x_shape[1];
    int D_out = w_wav_shape[1];

    if (d >= D_in || b0 >= B) return;

    int rem = metal::min(4, B - b0);
    float xv0 = float(x[size_t(b0) * size_t(D_in) + size_t(d)]);
    float xv1 = (rem > 1) ? float(x[size_t(b0 + 1) * size_t(D_in) + size_t(d)]) : 0.0f;
    float xv2 = (rem > 2) ? float(x[size_t(b0 + 2) * size_t(D_in) + size_t(d)]) : 0.0f;
    float xv3 = (rem > 3) ? float(x[size_t(b0 + 3) * size_t(D_in) + size_t(d)]) : 0.0f;

    float bd0 = (ACT > 0) ? kan_base_act_deriv<ACT>(xv0) : 0.0f;
    float bd1 = (ACT > 0 && rem > 1) ? kan_base_act_deriv<ACT>(xv1) : 0.0f;
    float bd2 = (ACT > 0 && rem > 2) ? kan_base_act_deriv<ACT>(xv2) : 0.0f;
    float bd3 = (ACT > 0 && rem > 3) ? kan_base_act_deriv<ACT>(xv3) : 0.0f;

    auto dy0 = dy + size_t(b0) * size_t(D_out);
    auto dy1 = dy + size_t(metal::min(b0 + 1, B - 1)) * size_t(D_out);
    auto dy2 = dy + size_t(metal::min(b0 + 2, B - 1)) * size_t(D_out);
    auto dy3 = dy + size_t(metal::min(b0 + 3, B - 1)) * size_t(D_out);

    size_t d_off = size_t(d) * size_t(D_out);
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;

    if (rem == 4) {
        for (int o = lane; o < D_out; o += 32) {
            size_t idx = d_off + size_t(o);
            float s_safe = safe_scale(float(scale[idx]));
            float inv_s = 1.0f / s_safe;
            float ww_is = wavelet_w_div_s(float(w_wav[idx]), s_safe, inv_s);
            float m = float(mu[idx]);
            float wb = (ACT > 0) ? float(w_base[idx]) : 0.0f;

            float ld0 = ww_is * eval_wavelet_deriv<WTYPE>(wavelet_arg(xv0 - m, s_safe, inv_s));
            float ld1 = ww_is * eval_wavelet_deriv<WTYPE>(wavelet_arg(xv1 - m, s_safe, inv_s));
            float ld2 = ww_is * eval_wavelet_deriv<WTYPE>(wavelet_arg(xv2 - m, s_safe, inv_s));
            float ld3 = ww_is * eval_wavelet_deriv<WTYPE>(wavelet_arg(xv3 - m, s_safe, inv_s));
            if (ACT > 0) {
                ld0 = metal::fma(wb, bd0, ld0);
                ld1 = metal::fma(wb, bd1, ld1);
                ld2 = metal::fma(wb, bd2, ld2);
                ld3 = metal::fma(wb, bd3, ld3);
            }
            p0 = metal::fma(float(dy0[o]), ld0, p0);
            p1 = metal::fma(float(dy1[o]), ld1, p1);
            p2 = metal::fma(float(dy2[o]), ld2, p2);
            p3 = metal::fma(float(dy3[o]), ld3, p3);
        }
        float t0 = metal::simd_sum(p0);
        float t1 = metal::simd_sum(p1);
        float t2 = metal::simd_sum(p2);
        float t3 = metal::simd_sum(p3);
        if (lane == 0) {
            dx[size_t(b0) * size_t(D_in) + size_t(d)] = T(t0);
            dx[size_t(b0 + 1) * size_t(D_in) + size_t(d)] = T(t1);
            dx[size_t(b0 + 2) * size_t(D_in) + size_t(d)] = T(t2);
            dx[size_t(b0 + 3) * size_t(D_in) + size_t(d)] = T(t3);
        }
    } else {
        for (int o = lane; o < D_out; o += 32) {
            size_t idx = d_off + size_t(o);
            float s_safe = safe_scale(float(scale[idx]));
            float inv_s = 1.0f / s_safe;
            float ww_is = wavelet_w_div_s(float(w_wav[idx]), s_safe, inv_s);
            float m = float(mu[idx]);
            float wb = (ACT > 0) ? float(w_base[idx]) : 0.0f;

            float ld0 = ww_is * eval_wavelet_deriv<WTYPE>(wavelet_arg(xv0 - m, s_safe, inv_s));
            if (ACT > 0) ld0 = metal::fma(wb, bd0, ld0);
            p0 = metal::fma(float(dy0[o]), ld0, p0);
            if (rem > 1) {
                float ld1 = ww_is * eval_wavelet_deriv<WTYPE>(wavelet_arg(xv1 - m, s_safe, inv_s));
                if (ACT > 0) ld1 = metal::fma(wb, bd1, ld1);
                p1 = metal::fma(float(dy1[o]), ld1, p1);
            }
            if (rem > 2) {
                float ld2 = ww_is * eval_wavelet_deriv<WTYPE>(wavelet_arg(xv2 - m, s_safe, inv_s));
                if (ACT > 0) ld2 = metal::fma(wb, bd2, ld2);
                p2 = metal::fma(float(dy2[o]), ld2, p2);
            }
        }
        float t0 = metal::simd_sum(p0);
        float t1 = metal::simd_sum(p1);
        float t2 = metal::simd_sum(p2);
        if (lane == 0) {
            dx[size_t(b0) * size_t(D_in) + size_t(d)] = T(t0);
            if (rem > 1) dx[size_t(b0 + 1) * size_t(D_in) + size_t(d)] = T(t1);
            if (rem > 2) dx[size_t(b0 + 2) * size_t(D_in) + size_t(d)] = T(t2);
        }
    }
}

// @kernel: wavkan_bwd_params
// Vec4 4-output-per-thread parallel reduction over B computing dW_wav, dMu, dScale together.
// (dW_base is computed via MLX tiled GEMM act(x).T @ dy to avoid redundant base_act calls.)
// Inputs: x [B, D_in], w_wav [D_in, D_out], mu [D_in, D_out], scale [D_in, D_out], dy [B, D_out]
// Outputs: dw_wav [D_in, D_out], dmu [D_in, D_out], dscale [D_in, D_out]
// Grid: ((D_out + 3) / 4, D_in, 1)
// Template: T, WTYPE
{
    int o0 = int(thread_position_in_grid.x) * 4;
    int d = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int D_out = w_wav_shape[1];

    if (o0 >= D_out || d >= D_in) return;

    int rem = metal::min(4, D_out - o0);
    size_t idx = size_t(d) * size_t(D_out) + size_t(o0);

    if (rem == 4) {
        bool aligned4 = ((D_out & 3) == 0);
        float4 wv = aligned4
            ? kan_load_f4(w_wav + idx)
            : float4(float(w_wav[idx]), float(w_wav[idx + 1]), float(w_wav[idx + 2]), float(w_wav[idx + 3]));
        float4 mv = aligned4
            ? kan_load_f4(mu + idx)
            : float4(float(mu[idx]), float(mu[idx + 1]), float(mu[idx + 2]), float(mu[idx + 3]));
        float4 rsv = aligned4
            ? kan_load_f4(scale + idx)
            : float4(float(scale[idx]), float(scale[idx + 1]), float(scale[idx + 2]), float(scale[idx + 3]));
        bool c0 = !metal::isnan(rsv.x) && (metal::fabs(rsv.x) <= 1e-5f);
        bool c1 = !metal::isnan(rsv.y) && (metal::fabs(rsv.y) <= 1e-5f);
        bool c2 = !metal::isnan(rsv.z) && (metal::fabs(rsv.z) <= 1e-5f);
        bool c3 = !metal::isnan(rsv.w) && (metal::fabs(rsv.w) <= 1e-5f);
        float ss0 = safe_scale(rsv.x), ss1 = safe_scale(rsv.y), ss2 = safe_scale(rsv.z), ss3 = safe_scale(rsv.w);
        float is0 = 1.0f / ss0, is1 = 1.0f / ss1, is2 = 1.0f / ss2, is3 = 1.0f / ss3;
        float wi0 = wavelet_w_div_s(wv.x, ss0, is0), wi1 = wavelet_w_div_s(wv.y, ss1, is1);
        float wi2 = wavelet_w_div_s(wv.z, ss2, is2), wi3 = wavelet_w_div_s(wv.w, ss3, is3);

        float aw0 = 0.0f, aw1 = 0.0f, aw2 = 0.0f, aw3 = 0.0f;
        float am0 = 0.0f, am1 = 0.0f, am2 = 0.0f, am3 = 0.0f;
        float as0 = 0.0f, as1 = 0.0f, as2 = 0.0f, as3 = 0.0f;

        for (int b = 0; b < B; ++b) {
            float xv = float(x[size_t(b) * size_t(D_in) + size_t(d)]);
            size_t dy_off = size_t(b) * size_t(D_out) + size_t(o0);
            float4 gv = aligned4
                ? kan_load_f4(dy + dy_off)
                : float4(float(dy[dy_off]), float(dy[dy_off + 1]), float(dy[dy_off + 2]), float(dy[dy_off + 3]));

            float t0 = wavelet_arg(xv - mv.x, ss0, is0), t1 = wavelet_arg(xv - mv.y, ss1, is1);
            float t2 = wavelet_arg(xv - mv.z, ss2, is2), t3 = wavelet_arg(xv - mv.w, ss3, is3);
            float p0, dp0, p1, dp1, p2, dp2, p3, dp3;
            eval_wavelet<WTYPE>(t0, p0, dp0);
            eval_wavelet<WTYPE>(t1, p1, dp1);
            eval_wavelet<WTYPE>(t2, p2, dp2);
            eval_wavelet<WTYPE>(t3, p3, dp3);

            aw0 = metal::fma(gv.x, p0, aw0);
            aw1 = metal::fma(gv.y, p1, aw1);
            aw2 = metal::fma(gv.z, p2, aw2);
            aw3 = metal::fma(gv.w, p3, aw3);

            float gd0 = gv.x * wi0 * dp0, gd1 = gv.y * wi1 * dp1, gd2 = gv.z * wi2 * dp2, gd3 = gv.w * wi3 * dp3;
            am0 -= gd0; am1 -= gd1; am2 -= gd2; am3 -= gd3;
            if (!c0 && (gd0 != 0.0f || !metal::isinf(t0))) as0 -= gd0 * t0;
            if (!c1 && (gd1 != 0.0f || !metal::isinf(t1))) as1 -= gd1 * t1;
            if (!c2 && (gd2 != 0.0f || !metal::isinf(t2))) as2 -= gd2 * t2;
            if (!c3 && (gd3 != 0.0f || !metal::isinf(t3))) as3 -= gd3 * t3;
        }

        if (aligned4) {
            kan_store_f4(dw_wav + idx, float4(aw0, aw1, aw2, aw3));
            kan_store_f4(dmu + idx, float4(am0, am1, am2, am3));
            kan_store_f4(dscale + idx, float4(c0 ? 0.0f : as0, c1 ? 0.0f : as1, c2 ? 0.0f : as2, c3 ? 0.0f : as3));
        } else {
            dw_wav[idx] = T(aw0); dw_wav[idx + 1] = T(aw1); dw_wav[idx + 2] = T(aw2); dw_wav[idx + 3] = T(aw3);
            dmu[idx] = T(am0); dmu[idx + 1] = T(am1); dmu[idx + 2] = T(am2); dmu[idx + 3] = T(am3);
            dscale[idx] = c0 ? T(0.0f) : T(as0);
            dscale[idx + 1] = c1 ? T(0.0f) : T(as1);
            dscale[idx + 2] = c2 ? T(0.0f) : T(as2);
            dscale[idx + 3] = c3 ? T(0.0f) : T(as3);
        }
    } else {
        for (int r = 0; r < rem; ++r) {
            size_t e = idx + size_t(r);
            float w = float(w_wav[e]);
            float m = float(mu[e]);
            float raw_s = float(scale[e]);
            bool s_clamped = !metal::isnan(raw_s) && (metal::fabs(raw_s) <= 1e-5f);
            float s_safe = safe_scale(raw_s);
            float inv_s = 1.0f / s_safe;
            float w_inv_s = wavelet_w_div_s(w, s_safe, inv_s);

            float acc_w = 0.0f, acc_mu = 0.0f, acc_sc = 0.0f;
            for (int b = 0; b < B; ++b) {
                float xv = float(x[size_t(b) * size_t(D_in) + size_t(d)]);
                float g = float(dy[size_t(b) * size_t(D_out) + size_t(o0 + r)]);
                float t = wavelet_arg(xv - m, s_safe, inv_s);
                float psi, dpsi;
                eval_wavelet<WTYPE>(t, psi, dpsi);

                acc_w = metal::fma(g, psi, acc_w);
                float gw_dpsi = g * w_inv_s * dpsi;
                acc_mu -= gw_dpsi;
                if (!s_clamped && (gw_dpsi != 0.0f || !metal::isinf(t))) {
                    acc_sc -= gw_dpsi * t;
                }
            }
            dw_wav[e] = T(acc_w);
            dmu[e] = T(acc_mu);
            dscale[e] = s_clamped ? T(0.0f) : T(acc_sc);
        }
    }
}
