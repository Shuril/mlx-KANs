// mlx_kans/metal/fourier.metal
// FourierKAN (Xu et al., 2024) kernels using hardware sincos + angle-addition
// complex rotation recurrence (1 sincos call for all G harmonics).
// Basis layout: [B, D_in, 2*G] -> [cos(x), ..., cos(Gx), sin(x), ..., sin(Gx)]
// Weight layout: w_fourier [D_in, 2*G, D_out]

// @kernel: fourier_basis_fwd
// Inputs: x [B, D_in]
// Outputs: basis [B, D_in, 2*G]
// Grid: (D_in, B, 1)
// Template: T, G_FREQ
{
    int d = int(thread_position_in_grid.x);
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int G = G_FREQ;
    int twoG = 2 * G;

    if (d >= D_in || b >= B) return;

    size_t bd = size_t(b) * size_t(D_in) + size_t(d);
    float xv = float(x[bd]);
    float c1, s1;
    s1 = metal::precise::sincos(xv, c1);

    device T* out_c = basis + bd * size_t(twoG);
    device T* out_s = out_c + G;

    float ck = c1;
    float sk = s1;
    if ((G_FREQ & 3) == 0) {
        for (int k = 0; k < G_FREQ; k += 4) {
            float c0 = ck, s0 = sk;
            float nc = metal::fma(ck, c1, -sk * s1); float ns = metal::fma(sk, c1, ck * s1); ck = nc; sk = ns;
            float c_1 = ck, s_1 = sk;
            nc = metal::fma(ck, c1, -sk * s1); ns = metal::fma(sk, c1, ck * s1); ck = nc; sk = ns;
            float c_2 = ck, s_2 = sk;
            nc = metal::fma(ck, c1, -sk * s1); ns = metal::fma(sk, c1, ck * s1); ck = nc; sk = ns;
            float c_3 = ck, s_3 = sk;
            kan_store_f4(out_c + k, float4(c0, c_1, c_2, c_3));
            kan_store_f4(out_s + k, float4(s0, s_1, s_2, s_3));
            if (k + 4 < G_FREQ) {
                nc = metal::fma(ck, c1, -sk * s1); ns = metal::fma(sk, c1, ck * s1); ck = nc; sk = ns;
            }
        }
    } else {
        out_c[0] = T(ck);
        out_s[0] = T(sk);
        for (int k = 1; k < G; ++k) {
            float next_c = metal::fma(ck, c1, -sk * s1);
            float next_s = metal::fma(sk, c1, ck * s1);
            ck = next_c;
            sk = next_s;
            out_c[k] = T(ck);
            out_s[k] = T(sk);
        }
    }
}

// @kernel: fourier_basis_bwd_dx
// Exact analytical dX = sum_{k=1..G} k * (-dC_k * sin(kx) + dS_k * cos(kx))
// Inputs: x [B, D_in], dbasis [B, D_in, 2*G]
// Outputs: dx [B, D_in]
// Grid: (D_in, B, 1)
// Template: T, G_FREQ
{
    int d = int(thread_position_in_grid.x);
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int G = G_FREQ;
    int twoG = 2 * G;

    if (d >= D_in || b >= B) return;

    size_t bd = size_t(b) * size_t(D_in) + size_t(d);
    float xv = float(x[bd]);
    float c1, s1;
    s1 = metal::precise::sincos(xv, c1);

    auto dc = dbasis + bd * size_t(twoG);
    auto ds = dc + G;

    float ck = c1;
    float sk = s1;
    float acc = 0.0f;
    if ((G_FREQ & 3) == 0) {
        for (int k = 0; k < G_FREQ; k += 4) {
            float4 dcv = kan_load_f4(dc + k);
            float4 dsv = kan_load_f4(ds + k);
            float c0 = ck, s0 = sk;
            float nc = metal::fma(ck, c1, -sk * s1); float ns = metal::fma(sk, c1, ck * s1); ck = nc; sk = ns;
            float c_1 = ck, s_1 = sk;
            nc = metal::fma(ck, c1, -sk * s1); ns = metal::fma(sk, c1, ck * s1); ck = nc; sk = ns;
            float c_2 = ck, s_2 = sk;
            nc = metal::fma(ck, c1, -sk * s1); ns = metal::fma(sk, c1, ck * s1); ck = nc; sk = ns;
            float c_3 = ck, s_3 = sk;
            float4 fv = float4(float(k + 1), float(k + 2), float(k + 3), float(k + 4));
            float4 cv = float4(c0, c_1, c_2, c_3);
            float4 sv = float4(s0, s_1, s_2, s_3);
            acc += metal::dot(fv, dsv * cv - dcv * sv);
            if (k + 4 < G_FREQ) {
                nc = metal::fma(ck, c1, -sk * s1); ns = metal::fma(sk, c1, ck * s1); ck = nc; sk = ns;
            }
        }
    } else {
        acc = -float(dc[0]) * sk + float(ds[0]) * ck;
        for (int k = 1; k < G; ++k) {
            float next_c = metal::fma(ck, c1, -sk * s1);
            float next_s = metal::fma(sk, c1, ck * s1);
            ck = next_c;
            sk = next_s;
            float fk = float(k + 1);
            acc = metal::fma(fk, (-float(dc[k]) * sk + float(ds[k]) * ck), acc);
        }
    }
    dx[bd] = T(acc);
}

// @kernel: fourier_basis_act_fwd
// Fused Fourier basis [B, D_in, 2*G] + base activation act_x [B, D_in] in one kernel.
// Inputs: x [B, D_in]
// Outputs: basis [B, D_in, 2*G], act_x [B, D_in]
// Grid: (D_in, B, 1)
// Template: T, G_FREQ, ACT
{
    int d = int(thread_position_in_grid.x);
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int G = G_FREQ;
    int twoG = 2 * G;

    if (d >= D_in || b >= B) return;

    size_t bd = size_t(b) * size_t(D_in) + size_t(d);
    float xv = float(x[bd]);
    act_x[bd] = T(kan_base_act<ACT>(xv));

    float c1, s1;
    s1 = metal::precise::sincos(xv, c1);

    device T* out_c = basis + bd * size_t(twoG);
    device T* out_s = out_c + G;

    float ck = c1;
    float sk = s1;
    if ((G_FREQ & 3) == 0) {
        for (int k = 0; k < G_FREQ; k += 4) {
            float c0 = ck, s0 = sk;
            float nc = metal::fma(ck, c1, -sk * s1); float ns = metal::fma(sk, c1, ck * s1); ck = nc; sk = ns;
            float c_1 = ck, s_1 = sk;
            nc = metal::fma(ck, c1, -sk * s1); ns = metal::fma(sk, c1, ck * s1); ck = nc; sk = ns;
            float c_2 = ck, s_2 = sk;
            nc = metal::fma(ck, c1, -sk * s1); ns = metal::fma(sk, c1, ck * s1); ck = nc; sk = ns;
            float c_3 = ck, s_3 = sk;
            kan_store_f4(out_c + k, float4(c0, c_1, c_2, c_3));
            kan_store_f4(out_s + k, float4(s0, s_1, s_2, s_3));
            if (k + 4 < G_FREQ) {
                nc = metal::fma(ck, c1, -sk * s1); ns = metal::fma(sk, c1, ck * s1); ck = nc; sk = ns;
            }
        }
    } else {
        out_c[0] = T(ck);
        out_s[0] = T(sk);
        for (int k = 1; k < G; ++k) {
            float next_c = metal::fma(ck, c1, -sk * s1);
            float next_s = metal::fma(sk, c1, ck * s1);
            ck = next_c;
            sk = next_s;
            out_c[k] = T(ck);
            out_s[k] = T(sk);
        }
    }
}

// @kernel: fourier_basis_act_bwd_dx
// Fused Fourier + base activation analytical dX in one kernel.
// Inputs: x [B, D_in], dbasis [B, D_in, 2*G], dact_x [B, D_in]
// Outputs: dx [B, D_in]
// Grid: (D_in, B, 1)
// Template: T, G_FREQ, ACT
{
    int d = int(thread_position_in_grid.x);
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int G = G_FREQ;
    int twoG = 2 * G;

    if (d >= D_in || b >= B) return;

    size_t bd = size_t(b) * size_t(D_in) + size_t(d);
    float xv = float(x[bd]);
    float c1, s1;
    s1 = metal::precise::sincos(xv, c1);

    auto dc = dbasis + bd * size_t(twoG);
    auto ds = dc + G;

    float ck = c1;
    float sk = s1;
    float acc = float(dact_x[bd]) * kan_base_act_deriv<ACT>(xv);
    if ((G_FREQ & 3) == 0) {
        for (int k = 0; k < G_FREQ; k += 4) {
            float4 dcv = kan_load_f4(dc + k);
            float4 dsv = kan_load_f4(ds + k);
            float c0 = ck, s0 = sk;
            float nc = metal::fma(ck, c1, -sk * s1); float ns = metal::fma(sk, c1, ck * s1); ck = nc; sk = ns;
            float c_1 = ck, s_1 = sk;
            nc = metal::fma(ck, c1, -sk * s1); ns = metal::fma(sk, c1, ck * s1); ck = nc; sk = ns;
            float c_2 = ck, s_2 = sk;
            nc = metal::fma(ck, c1, -sk * s1); ns = metal::fma(sk, c1, ck * s1); ck = nc; sk = ns;
            float c_3 = ck, s_3 = sk;
            float4 fv = float4(float(k + 1), float(k + 2), float(k + 3), float(k + 4));
            float4 cv = float4(c0, c_1, c_2, c_3);
            float4 sv = float4(s0, s_1, s_2, s_3);
            acc += metal::dot(fv, dsv * cv - dcv * sv);
            if (k + 4 < G_FREQ) {
                nc = metal::fma(ck, c1, -sk * s1); ns = metal::fma(sk, c1, ck * s1); ck = nc; sk = ns;
            }
        }
    } else {
        acc += -float(dc[0]) * sk + float(ds[0]) * ck;
        for (int k = 1; k < G; ++k) {
            float next_c = metal::fma(ck, c1, -sk * s1);
            float next_s = metal::fma(sk, c1, ck * s1);
            ck = next_c;
            sk = next_s;
            float fk = float(k + 1);
            acc = metal::fma(fk, (-float(dc[k]) * sk + float(ds[k]) * ck), acc);
        }
    }
    dx[bd] = T(acc);
}

// @kernel: fourier_fwd_fused
// Vec4 4-output-per-thread zero-materialization fused forward (4x fewer sincos and rotations).
// Inputs: x [B, D_in], w_fourier [D_in, 2*G, D_out], w_base [D_in, D_out], bias [D_out]
// Outputs: y [B, D_out]
// Grid: ((D_out + 3) / 4, B, 1)
// Template: T, ACT, HAS_BIAS
{
    int o0 = int(thread_position_in_grid.x) * 4;
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int twoG = w_fourier_shape[1];
    int G = twoG >> 1;
    int D_out = w_fourier_shape[2];

    if (o0 >= D_out || b >= B) return;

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
            float c1, s1;
            s1 = metal::precise::sincos(xv, c1);
            float ck = c1;
            float sk = s1;

            size_t wc_base = size_t(d) * size_t(twoG) * size_t(D_out) + size_t(o0);
            size_t ws_base = wc_base + size_t(G) * size_t(D_out);

            acc = metal::fma(float4(ck), kan_load_f4(w_fourier + wc_base), acc);
            acc = metal::fma(float4(sk), kan_load_f4(w_fourier + ws_base), acc);

            for (int k = 1; k < G; ++k) {
                float next_c = metal::fma(ck, c1, -sk * s1);
                float next_s = metal::fma(sk, c1, ck * s1);
                ck = next_c;
                sk = next_s;
                acc = metal::fma(float4(ck), kan_load_f4(w_fourier + wc_base + size_t(k) * size_t(D_out)), acc);
                acc = metal::fma(float4(sk), kan_load_f4(w_fourier + ws_base + size_t(k) * size_t(D_out)), acc);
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
            float c1, s1;
            s1 = metal::precise::sincos(xv, c1);
            float ck = c1;
            float sk = s1;

            size_t wc_base = size_t(d) * size_t(twoG) * size_t(D_out) + size_t(o0);
            size_t ws_base = wc_base + size_t(G) * size_t(D_out);

            acc0 = metal::fma(ck, float(w_fourier[wc_base]), acc0);
            acc1 = metal::fma(ck, float(w_fourier[wc_base + 1]), acc1);
            acc2 = metal::fma(ck, float(w_fourier[wc_base + 2]), acc2);
            acc3 = metal::fma(ck, float(w_fourier[wc_base + 3]), acc3);

            acc0 = metal::fma(sk, float(w_fourier[ws_base]), acc0);
            acc1 = metal::fma(sk, float(w_fourier[ws_base + 1]), acc1);
            acc2 = metal::fma(sk, float(w_fourier[ws_base + 2]), acc2);
            acc3 = metal::fma(sk, float(w_fourier[ws_base + 3]), acc3);

            for (int k = 1; k < G; ++k) {
                float next_c = metal::fma(ck, c1, -sk * s1);
                float next_s = metal::fma(sk, c1, ck * s1);
                ck = next_c;
                sk = next_s;
                size_t rc = wc_base + size_t(k) * size_t(D_out);
                size_t rs = ws_base + size_t(k) * size_t(D_out);
                acc0 = metal::fma(ck, float(w_fourier[rc]), acc0);
                acc1 = metal::fma(ck, float(w_fourier[rc + 1]), acc1);
                acc2 = metal::fma(ck, float(w_fourier[rc + 2]), acc2);
                acc3 = metal::fma(ck, float(w_fourier[rc + 3]), acc3);

                acc0 = metal::fma(sk, float(w_fourier[rs]), acc0);
                acc1 = metal::fma(sk, float(w_fourier[rs + 1]), acc1);
                acc2 = metal::fma(sk, float(w_fourier[rs + 2]), acc2);
                acc3 = metal::fma(sk, float(w_fourier[rs + 3]), acc3);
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
            float c1, s1;
            s1 = metal::precise::sincos(xv, c1);
            float ck = c1;
            float sk = s1;

            size_t wc_base = size_t(d) * size_t(twoG) * size_t(D_out) + size_t(o0);
            size_t ws_base = wc_base + size_t(G) * size_t(D_out);

            if (rem > 0) {
                acc0 = metal::fma(ck, float(w_fourier[wc_base]), acc0);
                acc0 = metal::fma(sk, float(w_fourier[ws_base]), acc0);
            }
            if (rem > 1) {
                acc1 = metal::fma(ck, float(w_fourier[wc_base + 1]), acc1);
                acc1 = metal::fma(sk, float(w_fourier[ws_base + 1]), acc1);
            }
            if (rem > 2) {
                acc2 = metal::fma(ck, float(w_fourier[wc_base + 2]), acc2);
                acc2 = metal::fma(sk, float(w_fourier[ws_base + 2]), acc2);
            }

            for (int k = 1; k < G; ++k) {
                float next_c = metal::fma(ck, c1, -sk * s1);
                float next_s = metal::fma(sk, c1, ck * s1);
                ck = next_c;
                sk = next_s;
                size_t rc = wc_base + size_t(k) * size_t(D_out);
                size_t rs = ws_base + size_t(k) * size_t(D_out);
                if (rem > 0) {
                    acc0 = metal::fma(ck, float(w_fourier[rc]), acc0);
                    acc0 = metal::fma(sk, float(w_fourier[rs]), acc0);
                }
                if (rem > 1) {
                    acc1 = metal::fma(ck, float(w_fourier[rc + 1]), acc1);
                    acc1 = metal::fma(sk, float(w_fourier[rs + 1]), acc1);
                }
                if (rem > 2) {
                    acc2 = metal::fma(ck, float(w_fourier[rc + 2]), acc2);
                    acc2 = metal::fma(sk, float(w_fourier[rs + 2]), acc2);
                }
            }
        }
        size_t y_off = size_t(b) * size_t(D_out) + size_t(o0);
        if (rem > 0) y[y_off] = T(acc0);
        if (rem > 1) y[y_off + 1] = T(acc1);
        if (rem > 2) y[y_off + 2] = T(acc2);
    }
}
