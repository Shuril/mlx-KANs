// mlx_kans/metal/rbf.metal
// FastKAN (Gaussian RBF, fixed & learnable) & FasterKAN (RSWAF sech^2) kernels.
// Weight layout: w_rbf [D_in, G, D_out], w_base [D_in, D_out]
// Centers: [G] (shared) or [D_in, G] (per-input via PER_IN_GRID template)
// Inv-scale: [G] or [D_in, G]

// @header
// MODE: 0 = Gaussian RBF exp(-u^2), 1 = RSWAF sech^2(u) = 1 - tanh^2(u)
inline float rbf_scaled_diff(float xv, float ctr, float isc) {
    if (metal::fabs(isc) > 1e20f && metal::fabs(ctr) < 1e15f) {
        const float INV_S = 5.421010862427522e-20f; // 2^-64
        return (kan_scale_p64(xv) - kan_scale_p64(ctr)) * (isc * INV_S);
    }
    return (xv - ctr) * isc;
}

inline float4 rbf_scaled_diff4(float4 vxv, float4 c, float4 s) {
    const float4 INV_S = float4(5.421010862427522e-20f);
    bool4 pre = (metal::fabs(s) > float4(1e20f)) && (metal::fabs(c) < float4(1e15f));
    float4 u_pre = (kan_scale_p64_4(vxv) - kan_scale_p64_4(c)) * (s * INV_S);
    float4 u_std = (vxv - c) * s;
    return metal::select(u_std, u_pre, pre);
}

template <int MODE>
inline float rbf_phi(float u) {
    if (MODE == 0) {
        if (metal::isnan(u)) return u;
        float u2 = metal::min(u * u, 88.0f);
        return metal::exp(-u2);
    } else {
        float th = kan_tanh(u);
        return 1.0f - th * th;
    }
}

template <int MODE>
inline float rbf_dphi_du(float u, float phi) {
    if (MODE == 0) {
        return (metal::fabs(u) > 10.0f) ? 0.0f : (-2.0f * u * phi);
    } else {
        float th = kan_tanh(u);
        return -2.0f * th * phi;
    }
}

template <int MODE>
inline float4 rbf_phi4(float4 u) {
    if (MODE == 0) {
        float4 u2 = metal::select(metal::min(u * u, float4(88.0f)), u, metal::isnan(u));
        return metal::exp(-u2);
    } else {
        float4 uc = metal::clamp(u, float4(-20.0f), float4(20.0f));
        float4 th = metal::select(metal::tanh(uc), u, metal::isnan(u));
        return float4(1.0f) - th * th;
    }
}

template <int MODE>
inline float4 rbf_dphi_du4(float4 u) {
    if (MODE == 0) {
        float4 u2 = metal::select(metal::min(u * u, float4(88.0f)), u, metal::isnan(u));
        float4 phi = metal::exp(-u2);
        return metal::select(-2.0f * u * phi, float4(0.0f), metal::fabs(u) > 10.0f);
    } else {
        float4 uc = metal::clamp(u, float4(-20.0f), float4(20.0f));
        float4 th = metal::select(metal::tanh(uc), u, metal::isnan(u));
        float4 phi = float4(1.0f) - th * th;
        return -2.0f * th * phi;
    }
}

// @kernel: rbf_fwd_fused
// Vec4 4-output-per-thread zero-materialization fused forward for FastKAN / FasterKAN (RSWAF)
// Inputs: x [B, D_in], centers [C_len], inv_scale [C_len], w_rbf [D_in, G, D_out], w_base [D_in, D_out], bias [D_out]
// Outputs: y [B, D_out]
// Grid: ((D_out + 3) / 4, B, 1)
// Template: T, MODE, ACT, HAS_BIAS, PER_IN
{
    int o0 = int(thread_position_in_grid.x) * 4;
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int G = w_rbf_shape[1];
    int D_out = w_rbf_shape[2];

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
            size_t c_off = PER_IN ? (size_t(d) * size_t(G)) : 0;
            size_t w_row = size_t(d) * size_t(G) * size_t(D_out) + size_t(o0);
            for (int g = 0; g < G; ++g) {
                float u = rbf_scaled_diff(xv, float(centers[c_off + size_t(g)]), float(inv_scale[c_off + size_t(g)]));
                float phi = rbf_phi<MODE>(u);
                acc = metal::fma(float4(phi), kan_load_f4(w_rbf + w_row + size_t(g) * size_t(D_out)), acc);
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
            size_t c_off = PER_IN ? (size_t(d) * size_t(G)) : 0;
            size_t w_row = size_t(d) * size_t(G) * size_t(D_out) + size_t(o0);
            for (int g = 0; g < G; ++g) {
                float u = rbf_scaled_diff(xv, float(centers[c_off + size_t(g)]), float(inv_scale[c_off + size_t(g)]));
                float phi = rbf_phi<MODE>(u);
                size_t r = w_row + size_t(g) * size_t(D_out);
                acc0 = metal::fma(phi, float(w_rbf[r]), acc0);
                acc1 = metal::fma(phi, float(w_rbf[r + 1]), acc1);
                acc2 = metal::fma(phi, float(w_rbf[r + 2]), acc2);
                acc3 = metal::fma(phi, float(w_rbf[r + 3]), acc3);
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
            size_t c_off = PER_IN ? (size_t(d) * size_t(G)) : 0;
            size_t w_row = size_t(d) * size_t(G) * size_t(D_out) + size_t(o0);
            for (int g = 0; g < G; ++g) {
                float u = rbf_scaled_diff(xv, float(centers[c_off + size_t(g)]), float(inv_scale[c_off + size_t(g)]));
                float phi = rbf_phi<MODE>(u);
                size_t r = w_row + size_t(g) * size_t(D_out);
                if (rem > 0) acc0 = metal::fma(phi, float(w_rbf[r]), acc0);
                if (rem > 1) acc1 = metal::fma(phi, float(w_rbf[r + 1]), acc1);
                if (rem > 2) acc2 = metal::fma(phi, float(w_rbf[r + 2]), acc2);
            }
        }
        size_t y_off = size_t(b) * size_t(D_out) + size_t(o0);
        if (rem > 0) y[y_off] = T(acc0);
        if (rem > 1) y[y_off + 1] = T(acc1);
        if (rem > 2) y[y_off + 2] = T(acc2);
    }
}

// @kernel: rbf_basis_fwd
// Evaluates RBF/RSWAF basis [B, D_in, G] with 1 thread per (d, b) and no integer division.
// Inputs: x [B, D_in], centers [C_len], inv_scale [C_len]
// Outputs: basis [B, D_in, G]
// Grid: (D_in, B, 1)
// Template: T, MODE, PER_IN
{
    int d = int(thread_position_in_grid.x);
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int G = PER_IN ? (centers_shape[0] / D_in) : centers_shape[0];

    if (d >= D_in || b >= B) return;

    size_t bd = size_t(b) * size_t(D_in) + size_t(d);
    float xv = float(x[bd]);
    size_t c_off = PER_IN ? (size_t(d) * size_t(G)) : 0;
    device T* out = basis + bd * size_t(G);
    if ((G & 3) == 0) {
        float4 vxv = float4(xv);
        for (int g = 0; g < G; g += 4) {
            float4 c = kan_load_f4(centers + c_off + size_t(g));
            float4 s = kan_load_f4(inv_scale + c_off + size_t(g));
            kan_store_f4(out + g, rbf_phi4<MODE>(rbf_scaled_diff4(vxv, c, s)));
        }
    } else {
        for (int g = 0; g < G; ++g) {
            float u = rbf_scaled_diff(xv, float(centers[c_off + size_t(g)]), float(inv_scale[c_off + size_t(g)]));
            out[g] = T(rbf_phi<MODE>(u));
        }
    }
}

// @kernel: rbf_basis_act_fwd
// Fused RBF/RSWAF basis [B, D_in, G] + base activation act_x [B, D_in] with 1 thread per (d, b).
// Inputs: x [B, D_in], centers [C_len], inv_scale [C_len]
// Outputs: basis [B, D_in, G], act_x [B, D_in]
// Grid: (D_in, B, 1)
// Template: T, MODE, PER_IN, ACT
{
    int d = int(thread_position_in_grid.x);
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int G = PER_IN ? (centers_shape[0] / D_in) : centers_shape[0];

    if (d >= D_in || b >= B) return;

    size_t bd = size_t(b) * size_t(D_in) + size_t(d);
    float xv = float(x[bd]);
    act_x[bd] = T(kan_base_act<ACT>(xv));
    size_t c_off = PER_IN ? (size_t(d) * size_t(G)) : 0;
    device T* out = basis + bd * size_t(G);
    if ((G & 3) == 0) {
        float4 vxv = float4(xv);
        for (int g = 0; g < G; g += 4) {
            float4 c = kan_load_f4(centers + c_off + size_t(g));
            float4 s = kan_load_f4(inv_scale + c_off + size_t(g));
            kan_store_f4(out + g, rbf_phi4<MODE>(rbf_scaled_diff4(vxv, c, s)));
        }
    } else {
        for (int g = 0; g < G; ++g) {
            float u = rbf_scaled_diff(xv, float(centers[c_off + size_t(g)]), float(inv_scale[c_off + size_t(g)]));
            out[g] = T(rbf_phi<MODE>(u));
        }
    }
}

// @kernel: rbf_basis_act_bwd_dx
// Fused analytical backward from dBasis [B, D_in, G] + dAct_x [B, D_in] -> dX [B, D_in]
// Inputs: x [B, D_in], centers [C_len], inv_scale [C_len], dbasis [B, D_in, G], dact_x [B, D_in]
// Outputs: dx [B, D_in]
// Grid: (D_in, B, 1)
// Template: T, MODE, PER_IN, ACT
{
    int d = int(thread_position_in_grid.x);
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int G = dbasis_shape[2];

    if (d >= D_in || b >= B) return;

    size_t bd = size_t(b) * size_t(D_in) + size_t(d);
    float xv = float(x[bd]);
    size_t c_off = PER_IN ? (size_t(d) * size_t(G)) : 0;
    auto db = dbasis + bd * size_t(G);

    float acc = float(dact_x[bd]) * kan_base_act_deriv<ACT>(xv);
    if ((G & 3) == 0) {
        float4 vxv = float4(xv);
        float4 vacc = float4(0.0f);
        for (int g = 0; g < G; g += 4) {
            float4 c = kan_load_f4(centers + c_off + size_t(g));
            float4 s = kan_load_f4(inv_scale + c_off + size_t(g));
            float4 dbv = kan_load_f4(db + g);
            float4 dphi_dx = rbf_dphi_du4<MODE>(rbf_scaled_diff4(vxv, c, s)) * s;
            vacc = metal::fma(dbv, dphi_dx, vacc);
        }
        acc += (vacc.x + vacc.y) + (vacc.z + vacc.w);
    } else {
        for (int g = 0; g < G; ++g) {
            float isc = float(inv_scale[c_off + size_t(g)]);
            float u = rbf_scaled_diff(xv, float(centers[c_off + size_t(g)]), isc);
            float phi = rbf_phi<MODE>(u);
            float dphi_dx = rbf_dphi_du<MODE>(u, phi) * isc;
            acc = metal::fma(float(db[g]), dphi_dx, acc);
        }
    }
    dx[bd] = T(acc);
}

// @kernel: rbf_basis_bwd_dx
// Fused analytical backward from dBasis [B, D_in, G] -> dX [B, D_in]
// Inputs: x [B, D_in], centers [C_len], inv_scale [C_len], dbasis [B, D_in, G]
// Outputs: dx [B, D_in]
// Grid: (D_in, B, 1)
// Template: T, MODE, PER_IN
{
    int d = int(thread_position_in_grid.x);
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int G = dbasis_shape[2];

    if (d >= D_in || b >= B) return;

    size_t bd = size_t(b) * size_t(D_in) + size_t(d);
    float xv = float(x[bd]);
    size_t c_off = PER_IN ? (size_t(d) * size_t(G)) : 0;
    auto db = dbasis + bd * size_t(G);

    float acc = 0.0f;
    if ((G & 3) == 0) {
        float4 vxv = float4(xv);
        float4 vacc = float4(0.0f);
        for (int g = 0; g < G; g += 4) {
            float4 c = kan_load_f4(centers + c_off + size_t(g));
            float4 s = kan_load_f4(inv_scale + c_off + size_t(g));
            float4 dbv = kan_load_f4(db + g);
            float4 dphi_dx = rbf_dphi_du4<MODE>(rbf_scaled_diff4(vxv, c, s)) * s;
            vacc = metal::fma(dbv, dphi_dx, vacc);
        }
        acc = (vacc.x + vacc.y) + (vacc.z + vacc.w);
    } else {
        for (int g = 0; g < G; ++g) {
            float isc = float(inv_scale[c_off + size_t(g)]);
            float u = rbf_scaled_diff(xv, float(centers[c_off + size_t(g)]), isc);
            float phi = rbf_phi<MODE>(u);
            float dphi_dx = rbf_dphi_du<MODE>(u, phi) * isc;
            acc = metal::fma(float(db[g]), dphi_dx, acc);
        }
    }
    dx[bd] = T(acc);
}

// @kernel: rbf_basis_bwd_params
// Fused backward for learnable centers & inv_scale using SIMD/chunk reduction
// Inputs: x [B, D_in], centers [C_len], inv_scale [C_len], dbasis [B, D_in, G]
// Outputs: dcenters [C_len], dinv_scale [C_len] (atomic float)
// Grid: (G, D_in, num_chunks)
// Template: T, MODE, PER_IN, CHUNK_B
{
    int g = int(thread_position_in_grid.x);
    int d = int(thread_position_in_grid.y);
    int chunk = int(thread_position_in_grid.z);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int G = dbasis_shape[2];

    if (g >= G || d >= D_in) return;

    int b_start = chunk * CHUNK_B;
    int b_end = metal::min(b_start + CHUNK_B, B);
    if (b_start >= B) return;

    size_t c_idx = PER_IN ? (size_t(d) * size_t(G) + size_t(g)) : size_t(g);
    float ctr = float(centers[c_idx]);
    float isc = float(inv_scale[c_idx]);

    float acc_c = 0.0f;
    float acc_s = 0.0f;
    for (int b = b_start; b < b_end; ++b) {
        size_t bd = size_t(b) * size_t(D_in) + size_t(d);
        float xv = float(x[bd]);
        float u = rbf_scaled_diff(xv, ctr, isc);
        float phi = rbf_phi<MODE>(u);
        float dphi_du = rbf_dphi_du<MODE>(u, phi);
        float grad = float(dbasis[bd * size_t(G) + size_t(g)]) * dphi_du;
        acc_c = metal::fma(grad, -isc, acc_c);
        if (metal::fabs(isc) > 1e20f && metal::fabs(ctr) < 1e15f) {
            const float INV_S = 5.421010862427522e-20f;
            float diff_s = kan_scale_p64(xv) - kan_scale_p64(ctr);
            if (grad != 0.0f || !metal::isinf(diff_s)) {
                acc_s = metal::fma(grad * INV_S, diff_s, acc_s);
            }
        } else {
            float diff = xv - ctr;
            if (grad != 0.0f || !metal::isinf(diff)) {
                acc_s = metal::fma(grad, diff, acc_s);
            }
        }
    }
    metal::atomic_fetch_add_explicit(&dcenters[c_idx], acc_c, metal::memory_order_relaxed);
    metal::atomic_fetch_add_explicit(&dinv_scale[c_idx], acc_s, metal::memory_order_relaxed);
}
