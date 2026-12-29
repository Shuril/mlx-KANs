// mlx_kans/metal/inference.metal
// Vec4 Coalesced Universal Baked-LUT KAN Inference Kernel for Apple Silicon.
// Each thread computes 4 output channels sharing x[b, d], idx, and frac (4x less index math).
// LUT layout: lut [D_in, L, D_out]

// @kernel: lut_fwd_fused
// Inputs: x [B, D_in], lut [D_in, L, D_out], bias [D_out], params [3]: [x_anchor, scale, u_anchor]
// Outputs: y [B, D_out]
// Grid: ((D_out + 3) / 4, B, 1)
// Template: T, INTERP, HAS_BIAS
{
    int o0 = int(thread_position_in_grid.x) * 4;
    int b = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D_in = x_shape[1];
    int L = lut_shape[1];
    int D_out = lut_shape[2];

    if (o0 >= D_out || b >= B) return;

    float x_anchor = params[0];
    float scale = params[1];
    float u_anchor = params[2];
    const bool prescale = (scale > 1e20f) && (metal::fabs(x_anchor) < 1e15f);
    const float eff_anchor = prescale ? kan_scale_p64(x_anchor) : x_anchor;
    const float eff_scale = prescale ? (scale * 5.421010862427522e-20f) : scale;
    float max_u = float(L - 1);
    int max_i = L - 2;

    int rem = metal::min(4, D_out - o0);
    bool aligned4 = (rem == 4) && ((D_out & 3) == 0);
    float4 acc = float4(
        (HAS_BIAS && rem > 0) ? float(bias[o0]) : 0.0f,
        (HAS_BIAS && rem > 1) ? float(bias[o0 + 1]) : 0.0f,
        (HAS_BIAS && rem > 2) ? float(bias[o0 + 2]) : 0.0f,
        (HAS_BIAS && rem > 3) ? float(bias[o0 + 3]) : 0.0f
    );
    auto xb = x + size_t(b) * size_t(D_in);

    if (aligned4 && INTERP == 0) {
        for (int d = 0; d < D_in; ++d) {
            float xv = float(xb[d]);
            float u_raw = prescale
                ? metal::fma(kan_scale_p64(xv) - eff_anchor, eff_scale, u_anchor)
                : metal::fma(xv - x_anchor, scale, u_anchor);
            if (metal::isnan(u_raw)) {
                acc = float4(NAN);
                break;
            }
            float u = metal::clamp(u_raw, 0.0f, max_u);
            int idx = metal::clamp(int(u), 0, max_i);
            float t = u - float(idx);
            float om_t = 1.0f - t;
            size_t base0 = (size_t(d) * size_t(L) + size_t(idx)) * size_t(D_out) + size_t(o0);
            float4 v0 = kan_load_f4(lut + base0);
            float4 v1 = kan_load_f4(lut + base0 + size_t(D_out));
            acc = metal::fma(float4(om_t), v0, acc);
            acc = metal::fma(float4(t), v1, acc);
        }
        kan_store_f4(y + size_t(b) * size_t(D_out) + size_t(o0), acc);
    } else if (aligned4) {
        for (int d = 0; d < D_in; ++d) {
            float xv = float(xb[d]);
            float u_raw = prescale
                ? metal::fma(kan_scale_p64(xv) - eff_anchor, eff_scale, u_anchor)
                : metal::fma(xv - x_anchor, scale, u_anchor);
            if (metal::isnan(u_raw)) {
                acc = float4(NAN);
                break;
            }
            float u = metal::clamp(u_raw, 0.0f, max_u);
            int idx = metal::clamp(int(u), 0, max_i);
            float t = u - float(idx);
            int i0 = metal::max(idx - 1, 0);
            int i1 = idx;
            int i2 = idx + 1;
            int i3 = metal::min(idx + 2, L - 1);

            float t2 = t * t;
            float t3 = t2 * t;
            float w0 = 0.5f * (-t + 2.0f * t2 - t3);
            float w1 = 0.5f * (2.0f - 5.0f * t2 + 3.0f * t3);
            float w2 = 0.5f * (t + 4.0f * t2 - 3.0f * t3);
            float w3 = 0.5f * (-t2 + t3);

            size_t base = size_t(d) * size_t(L) * size_t(D_out) + size_t(o0);
            acc = metal::fma(float4(w0), kan_load_f4(lut + base + size_t(i0) * size_t(D_out)), acc);
            acc = metal::fma(float4(w1), kan_load_f4(lut + base + size_t(i1) * size_t(D_out)), acc);
            acc = metal::fma(float4(w2), kan_load_f4(lut + base + size_t(i2) * size_t(D_out)), acc);
            acc = metal::fma(float4(w3), kan_load_f4(lut + base + size_t(i3) * size_t(D_out)), acc);
        }
        kan_store_f4(y + size_t(b) * size_t(D_out) + size_t(o0), acc);
    } else if (rem == 4 && INTERP == 0) {
        float acc0 = acc.x, acc1 = acc.y, acc2 = acc.z, acc3 = acc.w;
        for (int d = 0; d < D_in; ++d) {
            float xv = float(xb[d]);
            float u_raw = prescale
                ? metal::fma(kan_scale_p64(xv) - eff_anchor, eff_scale, u_anchor)
                : metal::fma(xv - x_anchor, scale, u_anchor);
            if (metal::isnan(u_raw)) {
                acc0 = NAN; acc1 = NAN; acc2 = NAN; acc3 = NAN;
                break;
            }
            float u = metal::clamp(u_raw, 0.0f, max_u);
            int idx = metal::clamp(int(u), 0, max_i);
            float t = u - float(idx);
            float om_t = 1.0f - t;
            size_t base0 = (size_t(d) * size_t(L) + size_t(idx)) * size_t(D_out) + size_t(o0);
            size_t base1 = base0 + size_t(D_out);

            acc0 = metal::fma(om_t, float(lut[base0]), acc0);
            acc1 = metal::fma(om_t, float(lut[base0 + 1]), acc1);
            acc2 = metal::fma(om_t, float(lut[base0 + 2]), acc2);
            acc3 = metal::fma(om_t, float(lut[base0 + 3]), acc3);

            acc0 = metal::fma(t, float(lut[base1]), acc0);
            acc1 = metal::fma(t, float(lut[base1 + 1]), acc1);
            acc2 = metal::fma(t, float(lut[base1 + 2]), acc2);
            acc3 = metal::fma(t, float(lut[base1 + 3]), acc3);
        }
        size_t y_off = size_t(b) * size_t(D_out) + size_t(o0);
        y[y_off] = T(acc0);
        y[y_off + 1] = T(acc1);
        y[y_off + 2] = T(acc2);
        y[y_off + 3] = T(acc3);
    } else if (rem == 4) {
        float acc0 = acc.x, acc1 = acc.y, acc2 = acc.z, acc3 = acc.w;
        for (int d = 0; d < D_in; ++d) {
            float xv = float(xb[d]);
            float u_raw = prescale
                ? metal::fma(kan_scale_p64(xv) - eff_anchor, eff_scale, u_anchor)
                : metal::fma(xv - x_anchor, scale, u_anchor);
            if (metal::isnan(u_raw)) {
                acc0 = NAN; acc1 = NAN; acc2 = NAN; acc3 = NAN;
                break;
            }
            float u = metal::clamp(u_raw, 0.0f, max_u);
            int idx = metal::clamp(int(u), 0, max_i);
            float t = u - float(idx);
            int i0 = metal::max(idx - 1, 0);
            int i1 = idx;
            int i2 = idx + 1;
            int i3 = metal::min(idx + 2, L - 1);

            float t2 = t * t;
            float t3 = t2 * t;
            float w0 = 0.5f * (-t + 2.0f * t2 - t3);
            float w1 = 0.5f * (2.0f - 5.0f * t2 + 3.0f * t3);
            float w2 = 0.5f * (t + 4.0f * t2 - 3.0f * t3);
            float w3 = 0.5f * (-t2 + t3);

            size_t base = size_t(d) * size_t(L) * size_t(D_out) + size_t(o0);
            auto r0 = lut + base + size_t(i0) * size_t(D_out);
            auto r1 = lut + base + size_t(i1) * size_t(D_out);
            auto r2 = lut + base + size_t(i2) * size_t(D_out);
            auto r3 = lut + base + size_t(i3) * size_t(D_out);

            acc0 = metal::fma(w0, float(r0[0]), acc0);
            acc1 = metal::fma(w0, float(r0[1]), acc1);
            acc2 = metal::fma(w0, float(r0[2]), acc2);
            acc3 = metal::fma(w0, float(r0[3]), acc3);

            acc0 = metal::fma(w1, float(r1[0]), acc0);
            acc1 = metal::fma(w1, float(r1[1]), acc1);
            acc2 = metal::fma(w1, float(r1[2]), acc2);
            acc3 = metal::fma(w1, float(r1[3]), acc3);

            acc0 = metal::fma(w2, float(r2[0]), acc0);
            acc1 = metal::fma(w2, float(r2[1]), acc1);
            acc2 = metal::fma(w2, float(r2[2]), acc2);
            acc3 = metal::fma(w2, float(r2[3]), acc3);

            acc0 = metal::fma(w3, float(r3[0]), acc0);
            acc1 = metal::fma(w3, float(r3[1]), acc1);
            acc2 = metal::fma(w3, float(r3[2]), acc2);
            acc3 = metal::fma(w3, float(r3[3]), acc3);
        }
        size_t y_off = size_t(b) * size_t(D_out) + size_t(o0);
        y[y_off] = T(acc0);
        y[y_off + 1] = T(acc1);
        y[y_off + 2] = T(acc2);
        y[y_off + 3] = T(acc3);
    } else {
        float acc0 = acc.x, acc1 = acc.y, acc2 = acc.z;
        for (int d = 0; d < D_in; ++d) {
            float xv = float(xb[d]);
            float u_raw = prescale
                ? metal::fma(kan_scale_p64(xv) - eff_anchor, eff_scale, u_anchor)
                : metal::fma(xv - x_anchor, scale, u_anchor);
            if (metal::isnan(u_raw)) {
                acc0 = NAN; acc1 = NAN; acc2 = NAN;
                break;
            }
            float u = metal::clamp(u_raw, 0.0f, max_u);
            int idx = metal::clamp(int(u), 0, max_i);
            float t = u - float(idx);
            size_t base = size_t(d) * size_t(L) * size_t(D_out) + size_t(o0);

            if (INTERP == 0) {
                float om_t = 1.0f - t;
                size_t r0 = base + size_t(idx) * size_t(D_out);
                size_t r1 = r0 + size_t(D_out);
                if (rem > 0) {
                    acc0 = metal::fma(om_t, float(lut[r0]), acc0);
                    acc0 = metal::fma(t, float(lut[r1]), acc0);
                }
                if (rem > 1) {
                    acc1 = metal::fma(om_t, float(lut[r0 + 1]), acc1);
                    acc1 = metal::fma(t, float(lut[r1 + 1]), acc1);
                }
                if (rem > 2) {
                    acc2 = metal::fma(om_t, float(lut[r0 + 2]), acc2);
                    acc2 = metal::fma(t, float(lut[r1 + 2]), acc2);
                }
            } else {
                int i0 = metal::max(idx - 1, 0);
                int i1 = idx;
                int i2 = idx + 1;
                int i3 = metal::min(idx + 2, L - 1);
                float t2 = t * t;
                float t3 = t2 * t;
                float w0 = 0.5f * (-t + 2.0f * t2 - t3);
                float w1 = 0.5f * (2.0f - 5.0f * t2 + 3.0f * t3);
                float w2 = 0.5f * (t + 4.0f * t2 - 3.0f * t3);
                float w3 = 0.5f * (-t2 + t3);
                size_t r0 = base + size_t(i0) * size_t(D_out);
                size_t r1 = base + size_t(i1) * size_t(D_out);
                size_t r2 = base + size_t(i2) * size_t(D_out);
                size_t r3 = base + size_t(i3) * size_t(D_out);
                if (rem > 0) acc0 += w0*float(lut[r0]) + w1*float(lut[r1]) + w2*float(lut[r2]) + w3*float(lut[r3]);
                if (rem > 1) acc1 += w0*float(lut[r0+1]) + w1*float(lut[r1+1]) + w2*float(lut[r2+1]) + w3*float(lut[r3+1]);
                if (rem > 2) acc2 += w0*float(lut[r0+2]) + w1*float(lut[r1+2]) + w2*float(lut[r2+2]) + w3*float(lut[r3+2]);
            }
        }
        size_t y_off = size_t(b) * size_t(D_out) + size_t(o0);
        if (rem > 0) y[y_off] = T(acc0);
        if (rem > 1) y[y_off + 1] = T(acc1);
        if (rem > 2) y[y_off + 2] = T(acc2);
    }
}
