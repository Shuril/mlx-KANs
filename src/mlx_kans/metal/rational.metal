// mlx_kans/metal/rational.metal
// Safe Pade Rational Group-KAN (KAT / GRKAN, Yang & Wang ICLR 2025).
// y = P_g(x) / (1 + |S_g(x)|)
//   P_g(x) = a[g, 0] + a[g, 1]*x + ... + a[g, M]*x^M
//   S_g(x) = b[g, 0]*x + b[g, 1]*x^2 + ... + b[g, N-1]*x^N
// Evaluated via Horner's method with exact quotient-rule analytical backward.
// Input shape: x [B, D] where D = G * group_size (or arbitrary leading dims flattened to B).
// Parameters: a [G, M+1], b [G, N].

// @kernel: rational_fwd
// Vec4 4-feature-per-thread Horner Safe Pade Rational forward (shares group coeffs across 4 features!)
// Inputs: x [B, D], a [G, M+1], b [G, N]
// Outputs: y [B, D]
// Grid: ((D + 3) / 4, B, 1)
// Template: T, M_DEG, N_DEG
{
    int d0 = int(thread_position_in_grid.x) * 4;
    int row = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D = x_shape[1];
    int G = a_shape[0];

    if (d0 >= D || row >= B) return;

    int group_size = metal::max(1, D / G);
    int rem = metal::min(4, D - d0);
    size_t idx = size_t(row) * size_t(D) + size_t(d0);
    int g0 = metal::min(d0 / group_size, G - 1);
    int g_last = metal::min((d0 + rem - 1) / group_size, G - 1);

    if (rem == 4 && g0 == g_last) {
        auto ag = a + size_t(g0) * size_t(M_DEG + 1);
        auto bg = b + size_t(g0) * size_t(N_DEG);
        float4 xv = ((D & 3) == 0)
            ? kan_load_f4(x + idx)
            : float4(float(x[idx]), float(x[idx + 1]), float(x[idx + 2]), float(x[idx + 3]));

        float4 P = float4(float(ag[M_DEG]));
        for (int i = M_DEG - 1; i >= 0; --i) {
            P = metal::fma(P, xv, float4(float(ag[i])));
        }

        float4 S = float4(float(bg[N_DEG - 1]));
        for (int j = N_DEG - 2; j >= 0; --j) {
            S = metal::fma(S, xv, float4(float(bg[j])));
        }
        S *= xv;

        float4 res = P / (1.0f + metal::fabs(S));
        if ((D & 3) == 0) {
            kan_store_f4(y + idx, res);
        } else {
            y[idx] = T(res.x);
            y[idx + 1] = T(res.y);
            y[idx + 2] = T(res.z);
            y[idx + 3] = T(res.w);
        }
    } else {
        for (int k = 0; k < rem; ++k) {
            int g = metal::min((d0 + k) / group_size, G - 1);
            auto ag = a + size_t(g) * size_t(M_DEG + 1);
            auto bg = b + size_t(g) * size_t(N_DEG);
            float xv = float(x[idx + size_t(k)]);
            float P = float(ag[M_DEG]);
            for (int i = M_DEG - 1; i >= 0; --i) {
                P = metal::fma(P, xv, float(ag[i]));
            }
            float S = float(bg[N_DEG - 1]);
            for (int j = N_DEG - 2; j >= 0; --j) {
                S = metal::fma(S, xv, float(bg[j]));
            }
            S *= xv;
            y[idx + size_t(k)] = T(P / (1.0f + metal::fabs(S)));
        }
    }
}

// @kernel: rational_bwd_dx
// Vec4 4-feature-per-thread exact analytical dX via simultaneous Horner for P, P', S, S'
// Inputs: x [B, D], a [G, M+1], b [G, N], dy [B, D]
// Outputs: dx [B, D]
// Grid: ((D + 3) / 4, B, 1)
// Template: T, M_DEG, N_DEG
{
    int d0 = int(thread_position_in_grid.x) * 4;
    int row = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D = x_shape[1];
    int G = a_shape[0];

    if (d0 >= D || row >= B) return;

    int group_size = metal::max(1, D / G);
    int rem = metal::min(4, D - d0);
    size_t idx = size_t(row) * size_t(D) + size_t(d0);
    int g0 = metal::min(d0 / group_size, G - 1);
    int g_last = metal::min((d0 + rem - 1) / group_size, G - 1);

    if (rem == 4 && g0 == g_last) {
        auto ag = a + size_t(g0) * size_t(M_DEG + 1);
        auto bg = b + size_t(g0) * size_t(N_DEG);
        float4 xv = ((D & 3) == 0)
            ? kan_load_f4(x + idx)
            : float4(float(x[idx]), float(x[idx + 1]), float(x[idx + 2]), float(x[idx + 3]));
        float4 dyv = ((D & 3) == 0)
            ? kan_load_f4(dy + idx)
            : float4(float(dy[idx]), float(dy[idx + 1]), float(dy[idx + 2]), float(dy[idx + 3]));

        float4 P = float4(float(ag[M_DEG]));
        float4 dP = float4(0.0f);
        for (int i = M_DEG - 1; i >= 0; --i) {
            dP = metal::fma(dP, xv, P);
            P = metal::fma(P, xv, float4(float(ag[i])));
        }

        float4 S = float4(float(bg[N_DEG - 1]));
        float4 dS = float4(float(N_DEG) * float(bg[N_DEG - 1]));
        for (int j = N_DEG - 2; j >= 0; --j) {
            S = metal::fma(S, xv, float4(float(bg[j])));
            dS = metal::fma(dS, xv, float4(float(j + 1) * float(bg[j])));
        }
        S *= xv;

        float4 sgn = metal::select(metal::select(float4(0.0f), float4(-1.0f), S < 0.0f), float4(1.0f), S > 0.0f);
        float4 inv_Q = 1.0f / (1.0f + metal::fabs(S));
        float4 yv = P * inv_Q;
        float4 res = dyv * ((dP - yv * sgn * dS) * inv_Q);
        if ((D & 3) == 0) {
            kan_store_f4(dx + idx, res);
        } else {
            dx[idx] = T(res.x);
            dx[idx + 1] = T(res.y);
            dx[idx + 2] = T(res.z);
            dx[idx + 3] = T(res.w);
        }
    } else {
        for (int k = 0; k < rem; ++k) {
            int g = metal::min((d0 + k) / group_size, G - 1);
            auto ag = a + size_t(g) * size_t(M_DEG + 1);
            auto bg = b + size_t(g) * size_t(N_DEG);
            float xv = float(x[idx + size_t(k)]);
            float dyv = float(dy[idx + size_t(k)]);

            float P = float(ag[M_DEG]);
            float dP = 0.0f;
            for (int i = M_DEG - 1; i >= 0; --i) {
                dP = metal::fma(dP, xv, P);
                P = metal::fma(P, xv, float(ag[i]));
            }
            float S = float(bg[N_DEG - 1]);
            float dS = float(N_DEG) * float(bg[N_DEG - 1]);
            for (int j = N_DEG - 2; j >= 0; --j) {
                S = metal::fma(S, xv, float(bg[j]));
                dS = metal::fma(dS, xv, float(j + 1) * float(bg[j]));
            }
            S *= xv;

            float sgn = (S > 0.0f) ? 1.0f : ((S < 0.0f) ? -1.0f : 0.0f);
            float inv_Q = 1.0f / (1.0f + metal::fabs(S));
            float yv = P * inv_Q;
            dx[idx + size_t(k)] = T(dyv * ((dP - yv * sgn * dS) * inv_Q));
        }
    }
}

// @kernel: rational_bwd_ab
// SIMD-reduced atomic chunk reduction for dA [G, M+1] and dB [G, N] (32x less atomic traffic!)
// Inputs: x [B, D], a [G, M+1], b [G, N], dy [B, D]
// Outputs: da [G, M+1] (atomic float), db [G, N] (atomic float)
// Grid: (D, num_chunks, 1)
// Template: T, M_DEG, N_DEG, CHUNK_B
{
    int d = int(thread_position_in_grid.x);
    int chunk = int(thread_position_in_grid.y);
    int B = x_shape[0];
    int D = x_shape[1];
    int G = a_shape[0];

    if (d >= D) return;

    int b_start = chunk * CHUNK_B;
    int b_end = metal::min(b_start + CHUNK_B, B);
    if (b_start >= B) return;

    int group_size = metal::max(1, D / G);
    int g = metal::min(d / group_size, G - 1);
    auto ag = a + size_t(g) * size_t(M_DEG + 1);
    auto bg = b + size_t(g) * size_t(N_DEG);

    float local_da[M_DEG + 1];
    float local_db[N_DEG];
    for (int i = 0; i <= M_DEG; ++i) local_da[i] = 0.0f;
    for (int j = 0; j < N_DEG; ++j) local_db[j] = 0.0f;

    for (int row = b_start; row < b_end; ++row) {
        size_t idx = size_t(row) * size_t(D) + size_t(d);
        float xv = float(x[idx]);
        float dyv = float(dy[idx]);

        float P = float(ag[M_DEG]);
        for (int i = M_DEG - 1; i >= 0; --i) {
            P = metal::fma(P, xv, float(ag[i]));
        }
        float S = float(bg[N_DEG - 1]);
        for (int j = N_DEG - 2; j >= 0; --j) {
            S = metal::fma(S, xv, float(bg[j]));
        }
        S *= xv;

        float sgn = (S > 0.0f) ? 1.0f : ((S < 0.0f) ? -1.0f : 0.0f);
        float inv_Q = 1.0f / (1.0f + metal::fabs(S));
        float coeff_a = dyv * inv_Q;
        float coeff_b = -coeff_a * (P * inv_Q) * sgn;

        float xp = 1.0f;
        for (int i = 0; i <= M_DEG; ++i) {
            local_da[i] = metal::fma(coeff_a, xp, local_da[i]);
            xp *= xv;
        }
        float xq = xv;
        for (int j = 0; j < N_DEG; ++j) {
            local_db[j] = metal::fma(coeff_b, xq, local_db[j]);
            xq *= xv;
        }
    }

    int da_off = g * (M_DEG + 1);
    int db_off = g * N_DEG;

    int lane = int(thread_index_in_simdgroup);
    bool uniform_group = ((threads_per_threadgroup.x % 32) == 0) && (group_size >= 32) && ((group_size % 32) == 0) && ((D % 32) == 0) && ((D % G) == 0);
    if (uniform_group) {
        for (int i = 0; i <= M_DEG; ++i) {
            float s = metal::simd_sum(local_da[i]);
            if (lane == 0) {
                metal::atomic_fetch_add_explicit(&da[da_off + i], s, metal::memory_order_relaxed);
            }
        }
        for (int j = 0; j < N_DEG; ++j) {
            float s = metal::simd_sum(local_db[j]);
            if (lane == 0) {
                metal::atomic_fetch_add_explicit(&db[db_off + j], s, metal::memory_order_relaxed);
            }
        }
    } else {
        for (int i = 0; i <= M_DEG; ++i) {
            metal::atomic_fetch_add_explicit(&da[da_off + i], local_da[i], metal::memory_order_relaxed);
        }
        for (int j = 0; j < N_DEG; ++j) {
            metal::atomic_fetch_add_explicit(&db[db_off + j], local_db[j], metal::memory_order_relaxed);
        }
    }
}
