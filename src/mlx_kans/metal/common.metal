// mlx_kans/metal/common.metal
// Shared Apple Silicon MSL utilities: overflow-safe activations & derivatives.

inline float kan_tanh(float x) {
    if (metal::isnan(x)) return x;
    return metal::tanh(metal::clamp(x, -20.0f, 20.0f));
}

inline float kan_sigmoid(float x) {
    if (metal::isnan(x)) return x;
    if (x >= 0.0f) {
        return 1.0f / (1.0f + metal::exp(-metal::min(x, 40.0f)));
    }
    float e = metal::exp(metal::max(x, -40.0f));
    return e / (1.0f + e);
}

// ACT template parameter:
// 0 = none, 1 = silu, 2 = gelu (tanh approx), 3 = tanh, 4 = relu, 5 = identity
template <int ACT>
inline float kan_base_act(float x) {
    if (ACT == 1) {
        return (x < -40.0f) ? 0.0f : (x * kan_sigmoid(x));
    } else if (ACT == 2) {
        if (metal::isnan(x)) return x;
        if (x < -20.0f) return 0.0f;
        if (x > 20.0f) return x;
        const float c = 0.7978845608028654f; // sqrt(2/pi)
        float u = c * (x + 0.044715f * x * x * x);
        return 0.5f * x * (1.0f + kan_tanh(u));
    } else if (ACT == 3) {
        return kan_tanh(x);
    } else if (ACT == 4) {
        return (x < 0.0f) ? 0.0f : x;
    } else if (ACT == 5) {
        return x;
    }
    return 0.0f;
}

template <int ACT>
inline float kan_base_act_deriv(float x) {
    if (ACT == 1) {
        if (x < -40.0f) return 0.0f;
        if (x > 40.0f) return 1.0f;
        float s = kan_sigmoid(x);
        return s * (1.0f + x * (1.0f - s));
    } else if (ACT == 2) {
        if (x < -20.0f) return 0.0f;
        if (x > 20.0f) return 1.0f;
        const float c = 0.7978845608028654f;
        float x2 = x * x;
        float u = c * (x + 0.044715f * x * x2);
        float th = kan_tanh(u);
        float sech2 = 1.0f - th * th;
        float du = c * (1.0f + 0.134145f * x2);
        return 0.5f * (1.0f + th) + 0.5f * x * sech2 * du;
    } else if (ACT == 3) {
        float th = kan_tanh(x);
        return 1.0f - th * th;
    } else if (ACT == 4) {
        return metal::isnan(x) ? x : ((x > 0.0f) ? 1.0f : 0.0f);
    } else if (ACT == 5) {
        return 1.0f;
    }
    return 0.0f;
}

inline float kan_softplus(float x) {
    if (metal::isnan(x)) return x;
    if (x > 20.0f) return x;
    if (x < -40.0f) return 0.0f;
    return metal::log(1.0f + metal::exp(x));
}

template <typename U>
inline float4 kan_load_f4(const device U* ptr) {
    return float4(*(const device metal::vec<U, 4>*)ptr);
}

template <typename U>
inline float4 kan_load_f4(const constant U* ptr) {
    return float4(*(const constant metal::vec<U, 4>*)ptr);
}

template <typename U>
inline void kan_store_f4(device U* ptr, float4 v) {
    *(device metal::vec<U, 4>*)ptr = metal::vec<U, 4>(v);
}
