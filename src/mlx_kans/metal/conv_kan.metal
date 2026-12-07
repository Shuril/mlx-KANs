// mlx_kans/metal/conv_kan.metal
// Fast NHWC-native 2D and NLC-native 1D im2col / col2im Metal kernels
// powering KANConv2d and KANConv1d with ANY KAN layer backend.

// @kernel: im2col_2d_nhwc
// Inputs: x [N, H, W, C], cfg [10]: [H_out, W_out, KH, KW, sh, sw, ph, pw, dh, dw]
// Outputs: cols [N * H_out * W_out, KH * KW * C]
// Grid: (KH * KW * C, H_out * W_out, N)
// Template: T
{
    int col_c = int(thread_position_in_grid.x);
    int spatial = int(thread_position_in_grid.y);
    int n = int(thread_position_in_grid.z);

    int N = x_shape[0];
    int H = x_shape[1];
    int W = x_shape[2];
    int C = x_shape[3];

    int H_out = cfg[0];
    int W_out = cfg[1];
    int KH = cfg[2];
    int KW = cfg[3];
    int sh = cfg[4];
    int sw = cfg[5];
    int ph = cfg[6];
    int pw = cfg[7];
    int dh = cfg[8];
    int dw = cfg[9];

    int patch_dim = KH * KW * C;
    int HW_out = H_out * W_out;
    if (col_c >= patch_dim || spatial >= HW_out || n >= N) return;

    int oh = spatial / W_out;
    int ow = spatial % W_out;

    int c = col_c % C;
    int k_idx = col_c / C;
    int kw = k_idx % KW;
    int kh = k_idx / KW;

    int ih = oh * sh - ph + kh * dh;
    int iw = ow * sw - pw + kw * dw;

    T val = T(0.0f);
    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
        val = x[((size_t(n) * size_t(H) + size_t(ih)) * size_t(W) + size_t(iw)) * size_t(C) + size_t(c)];
    }
    cols[(size_t(n) * size_t(HW_out) + size_t(spatial)) * size_t(patch_dim) + size_t(col_c)] = val;
}

// @kernel: col2im_2d_nhwc
// Inputs: dcols [N * H_out * W_out, KH * KW * C], cfg [14]: [H, W, H_out, W_out, KH, KW, sh, sw, ph, pw, dh, dw, N, C]
// Outputs: dx [N, H, W, C]
// Grid: (C, H * W, N) — Gather formulation: ZERO atomics, 100% deterministic!
// Template: T
{
    int c = int(thread_position_in_grid.x);
    int in_sp = int(thread_position_in_grid.y);
    int n = int(thread_position_in_grid.z);

    int H = cfg[0];
    int W = cfg[1];
    int H_out = cfg[2];
    int W_out = cfg[3];
    int KH = cfg[4];
    int KW = cfg[5];
    int sh = cfg[6];
    int sw = cfg[7];
    int ph = cfg[8];
    int pw = cfg[9];
    int dh = cfg[10];
    int dw = cfg[11];

    int N = cfg[12];
    int C = cfg[13];
    if (c >= C || in_sp >= H * W || n >= N) return;

    int ih = in_sp / W;
    int iw = in_sp % W;
    int HW_out = H_out * W_out;
    int patch_dim = KH * KW * C;

    float acc = 0.0f;
    for (int kh = 0; kh < KH; ++kh) {
        int h_num = ih + ph - kh * dh;
        if (h_num < 0 || (h_num % sh) != 0) continue;
        int oh = h_num / sh;
        if (oh >= H_out) continue;

        for (int kw = 0; kw < KW; ++kw) {
            int w_num = iw + pw - kw * dw;
            if (w_num < 0 || (w_num % sw) != 0) continue;
            int ow = w_num / sw;
            if (ow >= W_out) continue;

            int spatial = oh * W_out + ow;
            int col_c = (kh * KW + kw) * C + c;
            acc += float(dcols[(size_t(n) * size_t(HW_out) + size_t(spatial)) * size_t(patch_dim) + size_t(col_c)]);
        }
    }
    dx[((size_t(n) * size_t(H) + size_t(ih)) * size_t(W) + size_t(iw)) * size_t(C) + size_t(c)] = T(acc);
}

// @kernel: im2col_1d_nlc
// Inputs: x [N, L, C], cfg [5]: [L_out, K, stride, pad, dilation]
// Outputs: cols [N * L_out, K * C]
// Grid: (K * C, L_out, N)
// Template: T
{
    int col_c = int(thread_position_in_grid.x);
    int ol = int(thread_position_in_grid.y);
    int n = int(thread_position_in_grid.z);

    int N = x_shape[0];
    int L = x_shape[1];
    int C = x_shape[2];

    int L_out = cfg[0];
    int K = cfg[1];
    int stride = cfg[2];
    int pad = cfg[3];
    int dilation = cfg[4];

    int patch_dim = K * C;
    if (col_c >= patch_dim || ol >= L_out || n >= N) return;

    int c = col_c % C;
    int k = col_c / C;
    int il = ol * stride - pad + k * dilation;

    T val = T(0.0f);
    if (il >= 0 && il < L) {
        val = x[(size_t(n) * size_t(L) + size_t(il)) * size_t(C) + size_t(c)];
    }
    cols[(size_t(n) * size_t(L_out) + size_t(ol)) * size_t(patch_dim) + size_t(col_c)] = val;
}

// @kernel: col2im_1d_nlc
// Inputs: dcols [N * L_out, K * C], cfg [8]: [L, L_out, K, stride, pad, dilation, N, C]
// Outputs: dx [N, L, C]
// Grid: (C, L, N) — Gather formulation: ZERO atomics!
// Template: T
{
    int c = int(thread_position_in_grid.x);
    int il = int(thread_position_in_grid.y);
    int n = int(thread_position_in_grid.z);

    int L = cfg[0];
    int L_out = cfg[1];
    int K = cfg[2];
    int stride = cfg[3];
    int pad = cfg[4];
    int dilation = cfg[5];

    int N = cfg[6];
    int C = cfg[7];
    if (c >= C || il >= L || n >= N) return;

    int patch_dim = K * C;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        int num = il + pad - k * dilation;
        if (num < 0 || (num % stride) != 0) continue;
        int ol = num / stride;
        if (ol >= L_out) continue;
        acc += float(dcols[(size_t(n) * size_t(L_out) + size_t(ol)) * size_t(patch_dim) + size_t(k) * size_t(C) + size_t(c)]);
    }
    dx[(size_t(n) * size_t(L) + size_t(il)) * size_t(C) + size_t(c)] = T(acc);
}
