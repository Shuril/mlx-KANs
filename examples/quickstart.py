"""End-to-end mlx_kans quickstart: training, grid extension, symbolic discovery, KAT, & LUT baking."""

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn

import mlx_kans
from mlx_kans import KAN, KANConv2d, KATBlock


def main():
    try:
        info = mlx_kans.native.metal_device_info()
        device_desc = f"{info['device_name']} (SIMD={info['simd_width']})"
    except RuntimeError:
        device_desc = "CPU (Metal unavailable)"
    print(f"Running mlx_kans v{mlx_kans.__version__} on {device_desc}")

    # 1. Train B-Spline KAN on f(x, y) = sin(pi * x) + 0.5 * y^2 with coarse-to-fine grid refinement
    mx.random.seed(42)
    rng = np.random.default_rng(42)
    x_np = rng.uniform(-1.0, 1.0, size=(256, 2)).astype(np.float32)
    y_np = (np.sin(np.pi * x_np[:, 0]) + 0.5 * (x_np[:, 1] ** 2))[:, None].astype(np.float32)
    x, y = mx.array(x_np), mx.array(y_np)

    model = KAN([2, 8, 1], variant="bspline", grid_size=4, spline_order=3)
    opt = optim.AdamW(learning_rate=2e-2)

    def loss_fn(m, inp, tgt):
        return mx.mean((m(inp) - tgt) ** 2) + 1e-4 * m.regularization_loss()

    lg = nn.value_and_grad(model, loss_fn)
    for step in range(150):
        _loss, grads = lg(model, x, y)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
    print(f"Coarse grid (G=4) MSE: {float(mx.mean((model(x) - y) ** 2).item()):.6f}")

    # Coarse-to-fine grid extension via C fp64 Cholesky solver
    model.extend_grid(new_grid_size=10, x=x)
    opt_fine = optim.AdamW(learning_rate=5e-3)
    for step in range(150):
        _loss, grads = lg(model, x, y)
        opt_fine.update(model, grads)
        mx.eval(model.parameters(), opt_fine.state)
    mse_fine = float(mx.mean((model(x) - y) ** 2).item())
    print(f"Refined grid (G=10) MSE: {mse_fine:.6f}")

    # 2. C symbolic regression on first layer's strongest edge
    sym = model.layers[0].suggest_symbolic(0, 0, x_range=(-1.0, 1.0), top_k=2)
    print(f"Top symbolic match for edge (0->0): {sym[0]['name']} (R^2={sym[0]['r2']:.4f})")

    # 3. Compile trained KAN into O(1) Baked-LUT Metal inference engine (with per-layer calibration)
    compiled = model.compile_for_inference(lut_size=256, calibration_x=x, interp="cubic")
    y_exact = model(x)
    y_baked = compiled(x)
    mx.eval(y_exact, y_baked)
    max_diff = float(mx.max(mx.abs(y_exact - y_baked)).item())
    print(f"BakedLUT (cubic, L=256) max abs diff vs exact KAN: {max_diff:.6f}")

    # 4. Kolmogorov-Arnold Transformer (KAT) Block & KANConv2d smoke demo
    kat = KATBlock(d_model=64, num_heads=4, d_ff=128, num_groups=8)
    toks = mx.random.normal((2, 16, 64))
    out_kat = kat(toks)
    conv = KANConv2d(3, 8, kernel_size=3, padding=1, variant="fast")
    img = mx.random.normal((2, 16, 16, 3))
    out_conv = conv(img)
    mx.eval(out_kat, out_conv)
    print(f"KATBlock output: {out_kat.shape} | KANConv2d output: {out_conv.shape}")


if __name__ == "__main__":
    main()
