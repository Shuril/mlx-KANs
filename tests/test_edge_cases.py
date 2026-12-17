"""Edge-case, validation, NaN-safety, and error-handling tests for mlx_kans."""

import mlx.core as mx
import numpy as np
import pytest

from mlx_kans import (
    BSplineKANLayer,
    ChebyKANLayer,
    FastKANLayer,
    FourierKANLayer,
    JacobiKANLayer,
    KANConv1d,
    LaguerreKANLayer,
    MultKANLayer,
    ReLUKANLayer,
    WavKANLayer,
    _mlx_kans_c,
    native,
)
from mlx_kans.kernels import rational_activation


def test_hyperparameter_validation():
    with pytest.raises(ValueError):
        BSplineKANLayer(4, 4, grid_size=0)
    with pytest.raises(ValueError):
        BSplineKANLayer(4, 4, spline_order=0)
    with pytest.raises(ValueError):
        BSplineKANLayer(4, 4, grid_range=(1.0, -1.0))
    with pytest.raises(ValueError):
        FastKANLayer(4, 4, num_grids=0)
    with pytest.raises(ValueError):
        ReLUKANLayer(4, 4, grid_size=4, k=0)
    with pytest.raises(ValueError):
        ChebyKANLayer(4, 4, degree=0)
    with pytest.raises(ValueError):
        ChebyKANLayer(4, 4, degree=33)
    with pytest.raises(ValueError):
        JacobiKANLayer(4, 4, degree=4, alpha=-1.0, beta=0.0)
    with pytest.raises(ValueError):
        LaguerreKANLayer(4, 4, degree=4, alpha=-1.0)
    with pytest.raises(ValueError):
        FourierKANLayer(4, 4, grid_size=0)
    with pytest.raises(ValueError):
        rational_activation(mx.ones((2, 4)), mx.ones((8, 6)), mx.ones((8, 4)))


def test_c_extension_rejects_wrong_buffer_dtype():
    x_f64 = np.zeros((4, 3), dtype=np.float64)
    grid_f32 = np.linspace(-2.0, 2.0, 3 * 12, dtype=np.float32).reshape(3, 12)
    out_f32 = np.zeros((4, 3, 8), dtype=np.float32)
    with pytest.raises(TypeError):
        _mlx_kans_c.bspline_basis_cpu(x_f64, grid_f32, out_f32, 4, 3, 5, 3)


def test_nan_safety_bspline_cpu_amx_metal():
    layer = BSplineKANLayer(4, 5, grid_size=5, spline_order=3, base_activation="none")
    x_np = np.array([[0.1, np.nan, -0.5, 0.2], [np.inf, -np.inf, 0.0, 0.3]], dtype=np.float32)
    mx.eval(layer.parameters())

    # NaN must propagate while +/-Inf outside knot domain evaluates to finite 0
    b_cpu = native.bspline_basis_cpu(x_np, layer.grid, G=5, k=3)
    assert np.all(np.isnan(b_cpu[0, 1]))
    assert np.all(np.isfinite(b_cpu[1]))
    y_amx = layer.forward_amx(x_np)
    assert np.all(np.isnan(y_amx[0]))
    assert np.all(np.isfinite(y_amx[1]))
    y_gpu = layer(mx.array(x_np))
    mx.eval(y_gpu)
    y_gpu_np = np.asarray(y_gpu)
    assert np.all(np.isnan(y_gpu_np[0]))
    assert np.all(np.isfinite(y_gpu_np[1]))
    np.testing.assert_allclose(y_amx[1], y_gpu_np[1], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("wavelet", ["mexican_hat", "morlet", "dog", "shannon"])
def test_wavkan_amx_matches_metal(wavelet):
    layer = WavKANLayer(6, 9, wavelet=wavelet, base_activation="silu")
    x_np = np.random.default_rng(77).normal(0, 1.0, size=(8, 6)).astype(np.float32)
    y_gpu = layer(mx.array(x_np))
    mx.eval(y_gpu)
    y_amx = layer.forward_amx(x_np)
    np.testing.assert_allclose(y_amx, np.asarray(y_gpu), rtol=1e-4, atol=1e-4)


def test_multkan_amx_and_bake_lut_error():
    layer = MultKANLayer(4, n_add=3, n_mult=2, mult_arity=2, variant="bspline")
    x_np = np.random.default_rng(88).uniform(-0.9, 0.9, size=(10, 4)).astype(np.float32)
    y_gpu = layer(mx.array(x_np))
    mx.eval(y_gpu)
    y_amx = layer.forward_amx(x_np)
    np.testing.assert_allclose(y_amx, np.asarray(y_gpu), rtol=1e-4, atol=1e-4)

    with pytest.raises(NotImplementedError):
        layer.bake_lut()


def test_fastkan_with_layernorm_bake_lut():
    layer = FastKANLayer(6, 8, num_grids=8, use_layernorm=True)
    x = mx.random.normal((16, 6)) * 2.0 + 3.0
    baked = layer.bake_lut(lut_size=256, x_range=(-4.0, 4.0), interp="cubic")
    y_exact = layer(x)
    y_baked = baked(x)
    mx.eval(y_exact, y_baked)
    np.testing.assert_allclose(np.asarray(y_baked), np.asarray(y_exact), rtol=2e-3, atol=2e-3)


def test_conv1d_compile_for_inference():
    conv = KANConv1d(3, 5, kernel_size=3, padding=1, variant="cheby", degree=4)
    x = mx.random.uniform(-1.5, 1.5, shape=(2, 10, 3))
    compiled = conv.compile_for_inference(lut_size=256, x_range=(-2.0, 2.0), interp="cubic")
    y_exact = conv(x)
    y_comp = compiled(x)
    mx.eval(y_exact, y_comp)
    np.testing.assert_allclose(np.asarray(y_comp), np.asarray(y_exact), rtol=1e-3, atol=1e-3)


def test_amx_backend_autograd_guard():
    import mlx.nn as nn

    layer = BSplineKANLayer(4, 4, backend="amx")
    x = mx.random.normal((4, 4))
    with pytest.raises(RuntimeError, match="inference-only"):
        mx.grad(lambda a: layer(a).sum())(x)
    with pytest.raises(RuntimeError, match="inference-only"):
        nn.value_and_grad(layer, lambda m: m(x).sum())(layer)


def test_3d_sequence_input_metal_and_amx():
    layer = ChebyKANLayer(6, 8, degree=5)
    x_np = np.random.default_rng(99).normal(0, 1.0, size=(3, 5, 6)).astype(np.float32)
    y_gpu = layer(mx.array(x_np))
    mx.eval(y_gpu)
    y_amx = layer.forward_amx(x_np)
    assert y_gpu.shape == (3, 5, 8)
    assert y_amx.shape == (3, 5, 8)
    np.testing.assert_allclose(y_amx, np.asarray(y_gpu), rtol=1e-4, atol=1e-4)
