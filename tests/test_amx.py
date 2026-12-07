"""Numerical verification tests for Apple Silicon AMX + ARM64 NEON backend vs Metal GPU."""

import mlx.core as mx
import numpy as np
import pytest

from mlx_kans import (
    BSplineKANLayer,
    BernsteinKANLayer,
    ChebyKANLayer,
    FastKANLayer,
    FasterKANLayer,
    FourierKANLayer,
    GRKANLayer,
    GegenbauerKANLayer,
    HermiteKANLayer,
    JacobiKANLayer,
    KAN,
    LaguerreKANLayer,
    LegendreKANLayer,
    ReLUKANLayer,
)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("act", ["silu", "gelu", "tanh", "relu", "identity", "none"])
def test_amx_bspline_matches_metal(k, act):
    layer = BSplineKANLayer(11, 17, grid_size=6, spline_order=k, base_activation=act)
    x_np = np.random.default_rng(10 + k).uniform(-1.2, 1.2, size=(13, 11)).astype(np.float32)
    y_gpu = layer(mx.array(x_np))
    mx.eval(y_gpu)
    y_amx = layer.forward_amx(x_np)
    np.testing.assert_allclose(y_amx, np.asarray(y_gpu), rtol=1e-4, atol=1e-4)

    # Also test backend="amx" directly on __call__
    layer.backend = "amx"
    y_call_mx = layer(mx.array(x_np))
    mx.eval(y_call_mx)
    np.testing.assert_allclose(np.asarray(y_call_mx), np.asarray(y_gpu), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("cls", [FastKANLayer, FasterKANLayer])
@pytest.mark.parametrize("per_in", [False, True])
def test_amx_rbf_matches_metal(cls, per_in):
    layer = cls(9, 15, num_grids=7, per_input_grid=per_in)
    x_np = np.random.default_rng(20).normal(0, 1.0, size=(11, 9)).astype(np.float32)
    y_gpu = layer(mx.array(x_np))
    mx.eval(y_gpu)
    y_amx = layer.forward_amx(x_np)
    np.testing.assert_allclose(y_amx, np.asarray(y_gpu), rtol=1e-4, atol=1e-4)


def test_amx_relukan_matches_metal():
    layer = ReLUKANLayer(10, 16, grid_size=6, k=3)
    x_np = np.random.default_rng(30).uniform(-1.3, 1.3, size=(12, 10)).astype(np.float32)
    y_gpu = layer(mx.array(x_np))
    mx.eval(y_gpu)
    y_amx = layer.forward_amx(x_np)
    np.testing.assert_allclose(y_amx, np.asarray(y_gpu), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "layer_fn",
    [
        lambda: ChebyKANLayer(8, 14, degree=5, kind=1, base_activation="silu"),
        lambda: ChebyKANLayer(8, 14, degree=5, kind=2),
        lambda: JacobiKANLayer(8, 14, degree=5, alpha=0.5, beta=0.7),
        lambda: LegendreKANLayer(8, 14, degree=5),
        lambda: GegenbauerKANLayer(8, 14, degree=5, lam=1.2),
        lambda: HermiteKANLayer(8, 14, degree=5, physicists=False),
        lambda: HermiteKANLayer(8, 14, degree=5, physicists=True),
        lambda: LaguerreKANLayer(8, 14, degree=5, alpha=0.5, damped=True),
        lambda: BernsteinKANLayer(8, 14, degree=5),
        lambda: FourierKANLayer(8, 14, grid_size=6, base_activation="silu"),
        lambda: GRKANLayer(8, 14, num_groups=4),
    ],
)
def test_amx_all_families_match_metal(layer_fn):
    layer = layer_fn()
    x_np = np.random.default_rng(40).uniform(-1.4, 1.4, size=(10, 8)).astype(np.float32)
    y_gpu = layer(mx.array(x_np))
    mx.eval(y_gpu)
    y_amx = layer.forward_amx(x_np)
    np.testing.assert_allclose(y_amx, np.asarray(y_gpu), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("interp", ["linear", "cubic"])
def test_amx_lut_and_multilayer_kan(interp):
    model = KAN([6, 12, 8], variant="bspline", grid_size=6, spline_order=3)
    x_np = np.random.default_rng(50).uniform(-0.9, 0.9, size=(16, 6)).astype(np.float32)
    x_mx = mx.array(x_np)
    y_gpu = model(x_mx)
    mx.eval(y_gpu)

    y_amx = model.forward_amx(x_np)
    np.testing.assert_allclose(y_amx, np.asarray(y_gpu), rtol=1e-4, atol=1e-4)

    baked_gpu = model.compile_for_inference(lut_size=256, calibration_x=x_mx, interp=interp, backend="metal")
    baked_amx = model.compile_for_inference(lut_size=256, calibration_x=x_mx, interp=interp, backend="amx")
    yb_gpu = baked_gpu(x_mx)
    mx.eval(yb_gpu)
    yb_amx = baked_amx.forward_amx(x_np)
    np.testing.assert_allclose(yb_amx, np.asarray(yb_gpu), rtol=1e-4, atol=1e-4)
