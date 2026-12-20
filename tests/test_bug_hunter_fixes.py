"""Regression tests verifying all confirmed bug fixes across Metal, C/AMX, MLX, and examples."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from mlx_kans import (
    KAN,
    KANGRU,
    BSplineKANLayer,
    ChebyKANLayer,
    FasterKANLayer,
    FastKANLayer,
    FourierKANLayer,
    GegenbauerKANLayer,
    GRKANLayer,
    HermiteKANLayer,
    KANAttention,
    KANConv1d,
    KANConv2d,
    KANGRUCell,
    KANLinear,
    KATBlock,
    MultKANLayer,
    ReLUKANLayer,
    WavKANLayer,
    native,
)
from mlx_kans.kernels._loader import choose_tg_2d, get_metal_kernel
from mlx_kans.kernels.functional import _apply_base_act_mlx, poly_kan

ROOT = Path(__file__).resolve().parent.parent


def _load_realtime_studio():
    spec = importlib.util.spec_from_file_location("realtime_studio", ROOT / "examples" / "realtime_studio.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_wavelet_and_rbf_metal_dscale_finite_on_inf_inputs():
    # Bug #1: 0 * inf = NaN in wavelet.metal & rbf.metal dscale/dinv_scale
    wav = WavKANLayer(4, 3, wavelet="morlet", backend="metal")
    x = mx.array([[1e38, -1e38, 0.0, 1.0]], dtype=mx.float32)
    _, grads = mx.value_and_grad(lambda m: mx.sum(m(x)))(wav)
    mx.eval(grads)
    assert np.all(np.isfinite(np.asarray(grads["scale"])))

    fk = FastKANLayer(4, 3, num_grids=6, learn_grid=True, backend="metal")
    _, grads_fk = mx.value_and_grad(lambda m: mx.sum(m(x)))(fk)
    mx.eval(grads_fk)
    assert np.all(np.isfinite(np.asarray(grads_fk["inv_scale"])))


@pytest.mark.parametrize("target_dtype", [mx.float16, mx.bfloat16])
def test_composite_set_dtype_preserves_bspline_grid_float32_and_frozen(target_dtype):
    # Bug #2: set_dtype() on composite modules must preserve BSpline grid float32 & frozen
    modules = [
        KAN([4, 4, 2], variant="bspline"),
        MultKANLayer(4, n_add=2, n_mult=2, variant="bspline"),
        KANConv1d(2, 3, kernel_size=2, variant="bspline"),
        KANConv2d(2, 3, kernel_size=2, variant="bspline"),
        KANAttention(4, num_heads=2, proj_variant="bspline"),
        KATBlock(4, num_heads=2, ffn_variant="bspline"),
        KANGRUCell(4, 4, variant="bspline"),
        KANGRU(4, 4, variant="bspline"),
    ]
    for mod in modules:
        mod.set_dtype(target_dtype)
        for _, sub in mod.named_modules():
            if isinstance(sub, BSplineKANLayer):
                assert sub.grid.dtype == mx.float32
                assert "grid" not in sub.trainable_parameters()


def test_unfreeze_preserves_frozen_structural_buffers():
    # Bug #20: unfreeze() must keep grid, non-learnable centers/inv_scale, and BakedLUT frozen
    bs = BSplineKANLayer(4, 3)
    bs.unfreeze()
    assert "grid" not in bs.trainable_parameters()

    fk = FastKANLayer(4, 3, learn_grid=False)
    fk.unfreeze()
    assert "centers" not in fk.trainable_parameters()
    assert "inv_scale" not in fk.trainable_parameters()

    baked = bs.bake_lut(lut_size=16)
    baked.unfreeze()
    assert len(baked.trainable_parameters()) == 0

    model = KAN([4, 4, 2], variant="bspline")
    model.unfreeze()
    for layer in model.layers:
        assert "grid" not in layer.trainable_parameters()

    baked_model = model.compile_for_inference(lut_size=16)
    baked_model.unfreeze()
    assert len(tree_flatten(baked_model.trainable_parameters())) == 0


def test_amx_fallbacks_edges_grid_bake_and_conv():
    # Bugs #3, #8, #14, #30: AMX fallbacks for BSpline, Poly, GRKAN (indivisible D/G), KANConv
    bs = BSplineKANLayer(4, 3, grid_size=5, backend="amx")
    t = mx.linspace(-1.0, 1.0, 12, dtype=mx.float32)
    eg = bs.eval_edge_grid(t)
    mx.eval(eg)
    assert eg.shape == (4, 12, 3)
    x = np.random.default_rng(0).uniform(-0.8, 0.8, size=(8, 4)).astype(np.float32)
    eb = bs.eval_edges_batch(x)
    mx.eval(eb)
    np.testing.assert_allclose(np.sum(np.asarray(eb), axis=-1) + np.asarray(bs.bias), bs.forward_amx(x), atol=1e-4)
    bs.update_grid(x)
    bs.extend_grid(8, x=x)
    assert bs.grid_size == 8
    baked = bs.bake_lut(lut_size=32)
    assert baked.backend == "amx"

    for variant in ("cheby1", "cheby2", "jacobi", "legendre", "gegenbauer", "hermite", "hermite_phys", "laguerre", "bernstein"):
        layer = KANLinear(3, 2, variant=variant, degree=4, backend="amx")
        eb_p = layer.eval_edges_batch(x[:, :3])
        mx.eval(eb_p)
        y_amx = layer.forward_amx(x[:, :3])
        np.testing.assert_allclose(np.sum(np.asarray(eb_p), axis=-1) + np.asarray(layer.bias), y_amx, atol=1e-4, rtol=1e-4)

    for D, G in ((5, 3), (7, 3), (5, 4)):
        gr = GRKANLayer(D, 3, num_groups=G, backend="amx")
        xg = np.random.default_rng(1).normal(size=(6, D)).astype(np.float32)
        eb_g = gr.eval_edges_batch(xg)
        mx.eval(eb_g)
        np.testing.assert_allclose(np.sum(np.asarray(eb_g), axis=-1) + np.asarray(gr.bias), gr.forward_amx(xg), atol=1e-4, rtol=1e-4)

    c1 = KANConv1d(2, 3, kernel_size=3, stride=2, padding=1, dilation=2, variant="bspline", backend="amx")
    y1 = c1(mx.random.normal((2, 9, 2)))
    mx.eval(y1)
    assert y1.shape == (2, 4, 3)
    assert c1.compile_for_inference(lut_size=16).kan.backend == "amx"

    c2 = KANConv2d(2, 3, kernel_size=(2, 3), stride=(2, 1), padding=(1, 0), dilation=(1, 2), variant="bspline", backend="amx")
    y2 = c2(mx.random.normal((2, 6, 7, 2)))
    mx.eval(y2)
    assert y2.shape == (2, 4, 3, 3)
    assert c2.compile_for_inference(lut_size=16).kan.backend == "amx"


def test_regularization_loss_excludes_grkan_rational_params():
    # Bug #4
    gr = GRKANLayer(6, 4, num_groups=2)
    gr.weight = mx.zeros_like(gr.weight)
    assert float(gr.regularization_loss().item()) == 0.0

    mk = MultKANLayer(6, n_add=2, n_mult=2, variant="grkan", num_groups=2)
    mk.inner.weight = mx.zeros_like(mk.inner.weight)
    assert float(mk.regularization_loss().item()) == 0.0


def test_nan_propagation_gelu_fast_faster_bspline_relukan():
    # Bugs #5, #19
    x_nan = mx.array([[float("nan"), 0.5]], dtype=mx.float32)
    assert np.isnan(np.asarray(_apply_base_act_mlx(x_nan, 2))[0, 0])

    for cls in (FastKANLayer, FasterKANLayer):
        layer = cls(2, 2, num_grids=5, base_activation="none")
        eg = layer.eval_edge_grid(mx.array([float("nan"), 0.0], dtype=mx.float32))
        eb = layer.eval_edges_batch(x_nan)
        mx.eval(eg, eb)
        assert np.all(np.isnan(np.asarray(eg)[:, 0, :]))
        assert np.all(np.isnan(np.asarray(eb)[0, :, 0]))

    for backend in ("metal", "amx"):
        for layer in (BSplineKANLayer(2, 2, base_activation="none", backend=backend), ReLUKANLayer(2, 2, base_activation="none", backend=backend)):
            y = layer(x_nan)
            mx.eval(y)
            assert np.all(np.isnan(np.asarray(y)))


def test_kan_variants_cheby2_and_hermite_phys_kwargs():
    # Bug #6
    c2 = KANLinear(4, 3, variant="cheby2", kind=2)
    assert isinstance(c2, ChebyKANLayer)
    with pytest.raises(ValueError):
        KANLinear(4, 3, variant="cheby2", kind=1)

    hp = KANLinear(4, 3, variant="hermite_phys", physicists=True)
    assert isinstance(hp, HermiteKANLayer)
    with pytest.raises(ValueError):
        KANLinear(4, 3, variant="hermite_phys", physicists=False)


def test_native_validation_empty_batch_and_bounds():
    # Bugs #9, #21, #22, #23, #29, #32, #33, #43
    grid = np.linspace(-2.0, 2.0, 2 * 11, dtype=np.float32).reshape(2, 11)
    assert native.bspline_basis_cpu(np.empty((0, 2), dtype=np.float32), grid, G=4, k=3).shape == (0, 2, 7)
    assert native.lut_eval_cpu(np.empty((0, 2), dtype=np.float32), np.zeros((3, 2, 8), dtype=np.float32), None, -1.0, 1.0).shape == (0, 3)

    # Pre-alloc validation in compute_adaptive_grid & fit_bspline_coeffs
    with pytest.raises(ValueError):
        native.compute_adaptive_grid(np.ones((4, 2), dtype=np.float32), G=4, k=3, grid_eps=-0.1)
    with pytest.raises(ValueError):
        native.compute_adaptive_grid(np.ones((4, 2), dtype=np.float32), G=4, k=3, margin=-1.0)
    with pytest.raises(ValueError):
        native.fit_bspline_coeffs(np.ones((4, 2), dtype=np.float32), np.ones((4, 2, 3), dtype=np.float32), grid, G_new=4, k=3, ridge_lambda=-1.0)

    # Invalid base_act rejected even when w_base is None
    with pytest.raises(ValueError):
        native.amx_bspline_forward(np.ones((2, 2), dtype=np.float32), grid, np.ones((2, 7, 3), dtype=np.float32), None, None, G=4, k=3, base_act="bogus")
    with pytest.raises(ValueError):
        native.metal_bspline_forward(np.ones((2, 2), dtype=np.float32), grid, np.ones((3, 2, 7), dtype=np.float32), None, None, G=4, k=3, base_act="bogus")

    # Invalid grid rejected across CPU, AMX, and Metal (including B == 0)
    bad_grid = grid.copy()
    bad_grid[0, 5] = bad_grid[0, 4] - 1.0
    with pytest.raises(ValueError):
        native.bspline_basis_cpu(np.empty((0, 2), dtype=np.float32), bad_grid, G=4, k=3)
    with pytest.raises(ValueError):
        native.amx_bspline_forward(np.empty((0, 2), dtype=np.float32), bad_grid, np.ones((2, 7, 3), dtype=np.float32), None, None, G=4, k=3)
    with pytest.raises(ValueError):
        native.metal_bspline_forward(np.empty((0, 2), dtype=np.float32), bad_grid, np.ones((3, 2, 7), dtype=np.float32), None, None, G=4, k=3)

    # metal_cheby_forward rejects degree > 64 even on B == 0
    with pytest.raises(ValueError):
        native.metal_cheby_forward(np.empty((0, 2), dtype=np.float32), np.zeros((3, 2, 66), dtype=np.float32), None, kind=1)

    # Oversized LUT rejected even on B == 0
    with pytest.raises(ValueError):
        native._validate_lut_f32_range(-1.0, 1.0, (1 << 24) + 2)


def test_bspline_boundary_repeated_knots_partition_of_unity():
    # Bug #37: clamped / repeated boundary knots must still sum to 1.0
    for k in (1, 2, 3, 4):
        G = 4
        interior = np.linspace(0.0, 1.0, G + 1, dtype=np.float32)
        knots = np.concatenate([np.full(k, interior[0], dtype=np.float32), interior, np.full(k, interior[-1], dtype=np.float32)])
        grid = knots[None, :]
        x = np.array([[0.0], [0.5], [1.0]], dtype=np.float32)
        basis = native.bspline_basis_cpu(x, grid, G=G, k=k)
        np.testing.assert_allclose(basis.sum(axis=-1), 1.0, atol=1e-5)

        w = np.ones((1, G + k, 2), dtype=np.float32)
        y_amx = native.amx_bspline_forward(x, grid, w, None, None, G=G, k=k, base_act=None)
        np.testing.assert_allclose(y_amx, 1.0, atol=1e-5)

        w_out = np.ones((2, 1, G + k), dtype=np.float32)
        y_metal = native.metal_bspline_forward(x, grid, w_out, None, None, G=G, k=k, base_act=None)
        np.testing.assert_allclose(y_metal, 1.0, atol=1e-5)


def test_gegenbauer_rejects_lam_zero():
    # Bug #38
    for bad_lam in (0.0, -0.0, 1e-50, -0.5):
        with pytest.raises(ValueError):
            GegenbauerKANLayer(3, 2, degree=3, lam=bad_lam)
        with pytest.raises(ValueError):
            poly_kan(mx.zeros((2, 3)), mx.ones((3, 4, 2)), poly_type="gegenbauer", alpha=bad_lam)
        with pytest.raises(ValueError):
            native.amx_poly_forward(np.zeros((2, 3), dtype=np.float32), np.ones((3, 4, 2), dtype=np.float32), None, None, poly_type="gegenbauer", alpha=bad_lam)
    ok = GegenbauerKANLayer(3, 2, degree=3, lam=-0.25)
    y = ok(mx.zeros((2, 3), dtype=mx.float32))
    mx.eval(y)
    assert np.all(np.isfinite(np.asarray(y)))


def test_fourier_huge_x_and_negative_stride_numpy_and_fp16_dtype():
    # Bugs #16, #17, #25, #36
    fl = FourierKANLayer(3, 2, grid_size=4, backend="amx")
    huge = mx.array([[1e20, -1e20, 0.5]], dtype=mx.float32)
    eb = fl.eval_edges_batch(huge)
    mx.eval(eb)
    assert np.all(np.isfinite(np.asarray(eb)))
    np.testing.assert_allclose(np.sum(np.asarray(eb), axis=-1) + np.asarray(fl.bias), fl.forward_amx(huge), atol=1e-4)

    x_rev = np.arange(24, dtype=np.float32).reshape(6, 4)[::-1, ::-1]
    model = KAN([4, 4, 2], variant="bspline")
    y = model(x_rev)
    mx.eval(y)
    assert y.shape == (6, 2)

    model_fp16 = KAN([4, 4, 2], variant="fast", dtype=mx.float16)
    baked = model_fp16.compile_for_inference(lut_size=32, calibration_x=np.ones((4, 4), dtype=np.int32))
    assert baked.layers[0].lut.dtype == mx.float16
    y_fp16 = baked(np.ones((2, 4), dtype=np.float16))
    mx.eval(y_fp16)
    assert y_fp16.dtype == mx.float16


def test_loader_choose_tg_2d_and_safe_math_mode():
    # Bugs #18, #35
    for gx, gy, mx_, my_ in ((512, 8, 512, 8), (1024, 16, 1024, 16), (0, 0, 32, 8), (10, 10, 0, 0)):
        tx, ty, tz = choose_tg_2d(gx, gy, max_x=mx_, max_y=my_)
        assert tz == 1 and tx >= 1 and ty >= 1 and tx * ty <= 256
    import inspect
    assert inspect.signature(get_metal_kernel).parameters["math_mode"].default == "safe"


def test_realtime_studio_sanitize_validate_and_post_headers():
    # Bugs #27, #40, #41, #42, #44, #45
    rs = _load_realtime_studio()
    clean = rs._sanitize_json({"a": float("nan"), "b": float("inf"), "c": [1.0, float("-inf")]})
    assert clean == {"a": None, "b": None, "c": [1.0, None]}
    assert json.loads(json.dumps(clean, allow_nan=False)) == clean

    assert rs._validate_cmd({"action": "toggle"}) == {"action": "toggle"}
    assert rs._validate_cmd({"action": "config", "grid_size": 8, "lr": 0.01, "speed_batch": 16, "reinit": False})["grid_size"] == 8
    for bad in (
        [],
        {"action": "bogus"},
        {"action": "config", "grid_size": 0},
        {"action": "config", "grid_size": True},
        {"action": "config", "lr": -1.0},
        {"action": "config", "speed_batch": True},
        {"action": "config", "reinit": "yes"},
    ):
        with pytest.raises(ValueError):
            rs._validate_cmd(bad)

    # Test HTTP do_POST sets Content-Length and rejects invalid JSON with 400
    class DummyEngine:
        def __init__(self):
            self.cmds = []
        def send_cmd(self, cmd):
            self.cmds.append(cmd)

    eng = DummyEngine()
    handler_cls = rs.make_handler(eng)
    h = handler_cls.__new__(handler_cls)
    h.path = "/api/cmd"
    payload = b'{"action":"toggle"}'
    h.headers = {"Content-Length": str(len(payload))}
    h.rfile = io.BytesIO(payload)
    h.wfile = io.BytesIO()
    sent_headers = {}
    sent_status = []
    h.send_response = lambda code, msg=None: sent_status.append(code)
    h.send_header = lambda k, v: sent_headers.__setitem__(k, v)
    h.end_headers = lambda: None
    h.send_error = lambda code, msg=None: sent_status.append(code)
    h.do_POST()
    assert sent_status == [200]
    assert sent_headers.get("Content-Length") == "11"
    assert h.wfile.getvalue() == b'{"ok":true}'
    assert eng.cmds == [{"action": "toggle"}]

    # Invalid payload -> 400
    sent_status.clear()
    bad_payload = b'{"action":"bogus"}'
    h.headers = {"Content-Length": str(len(bad_payload))}
    h.rfile = io.BytesIO(bad_payload)
    h.do_POST()
    assert sent_status == [400]


@pytest.mark.parametrize("wtype", ["mexican_hat", "morlet", "dog", "shannon"])
def test_wavkan_extreme_scales_metal_amx_and_edges_parity(wtype):
    # AMX Shannon scalar tail + Metal subnormal FTZ for |scale| > 8.5e37
    layer = WavKANLayer(2, 5, wavelet=wtype, base_activation=None, use_bias=False)
    sc = np.array(
        [
            [0.0, 1e-8, -1e-8, float("inf"), float("-inf")],
            [float("nan"), 1.0, 3e38, 0.0, 3e38],
        ],
        dtype=np.float32,
    )
    layer.scale = mx.array(sc)
    layer.mu = mx.zeros((2, 5), dtype=mx.float32)
    layer.w_wav = mx.ones((2, 5), dtype=mx.float32)
    x = mx.array([[0.5, 1e38], [-0.5, 0.0]], dtype=mx.float32)

    ym = layer(x)
    ya = layer.forward_amx(x)
    eb = layer.eval_edges_batch(x)
    y_eb = mx.sum(eb, axis=-1)
    mx.eval(ym, y_eb)

    ym_np = np.asarray(ym)
    yeb_np = np.asarray(y_eb)
    assert np.array_equal(np.isnan(ym_np), np.isnan(ya))
    assert np.array_equal(np.isnan(ym_np), np.isnan(yeb_np))
    fin = ~np.isnan(ym_np)
    np.testing.assert_allclose(ym_np[fin], ya[fin], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(ym_np[fin], yeb_np[fin], atol=1e-5, rtol=1e-5)


def test_amx_shannon_scalar_tail_and_metal_shannon_large_u_backward():
    x_big = np.full((2, 1), 1e38, dtype=np.float32)
    w_wav = np.ones((1, 5), dtype=np.float32)
    mu = np.zeros((1, 5), dtype=np.float32)
    for s_val in (3e38, float("inf"), float("-inf")):
        scale = np.full((1, 5), s_val, dtype=np.float32)
        ya = native.amx_wav_forward(x_big, w_wav, mu, scale, None, None, wavelet="shannon", base_act=None)
        assert np.all(np.isfinite(ya))
        np.testing.assert_allclose(ya[:, :4], np.broadcast_to(ya[:, 4:5], (2, 4)), atol=1e-6, rtol=1e-6)

    layer = WavKANLayer(2, 5, wavelet="shannon", base_activation=None, use_bias=False)
    layer.scale = mx.ones((2, 5), dtype=mx.float32)
    layer.mu = mx.zeros((2, 5), dtype=mx.float32)
    layer.w_wav = mx.ones((2, 5), dtype=mx.float32)
    for xv in (1e19, 1e25, 1e36, 5e37):
        x = mx.full((2, 2), xv, dtype=mx.float32)
        gx = mx.grad(lambda z: layer(z).sum())(x)
        _, grads = mx.value_and_grad(lambda m, xi: m(xi).sum())(layer, x)
        mx.eval(gx, grads)
        assert np.all(np.isfinite(np.asarray(gx)))
        for g in grads.values():
            assert np.all(np.isfinite(np.asarray(g)))


def test_functional_ops_validate_base_act_when_w_base_is_none():
    from mlx_kans.kernels import bspline_kan, fourier_kan, rbf_kan, relu_kan, wav_kan

    x = mx.ones((2, 3), dtype=mx.float32)
    grid = mx.broadcast_to(mx.linspace(-2.2, 2.2, 12, dtype=mx.float32), (3, 12))
    with pytest.raises(ValueError):
        bspline_kan(x, grid, mx.ones((3, 8, 2)), w_base=None, base_act="bogus")
    with pytest.raises(ValueError):
        rbf_kan(x, mx.linspace(-1, 1, 5), mx.ones((5,)), mx.ones((3, 5, 2)), w_base=None, base_act="bogus")
    with pytest.raises(ValueError):
        relu_kan(x, mx.ones((3, 8, 2)), w_base=None, base_act="bogus")
    with pytest.raises(ValueError):
        poly_kan(x, mx.ones((3, 4, 2)), w_base=None, base_act="bogus")
    with pytest.raises(ValueError):
        fourier_kan(x, mx.ones((3, 8, 2)), w_base=None, base_act="bogus")
    with pytest.raises(ValueError):
        wav_kan(x, mx.ones((3, 2)), mx.zeros((3, 2)), mx.ones((3, 2)), w_base=None, base_act="bogus")


def test_relukan_k_bound_edge_importance_grkan_and_extend_grid_atomicity():
    from mlx_kans.kernels._loader import METAL_DIR
    from mlx_kans.kernels.functional import _validate_f32_relu_range

    assert METAL_DIR == METAL_DIR.resolve()

    with pytest.raises(ValueError):
        _validate_f32_relu_range(-1.0, 1.0, (1 << 24), 3)
    with pytest.raises(ValueError):
        native.amx_relukan_forward(
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((2, 4, 2), dtype=np.float32),
            None,
            None,
            G=(1 << 24),
            k=3,
        )
    with pytest.raises(ValueError):
        native.edge_importance(np.zeros((0, 3, 2), dtype=np.float32))

    gr = GRKANLayer(4, 3, num_groups=2, backend="amx")
    gr.rational.a = mx.ones((8, 6), dtype=mx.float32)
    gr.rational.b = mx.zeros((8, 4), dtype=mx.float32)
    with pytest.raises(ValueError):
        gr.eval_edges_batch(mx.ones((2, 4), dtype=mx.float32))

    # KAN.extend_grid must not partially mutate layer 0 when layer 1 rejects new_grid_size
    model = KAN([3, 4, 2], variant="bspline", grid_size=4)
    model.layers[1].extend_grid(8)
    assert model.layers[0].grid_size == 4 and model.layers[1].grid_size == 8
    with pytest.raises(ValueError):
        model.extend_grid(6)
    assert model.layers[0].grid_size == 4
    assert model.layers[1].grid_size == 8


def test_realtime_cli_race_handles_nonfinite_values():
    pytest.importorskip("rich")
    spec = importlib.util.spec_from_file_location("realtime_cli_race", ROOT / "examples" / "realtime_cli_race.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.sparkline([float("nan"), float("inf"), 1.0, 0.1]) != ""
    assert mod.sparkline([float("nan"), float("inf")]) == ""
    xs = np.linspace(-1.0, 1.0, 20, dtype=np.float32)
    y_true = np.sin(xs).astype(np.float32)
    y_bad = np.array([float("nan"), float("inf")] + [0.0] * 18, dtype=np.float32)
    txt = mod.render_ascii_slice(xs, y_true, y_bad, y_bad)
    assert len(txt.plain) > 0
