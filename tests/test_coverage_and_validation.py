"""Exhaustive validation, error-branch, and edge-path coverage tests for mlx_kans."""

from __future__ import annotations

import numpy as np
import pytest
import mlx.core as mx
import mlx.nn as nn

import mlx_kans
from mlx_kans import (
    KAN,
    BSplineKANLayer,
    BakedLUTKANLayer,
    FastKANLayer,
    FourierKANLayer,
    GRKANLayer,
    KANAttention,
    KANConv1d,
    KANConv2d,
    KANGRU,
    KANGRUCell,
    KANLayerBase,
    KANLinear,
    KATBlock,
    KATFFN,
    MultKANLayer,
    ReLUKANLayer,
    WavKANLayer,
    kernels,
    native,
)
from mlx_kans.kernels._loader import choose_tg_3d, get_metal_kernel
from mlx_kans.layers import _clone_norm


class _DummyAdditiveLayer(KANLayerBase):
    def __init__(self, in_f: int, out_f: int, use_bias: bool = True):
        super().__init__(in_f, out_f)
        self.w = mx.ones((in_f, out_f), dtype=mx.float32)
        self.bias = mx.ones((out_f,), dtype=mx.float32) if use_bias else None

    def __call__(self, x):
        y = mx.matmul(x, self.w)
        return y + self.bias if self.bias is not None else y


def test_loader_error_and_tg3d_branches():
    with pytest.raises(KeyError):
        get_metal_kernel("bspline.metal", "nonexistent_kernel", ("x",), ("y",))
    # Exercise tz/ty/tx halving in choose_tg_3d
    assert choose_tg_3d(64, 16, 8) == (32, 8, 1)
    assert choose_tg_3d(1, 1, 1) == (1, 1, 1)


def test_attention_conv_recurrent_validation_branches():
    # KATFFN
    with pytest.raises(ValueError):
        KATFFN(0)
    with pytest.raises(ValueError):
        KATFFN(8, d_ff=0)
    with pytest.raises(ValueError):
        KATFFN(8, dropout=1.0)
    ffn = KATFFN(8, d_ff=16, dropout=0.1)
    y = ffn(mx.random.normal((2, 4, 8)))
    mx.eval(y)
    assert y.shape == (2, 4, 8)

    # KANAttention & KATBlock
    with pytest.raises(ValueError):
        KANAttention(8, num_heads=3)
    with pytest.raises(ValueError):
        KATBlock(8, num_heads=3)
    with pytest.raises(ValueError):
        KATBlock(8, num_heads=2, dropout=-0.1)
    with pytest.raises(ValueError):
        KATBlock(8, num_heads=2, ffn_variant="fast", d_ff=0)

    # KANConv2d / KANConv1d
    with pytest.raises(ValueError):
        KANConv2d(0, 3)
    c2 = KANConv2d(2, 3, kernel_size=3)
    with pytest.raises(ValueError):
        c2(mx.zeros((1, 4, 4, 5)))
    with pytest.raises(ValueError):
        c2(mx.zeros((1, 2, 2, 2)))

    with pytest.raises(ValueError):
        KANConv1d(0, 3)
    c1 = KANConv1d(2, 3, kernel_size=3)
    with pytest.raises(ValueError):
        c1(mx.zeros((1, 5, 4)))
    with pytest.raises(ValueError):
        c1(mx.zeros((1, 0, 2)))
    with pytest.raises(ValueError):
        c1(mx.zeros((1, 2, 2)))

    # KANGRUCell / KANGRU
    with pytest.raises(ValueError):
        KANGRUCell(0, 4)
    cell = KANGRUCell(3, 4)
    with pytest.raises(ValueError):
        cell(mx.zeros((2, 3)), h=mx.zeros((2, 5)))
    gru = KANGRU(3, 4)
    with pytest.raises(ValueError):
        gru(mx.zeros((2, 3)))


def test_functional_validation_branches():
    x2 = mx.ones((2, 4), dtype=mx.float32)
    grid = mx.broadcast_to(mx.linspace(-2.0, 2.0, 11, dtype=mx.float32)[None, :], (4, 11))
    w_spl = mx.ones((4, 7, 3), dtype=mx.float32)

    # _apply_base_act_mlx act_id=0
    assert float(mx.sum(kernels.functional._apply_base_act_mlx(x2, 0)).item()) == 0.0

    # _flatten_leading 0D
    with pytest.raises(ValueError):
        kernels.bspline_basis(mx.array(1.0), grid, k=3)
    # bad base_act / backend
    with pytest.raises(ValueError):
        kernels.bspline_kan(x2, grid, w_spl, w_base=mx.ones((4, 3)), base_act="bad_act")
    with pytest.raises(ValueError):
        kernels.bspline_kan(x2, grid, w_spl, backend="bad_backend")

    # bspline_basis
    with pytest.raises(ValueError):
        kernels.bspline_basis(x2, grid, k=0)
    with pytest.raises(ValueError):
        kernels.bspline_basis(x2, mx.ones((3, 11)), k=3)
    with pytest.raises(ValueError):
        kernels.bspline_basis(x2, mx.ones((4, 5)), k=3)
    # 3D bspline_basis
    b3 = kernels.bspline_basis(mx.ones((2, 3, 4)), grid, k=3)
    mx.eval(b3)
    assert b3.shape == (2, 3, 4, 7)

    # bspline_kan
    with pytest.raises(ValueError):
        kernels.bspline_kan(x2, grid, w_spl, k=0)
    with pytest.raises(ValueError):
        kernels.bspline_kan(x2, grid, mx.ones((3, 7, 3)), k=3)
    with pytest.raises(ValueError):
        kernels.bspline_kan(x2, mx.ones((4, 10)), w_spl, k=3)
    with pytest.raises(ValueError):
        kernels.bspline_kan(x2, grid, w_spl, w_base=mx.ones((3, 3)), k=3)
    with pytest.raises(ValueError):
        kernels.bspline_kan(x2, grid, w_spl, bias=mx.ones((4,)), k=3)

    # rbf_kan
    c, s = mx.linspace(-1, 1, 5), mx.ones((5,))
    wr = mx.ones((4, 5, 3))
    with pytest.raises(ValueError):
        kernels.rbf_kan(x2, c, s, wr, mode="bad")
    with pytest.raises(ValueError):
        kernels.rbf_kan(x2, c, s, mx.ones((3, 5, 3)))
    with pytest.raises(ValueError):
        kernels.rbf_kan(mx.zeros((2, 0)), c, s, mx.zeros((0, 5, 3)))
    with pytest.raises(ValueError):
        kernels.rbf_kan(x2, mx.ones((4,)), s, wr)
    with pytest.raises(ValueError):
        kernels.rbf_kan(x2, c, s, wr, w_base=mx.ones((3, 3)))
    with pytest.raises(ValueError):
        kernels.rbf_kan(x2, c, s, wr, bias=mx.ones((4,)))

    # relu_kan
    with pytest.raises(ValueError):
        kernels.relu_kan(x2, w_spl, k=0)
    with pytest.raises(ValueError):
        kernels.relu_kan(mx.zeros((2, 0)), mx.zeros((0, 7, 3)), k=3)
    with pytest.raises(ValueError):
        kernels.relu_kan(x2, mx.ones((3, 7, 3)), k=3)
    with pytest.raises(ValueError):
        kernels.relu_kan(x2, mx.ones((4, 3, 3)), k=3)
    with pytest.raises(ValueError):
        kernels.relu_kan(x2, w_spl, w_base=mx.ones((3, 3)), k=3)
    with pytest.raises(ValueError):
        kernels.relu_kan(x2, w_spl, bias=mx.ones((4,)), k=3)

    # poly_kan
    wp = mx.ones((4, 5, 3))
    with pytest.raises(ValueError):
        kernels.poly_kan(x2, wp, poly_type="bad")
    with pytest.raises(ValueError):
        kernels.poly_kan(mx.zeros((2, 0)), mx.zeros((0, 5, 3)))
    with pytest.raises(ValueError):
        kernels.poly_kan(x2, mx.ones((3, 5, 3)))
    with pytest.raises(ValueError):
        kernels.poly_kan(x2, mx.ones((4, 1, 3)))
    with pytest.raises(ValueError):
        kernels.poly_kan(x2, wp, w_base=mx.ones((3, 3)))
    with pytest.raises(ValueError):
        kernels.poly_kan(x2, wp, bias=mx.ones((4,)))

    # fourier_kan
    wf = mx.ones((4, 6, 3))
    with pytest.raises(ValueError):
        kernels.fourier_kan(mx.zeros((2, 0)), mx.zeros((0, 6, 3)))
    with pytest.raises(ValueError):
        kernels.fourier_kan(x2, mx.ones((4, 5, 3)))
    with pytest.raises(ValueError):
        kernels.fourier_kan(x2, wf, w_base=mx.ones((3, 3)))
    with pytest.raises(ValueError):
        kernels.fourier_kan(x2, wf, bias=mx.ones((4,)))

    # wav_kan
    ww = mx.ones((4, 3))
    with pytest.raises(ValueError):
        kernels.wav_kan(x2, ww, ww, ww, wavelet="bad")
    with pytest.raises(ValueError):
        kernels.wav_kan(mx.zeros((2, 0)), mx.zeros((0, 3)), mx.zeros((0, 3)), mx.zeros((0, 3)))
    with pytest.raises(ValueError):
        kernels.wav_kan(x2, mx.ones((3, 3)), ww, ww)
    with pytest.raises(ValueError):
        kernels.wav_kan(x2, ww, mx.ones((3, 3)), ww)
    with pytest.raises(ValueError):
        kernels.wav_kan(x2, ww, ww, ww, w_base=mx.ones((3, 3)))
    with pytest.raises(ValueError):
        kernels.wav_kan(x2, ww, ww, ww, bias=mx.ones((4,)))

    # rational_activation
    with pytest.raises(ValueError):
        kernels.rational_activation(x2, mx.ones((2, 6)), mx.ones((3, 4)))

    # im2col_2d / im2col_1d
    with pytest.raises(ValueError):
        kernels.im2col_2d(mx.ones((2, 4, 4)), (3, 3))
    with pytest.raises(ValueError):
        kernels.im2col_2d(mx.ones((2, 4, 4, 2)), (0, 3))
    with pytest.raises(ValueError):
        kernels.im2col_2d(mx.ones((2, 0, 4, 2)), (3, 3))
    with pytest.raises(ValueError):
        kernels.im2col_2d(mx.ones((2, 2, 2, 2)), (3, 3))
    y_i2_0 = kernels.im2col_2d(np.zeros((0, 4, 4, 2), dtype=np.float32), (3, 3))
    assert y_i2_0.shape == (0, 18)

    with pytest.raises(ValueError):
        kernels.im2col_1d(mx.ones((2, 4)), 3)
    with pytest.raises(ValueError):
        kernels.im2col_1d(mx.ones((2, 4, 2)), 0)
    with pytest.raises(ValueError):
        kernels.im2col_1d(mx.ones((2, 0, 2)), 3)
    with pytest.raises(ValueError):
        kernels.im2col_1d(mx.ones((2, 2, 2)), 3)
    y_i1_0 = kernels.im2col_1d(np.zeros((0, 4, 2), dtype=np.float32), 3)
    assert y_i1_0.shape == (0, 6)

    # baked_lut_kan
    lut = mx.ones((4, 8, 3))
    with pytest.raises(ValueError):
        kernels.baked_lut_kan(x2, lut, interp="bad")
    with pytest.raises(ValueError):
        kernels.baked_lut_kan(mx.zeros((2, 0)), mx.zeros((0, 8, 3)))
    with pytest.raises(ValueError):
        kernels.baked_lut_kan(x2, lut, bias=mx.ones((4,)))
    y_l0 = kernels.baked_lut_kan(mx.zeros((0, 4)), lut)
    assert y_l0.shape == (0, 3)


def test_layers_and_models_validation_and_base_branches():
    # _clone_norm fallback for unknown module
    custom = nn.Identity()
    assert _clone_norm(custom) is custom

    # KANLayerBase default methods
    dummy = _DummyAdditiveLayer(3, 2, use_bias=True)
    with pytest.raises(NotImplementedError):
        dummy.forward_amx(mx.zeros((2, 3)))
    with pytest.raises(ValueError):
        dummy._prepare_edges_input(mx.zeros((2, 4)))
    with pytest.raises(ValueError):
        dummy._prepare_edge_grid_input(mx.zeros((2, 3)))
    eg0 = dummy.eval_edge_grid(mx.zeros((0,), dtype=mx.float32))
    assert eg0.shape == (3, 0, 2)
    eb = dummy.eval_edges_batch(mx.ones((2, 3)))
    mx.eval(eb)
    assert eb.shape == (2, 2, 3)

    with pytest.raises(ValueError):
        dummy.bake_lut(lut_size=1)
    with pytest.raises(ValueError):
        dummy.bake_lut(x_range=(2.0, 1.0))
    with pytest.raises(ValueError):
        dummy.suggest_symbolic(0, 0, x_range=(2.0, 1.0))
    with pytest.raises(ValueError):
        dummy.suggest_symbolic(0, 0, n_samples=2)
    with pytest.raises(ValueError):
        dummy.edge_scores(mx.zeros((2, 5)))

    # BSplineKANLayer extend_grid without x & invalid args
    bs = BSplineKANLayer(3, 2, grid_size=4, spline_order=3)
    with pytest.raises(ValueError):
        bs.extend_grid(4)
    with pytest.raises(ValueError):
        bs.extend_grid(6, x=mx.zeros((4, 5)))
    bs.extend_grid(6)  # x=None branch!
    assert bs.grid_size == 6

    # FastKANLayer invalid range / overflow
    with pytest.raises(ValueError):
        FastKANLayer(3, 2, num_grids=8, grid_range=(0.0, 1e-38))
    with pytest.raises(ValueError):
        FastKANLayer(3, 2, num_grids=8, grid_range=(-1e5, 1e5), dtype=mx.float16)

    # MultKANLayer invalid & unsupported methods
    mk = MultKANLayer(3, n_add=1, n_mult=1)
    with pytest.raises(NotImplementedError):
        mk.eval_edge_grid(mx.linspace(-1, 1, 5))
    with pytest.raises(NotImplementedError):
        mk.eval_edges_batch(mx.ones((2, 3)))
    with pytest.raises(NotImplementedError):
        mk.bake_lut()
    with pytest.raises(ValueError):
        KANLinear(3, 2, variant="nonexistent")

    # BakedLUTKANLayer validation
    with pytest.raises(ValueError):
        BakedLUTKANLayer(mx.ones((3, 1, 2)))
    with pytest.raises(ValueError):
        BakedLUTKANLayer(mx.ones((3, 8, 2)), interp="bad")
    with pytest.raises(ValueError):
        BakedLUTKANLayer(mx.ones((3, 8, 2)), backend="bad")
    with pytest.raises(ValueError):
        BakedLUTKANLayer(mx.ones((3, 8, 2)), bias=mx.ones((5,)))

    # KAN container validation & extend_grid(x=None) with mixed variants
    with pytest.raises(ValueError):
        KAN([4])
    with pytest.raises(ValueError):
        KAN([4, 3, 2], variant=["bspline"])
    with pytest.raises(ValueError):
        KAN([4, 3], norm="batchnorm")

    m = KAN([4, 4, 2], variant=["bspline", "fast"])
    m.extend_grid(8)  # x=None with mixed bspline+fast
    assert m.layers[0].grid_size == 8
    with pytest.raises(ValueError):
        m.symbolic_summary(x_range=(2.0, 1.0))
    with pytest.raises(ValueError):
        m.symbolic_summary(n_samples=2)
    with pytest.raises(ValueError):
        m.symbolic_summary(top_k=0)
    with pytest.raises(ValueError):
        m.compile_for_inference(margin=-1.0)
    with pytest.raises(ValueError):
        m.compile_for_inference(calibration_x=mx.zeros((2, 5)))


def test_native_validation_branches():
    x = np.ones((2, 4), dtype=np.float32)
    grid = np.broadcast_to(np.linspace(-2, 2, 11, dtype=np.float32), (4, 11)).copy()
    w_spl = np.ones((4, 7, 3), dtype=np.float32)
    w_spl_odk = np.ones((3, 4, 7), dtype=np.float32)

    with pytest.raises(ValueError):
        native.bspline_basis_cpu(np.ones((4,), dtype=np.float32), grid, 4, 3)
    with pytest.raises(ValueError):
        native.bspline_basis_cpu(x, np.ones((3, 11), dtype=np.float32), 4, 3)

    with pytest.raises(ValueError):
        native.compute_adaptive_grid(np.ones((4,), dtype=np.float32), 4, 3)
    g3 = native.compute_adaptive_grid(np.ones((2, 3, 4), dtype=np.float32), 4, 3)
    mx.eval(g3)
    assert g3.shape == (4, 11)

    with pytest.raises(ValueError):
        native.fit_bspline_coeffs(np.ones((4,), dtype=np.float32), np.ones((2, 4, 3), dtype=np.float32), grid, 4, 3)
    with pytest.raises(ValueError):
        native.fit_bspline_coeffs(x, np.ones((2, 4), dtype=np.float32), grid, 4, 3)
    with pytest.raises(ValueError):
        native.fit_bspline_coeffs(x, np.ones((3, 4, 3), dtype=np.float32), grid, 4, 3)
    with pytest.raises(ValueError):
        native.fit_bspline_coeffs(x, np.ones((2, 4, 3), dtype=np.float32), np.ones((3, 11), dtype=np.float32), 4, 3)
    c4 = native.fit_bspline_coeffs(np.ones((2, 2, 4), dtype=np.float32), np.ones((2, 2, 4, 3), dtype=np.float32), grid, 4, 3)
    mx.eval(c4)
    assert c4.shape == (3, 4, 7)

    with pytest.raises(ValueError):
        native.fit_symbolic_1d(np.ones((4,), dtype=np.float32), np.ones((5,), dtype=np.float32))
    with pytest.raises(ValueError):
        native.edge_importance(np.ones((2, 4), dtype=np.float32))

    # lut_eval_cpu / metal_lut_forward / metal_bspline_forward / metal_cheby_forward
    lut_od = np.ones((3, 4, 8), dtype=np.float32)
    with pytest.raises(ValueError):
        native.lut_eval_cpu(np.ones((4,), dtype=np.float32), lut_od, None, -1, 1)
    with pytest.raises(ValueError):
        native.lut_eval_cpu(x, np.ones((3, 5, 8), dtype=np.float32), None, -1, 1)
    with pytest.raises(ValueError):
        native.lut_eval_cpu(x, lut_od, np.ones((5,), dtype=np.float32), -1, 1)

    with pytest.raises(ValueError):
        native.metal_bspline_forward(np.ones((4,), dtype=np.float32), grid, w_spl_odk, None, None, 4, 3)
    with pytest.raises(ValueError):
        native.metal_bspline_forward(x, grid, np.ones((3, 5, 7), dtype=np.float32), None, None, 4, 3)
    with pytest.raises(ValueError):
        native.metal_bspline_forward(x, np.ones((3, 11), dtype=np.float32), w_spl_odk, None, None, 4, 3)
    with pytest.raises(ValueError):
        native.metal_bspline_forward(x, grid, w_spl_odk, np.ones((2, 4), dtype=np.float32), None, 4, 3)
    with pytest.raises(ValueError):
        native.metal_bspline_forward(x, grid, w_spl_odk, None, np.ones((5,), dtype=np.float32), 4, 3)

    with pytest.raises(ValueError):
        native.metal_lut_forward(np.ones((4,), dtype=np.float32), lut_od, None, -1, 1)
    with pytest.raises(ValueError):
        native.metal_lut_forward(x, np.ones((3, 5, 8), dtype=np.float32), None, -1, 1)
    with pytest.raises(ValueError):
        native.metal_lut_forward(x, lut_od, np.ones((5,), dtype=np.float32), -1, 1)

    coef = np.ones((3, 4, 5), dtype=np.float32)
    with pytest.raises(ValueError):
        native.metal_cheby_forward(x, coef, None, kind=3)
    with pytest.raises(ValueError):
        native.metal_cheby_forward(np.ones((4,), dtype=np.float32), coef, None)
    with pytest.raises(ValueError):
        native.metal_cheby_forward(x, np.ones((3, 5, 5), dtype=np.float32), None)
    with pytest.raises(ValueError):
        native.metal_cheby_forward(x, coef, np.ones((5,), dtype=np.float32))

    # amx_* validation branches
    with pytest.raises(ValueError):
        native.amx_bspline_forward(np.array(1.0, dtype=np.float32), grid, w_spl, None, None, 4, 3)
    with pytest.raises(ValueError):
        native.amx_bspline_forward(x, grid, np.ones((3, 7, 3), dtype=np.float32), None, None, 4, 3)
    with pytest.raises(ValueError):
        native.amx_bspline_forward(x, np.ones((3, 11), dtype=np.float32), w_spl, None, None, 4, 3)
    with pytest.raises(ValueError):
        native.amx_bspline_forward(x, grid, w_spl, np.ones((3, 3), dtype=np.float32), None, 4, 3)
    with pytest.raises(ValueError):
        native.amx_bspline_forward(x, grid, w_spl, None, np.ones((5,), dtype=np.float32), 4, 3)

    c5, s5, wr = np.linspace(-1, 1, 5, dtype=np.float32), np.ones(5, dtype=np.float32), np.ones((4, 5, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        native.amx_rbf_forward(x, c5, s5, np.ones((3, 5, 3), dtype=np.float32), None, None)
    with pytest.raises(ValueError):
        native.amx_rbf_forward(x, c5, s5, np.ones((4, 0, 3), dtype=np.float32), None, None)
    with pytest.raises(ValueError):
        native.amx_rbf_forward(x, np.ones(4, dtype=np.float32), s5, wr, None, None)
    with pytest.raises(ValueError):
        native.amx_rbf_forward(x, c5, s5, wr, np.ones((3, 3), dtype=np.float32), None)
    with pytest.raises(ValueError):
        native.amx_rbf_forward(x, c5, s5, wr, None, np.ones(5, dtype=np.float32))

    with pytest.raises(ValueError):
        native.amx_relukan_forward(x, w_spl, None, None, 4, 3, x_min=2.0, x_max=1.0)
    with pytest.raises(ValueError):
        native.amx_relukan_forward(x, w_spl, None, None, 4, 3, x_min=0.0, x_max=1e-38)
    with pytest.raises(ValueError):
        native.amx_relukan_forward(x, np.ones((3, 7, 3), dtype=np.float32), None, None, 4, 3)
    with pytest.raises(ValueError):
        native.amx_relukan_forward(x, w_spl, np.ones((3, 3), dtype=np.float32), None, 4, 3)
    with pytest.raises(ValueError):
        native.amx_relukan_forward(x, w_spl, None, np.ones(5, dtype=np.float32), 4, 3)

    wp = np.ones((4, 5, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        native.amx_poly_forward(x, wp, None, None, poly_type="bad")
    with pytest.raises(ValueError):
        native.amx_poly_forward(x, np.ones((3, 5, 3), dtype=np.float32), None, None)
    with pytest.raises(ValueError):
        native.amx_poly_forward(x, np.ones((4, 35, 3), dtype=np.float32), None, None)
    with pytest.raises(ValueError):
        native.amx_poly_forward(x, wp, np.ones((3, 3), dtype=np.float32), None)
    with pytest.raises(ValueError):
        native.amx_poly_forward(x, wp, None, np.ones(5, dtype=np.float32))
    with pytest.raises(ValueError):
        native.amx_poly_forward(x, wp, None, None, poly_type="jacobi", alpha=float("inf"))
    with pytest.raises(ValueError):
        native.amx_poly_forward(x, wp, None, None, poly_type="laguerre", alpha=-1.0)

    wf = np.ones((4, 6, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        native.amx_fourier_forward(x, np.ones((4, 5, 3), dtype=np.float32), None, None)
    with pytest.raises(ValueError):
        native.amx_fourier_forward(x, wf, np.ones((3, 3), dtype=np.float32), None)
    with pytest.raises(ValueError):
        native.amx_fourier_forward(x, wf, None, np.ones(5, dtype=np.float32))

    a_r, b_r, w_r = np.ones((2, 6), dtype=np.float32), np.ones((2, 4), dtype=np.float32), np.ones((4, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        native.amx_rational_forward(x, a_r, b_r, np.ones((3, 3), dtype=np.float32), None)
    with pytest.raises(ValueError):
        native.amx_rational_forward(x, a_r, np.ones((3, 4), dtype=np.float32), w_r, None)
    with pytest.raises(ValueError):
        native.amx_rational_forward(x, np.ones((5, 6), dtype=np.float32), np.ones((5, 4), dtype=np.float32), w_r, None)
    with pytest.raises(ValueError):
        native.amx_rational_forward(x, a_r, b_r, w_r, np.ones(5, dtype=np.float32))

    lut_dlo = np.ones((4, 8, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        native.amx_lut_forward(x, lut_dlo, None, -1, 1, interp="bad")
    with pytest.raises(ValueError):
        native.amx_lut_forward(x, np.ones((3, 8, 3), dtype=np.float32), None, -1, 1)
    with pytest.raises(ValueError):
        native.amx_lut_forward(x, lut_dlo, np.ones(5, dtype=np.float32), -1, 1)
    y_l0 = native.amx_lut_forward(np.zeros((0, 4), dtype=np.float32), lut_dlo, None, -1, 1)
    assert y_l0.shape == (0, 3)

    ww = np.ones((4, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        native.amx_wav_forward(x, ww, ww, ww, None, None, wavelet="bad")
    with pytest.raises(ValueError):
        native.amx_wav_forward(x, np.ones((3, 3), dtype=np.float32), ww, ww, None, None)
    with pytest.raises(ValueError):
        native.amx_wav_forward(x, ww, np.ones((3, 3), dtype=np.float32), ww, None, None)
    with pytest.raises(ValueError):
        native.amx_wav_forward(x, ww, ww, ww, np.ones((3, 3), dtype=np.float32), None)
    with pytest.raises(ValueError):
        native.amx_wav_forward(x, ww, ww, ww, None, np.ones(5, dtype=np.float32))
