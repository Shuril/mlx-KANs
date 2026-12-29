#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>
#include "mlx_kans.h"

static void raise_status_error(mlx_kans_status_t st, const char* fn) {
    switch (st) {
        case MLX_KANS_ERR_INVALID_ARG:
            PyErr_Format(PyExc_ValueError, "%s: invalid argument", fn);
            break;
        case MLX_KANS_ERR_ALLOC:
            PyErr_NoMemory();
            break;
        case MLX_KANS_ERR_SINGULAR:
            PyErr_Format(PyExc_RuntimeError, "%s: singular linear system", fn);
            break;
        case MLX_KANS_ERR_METAL_UNAVAILABLE:
            PyErr_Format(PyExc_RuntimeError, "%s: Metal GPU unavailable", fn);
            break;
        case MLX_KANS_ERR_METAL_COMPILE:
            PyErr_Format(PyExc_RuntimeError, "%s: Metal shader compilation failed", fn);
            break;
        case MLX_KANS_ERR_METAL_EXEC:
            PyErr_Format(PyExc_RuntimeError, "%s: Metal kernel execution failed", fn);
            break;
        default:
            PyErr_Format(PyExc_RuntimeError, "%s: error code %d", fn, (int)st);
            break;
    }
}

static int is_native_f32_format(const char* fmt) {
    if (fmt == NULL) return 0;
    if (strcmp(fmt, "f") == 0 || strcmp(fmt, "@f") == 0 || strcmp(fmt, "=f") == 0) {
        return 1;
    }
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    if (strcmp(fmt, ">f") == 0) return 1;
#else
    if (strcmp(fmt, "<f") == 0) return 1;
#endif
    return 0;
}

static int calc_elems2(int a, int b, size_t* out, const char* fn) {
    if (a <= 0 || b <= 0) {
        PyErr_Format(PyExc_ValueError, "%s: dimensions must be positive", fn);
        return -1;
    }
    size_t sa = (size_t)a, sb = (size_t)b;
    if (sa > (SIZE_MAX / sizeof(float)) / sb) {
        PyErr_Format(PyExc_OverflowError, "%s: buffer size overflow", fn);
        return -1;
    }
    *out = sa * sb;
    return 0;
}

static int calc_elems3(int a, int b, int c, size_t* out, const char* fn) {
    if (a <= 0 || b <= 0 || c <= 0) {
        PyErr_Format(PyExc_ValueError, "%s: dimensions must be positive", fn);
        return -1;
    }
    size_t sa = (size_t)a, sb = (size_t)b, sc = (size_t)c;
    if (sa > (SIZE_MAX / sizeof(float)) / sb) {
        PyErr_Format(PyExc_OverflowError, "%s: buffer size overflow", fn);
        return -1;
    }
    size_t ab = sa * sb;
    if (ab > (SIZE_MAX / sizeof(float)) / sc) {
        PyErr_Format(PyExc_OverflowError, "%s: buffer size overflow", fn);
        return -1;
    }
    *out = ab * sc;
    return 0;
}

static int get_ro_f32_buf(PyObject* obj, Py_buffer* view, size_t expected_elems, const char* name) {
    if (expected_elems > SIZE_MAX / sizeof(float)) {
        PyErr_Format(PyExc_OverflowError, "%s expected size overflows", name);
        return -1;
    }
    if (PyObject_GetBuffer(obj, view, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) != 0) {
        return -1;
    }
    if (view->itemsize != (Py_ssize_t)sizeof(float) || !is_native_f32_format(view->format)) {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_TypeError, "%s must be a native float32 contiguous buffer", name);
        return -1;
    }
    if (view->len < 0 || (size_t)view->len < expected_elems * sizeof(float)) {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_ValueError, "%s buffer too small (need %zu floats)", name, expected_elems);
        return -1;
    }
    if (view->len > 0 && (((uintptr_t)view->buf) % _Alignof(float)) != 0) {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_ValueError, "%s buffer must be %zu-byte aligned", name, (size_t)_Alignof(float));
        return -1;
    }
    return 0;
}

static int get_rw_f32_buf(PyObject* obj, Py_buffer* view, size_t expected_elems, const char* name) {
    if (expected_elems > SIZE_MAX / sizeof(float)) {
        PyErr_Format(PyExc_OverflowError, "%s expected size overflows", name);
        return -1;
    }
    if (PyObject_GetBuffer(obj, view, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE | PyBUF_FORMAT) != 0) {
        return -1;
    }
    if (view->itemsize != (Py_ssize_t)sizeof(float) || !is_native_f32_format(view->format)) {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_TypeError, "%s output must be a writable native float32 contiguous buffer", name);
        return -1;
    }
    if (view->len < 0 || (size_t)view->len < expected_elems * sizeof(float)) {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_ValueError, "%s output buffer too small (need %zu floats)", name, expected_elems);
        return -1;
    }
    if (view->len > 0 && (((uintptr_t)view->buf) % _Alignof(float)) != 0) {
        PyBuffer_Release(view);
        PyErr_Format(PyExc_ValueError, "%s output buffer must be %zu-byte aligned", name, (size_t)_Alignof(float));
        return -1;
    }
    return 0;
}

static int buffers_overlap(const Py_buffer* a, const Py_buffer* b) {
    if (!a->buf || !b->buf || a->len <= 0 || b->len <= 0) return 0;
    uintptr_t a0 = (uintptr_t)a->buf;
    uintptr_t b0 = (uintptr_t)b->buf;
    uintptr_t alen = (uintptr_t)a->len;
    uintptr_t blen = (uintptr_t)b->len;
    return (a0 < b0) ? ((b0 - a0) < alen) : ((a0 - b0) < blen);
}

static int check_no_overlap(
    const Py_buffer* out_buf,
    const Py_buffer* const* inputs,
    size_t n_inputs,
    const char* fn
) {
    for (size_t i = 0; i < n_inputs; ++i) {
        if (inputs[i] && buffers_overlap(out_buf, inputs[i])) {
            PyErr_Format(PyExc_ValueError, "%s: output buffer must not overlap input buffers", fn);
            return -1;
        }
    }
    return 0;
}

static PyObject* py_bspline_basis_cpu(PyObject* self, PyObject* args) {
    (void)self;
    PyObject *ox, *og, *oout;
    int B, D_in, G, k;
    if (!PyArg_ParseTuple(args, "OOOiiii", &ox, &og, &oout, &B, &D_in, &G, &k)) {
        return NULL;
    }
    if (B <= 0 || D_in <= 0 || G <= 0 || k < 1 || k > 15 || G > INT_MAX - 2 * k - 1) {
        PyErr_SetString(PyExc_ValueError, "bspline_basis_cpu: invalid dimensions or spline order");
        return NULL;
    }
    size_t x_n, g_n, out_n;
    if (calc_elems2(B, D_in, &x_n, "bspline_basis_cpu") != 0 ||
        calc_elems2(D_in, G + 2 * k + 1, &g_n, "bspline_basis_cpu") != 0 ||
        calc_elems3(B, D_in, G + k, &out_n, "bspline_basis_cpu") != 0) {
        return NULL;
    }
    Py_buffer bx, bg, bout;
    if (get_ro_f32_buf(ox, &bx, x_n, "x") != 0) return NULL;
    if (get_ro_f32_buf(og, &bg, g_n, "grid") != 0) {
        PyBuffer_Release(&bx);
        return NULL;
    }
    if (get_rw_f32_buf(oout, &bout, out_n, "out") != 0) {
        PyBuffer_Release(&bx);
        PyBuffer_Release(&bg);
        return NULL;
    }

    const Py_buffer* ins[] = {&bx, &bg};
    if (check_no_overlap(&bout, ins, 2, "bspline_basis_cpu") != 0) {
        PyBuffer_Release(&bx);
        PyBuffer_Release(&bg);
        PyBuffer_Release(&bout);
        return NULL;
    }

    mlx_kans_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = mlx_kans_bspline_basis_cpu(
        (const float*)bx.buf, (const float*)bg.buf, (float*)bout.buf,
        B, D_in, G, k
    );
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bx);
    PyBuffer_Release(&bg);
    PyBuffer_Release(&bout);

    if (st != MLX_KANS_OK) {
        raise_status_error(st, "bspline_basis_cpu");
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject* py_compute_adaptive_grid(PyObject* self, PyObject* args) {
    (void)self;
    PyObject *ox, *ogrid;
    int B, D_in, G, k;
    float grid_eps, margin;
    if (!PyArg_ParseTuple(args, "OOiiiiff", &ox, &ogrid, &B, &D_in, &G, &k, &grid_eps, &margin)) {
        return NULL;
    }
    if (B <= 0 || D_in <= 0 || G <= 0 || k < 1 || k > 15 || G > INT_MAX - 2 * k - 1) {
        PyErr_SetString(PyExc_ValueError, "compute_adaptive_grid: invalid dimensions or spline order");
        return NULL;
    }
    size_t x_n, g_n;
    if (calc_elems2(B, D_in, &x_n, "compute_adaptive_grid") != 0 ||
        calc_elems2(D_in, G + 2 * k + 1, &g_n, "compute_adaptive_grid") != 0) {
        return NULL;
    }
    Py_buffer bx, bg;
    if (get_ro_f32_buf(ox, &bx, x_n, "x") != 0) return NULL;
    if (get_rw_f32_buf(ogrid, &bg, g_n, "out_grid") != 0) {
        PyBuffer_Release(&bx);
        return NULL;
    }

    const Py_buffer* ins[] = {&bx};
    if (check_no_overlap(&bg, ins, 1, "compute_adaptive_grid") != 0) {
        PyBuffer_Release(&bx);
        PyBuffer_Release(&bg);
        return NULL;
    }

    mlx_kans_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = mlx_kans_compute_adaptive_grid(
        (const float*)bx.buf, (float*)bg.buf, B, D_in, G, k, grid_eps, margin
    );
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bx);
    PyBuffer_Release(&bg);

    if (st != MLX_KANS_OK) {
        raise_status_error(st, "compute_adaptive_grid");
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject* py_fit_bspline_coeffs(PyObject* self, PyObject* args) {
    (void)self;
    PyObject *ox, *oy, *og, *ocoef;
    int B, D_in, D_out, G_new, k;
    float ridge_lambda;
    if (!PyArg_ParseTuple(
            args, "OOOOiiiiif",
            &ox, &oy, &og, &ocoef, &B, &D_in, &D_out, &G_new, &k, &ridge_lambda)) {
        return NULL;
    }
    if (B <= 0 || D_in <= 0 || D_out <= 0 || G_new <= 0 || k < 1 || k > 15 ||
        G_new > INT_MAX - 2 * k - 1) {
        PyErr_SetString(PyExc_ValueError, "fit_bspline_coeffs: invalid dimensions or spline order");
        return NULL;
    }
    size_t x_n, y_n, g_n, c_n;
    if (calc_elems2(B, D_in, &x_n, "fit_bspline_coeffs") != 0 ||
        calc_elems3(B, D_in, D_out, &y_n, "fit_bspline_coeffs") != 0 ||
        calc_elems2(D_in, G_new + 2 * k + 1, &g_n, "fit_bspline_coeffs") != 0 ||
        calc_elems3(D_out, D_in, G_new + k, &c_n, "fit_bspline_coeffs") != 0) {
        return NULL;
    }
    Py_buffer bx, by, bg, bc;
    if (get_ro_f32_buf(ox, &bx, x_n, "x") != 0) return NULL;
    if (get_ro_f32_buf(oy, &by, y_n, "y_spline") != 0) {
        PyBuffer_Release(&bx);
        return NULL;
    }
    if (get_ro_f32_buf(og, &bg, g_n, "new_grid") != 0) {
        PyBuffer_Release(&bx);
        PyBuffer_Release(&by);
        return NULL;
    }
    if (get_rw_f32_buf(ocoef, &bc, c_n, "out_coef") != 0) {
        PyBuffer_Release(&bx);
        PyBuffer_Release(&by);
        PyBuffer_Release(&bg);
        return NULL;
    }

    const Py_buffer* ins[] = {&bx, &by, &bg};
    if (check_no_overlap(&bc, ins, 3, "fit_bspline_coeffs") != 0) {
        PyBuffer_Release(&bx);
        PyBuffer_Release(&by);
        PyBuffer_Release(&bg);
        PyBuffer_Release(&bc);
        return NULL;
    }

    mlx_kans_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = mlx_kans_fit_bspline_coeffs(
        (const float*)bx.buf, (const float*)by.buf, (const float*)bg.buf,
        (float*)bc.buf, B, D_in, D_out, G_new, k, ridge_lambda
    );
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bx);
    PyBuffer_Release(&by);
    PyBuffer_Release(&bg);
    PyBuffer_Release(&bc);

    if (st != MLX_KANS_OK) {
        raise_status_error(st, "fit_bspline_coeffs");
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject* py_fit_symbolic_1d(PyObject* self, PyObject* args) {
    (void)self;
    PyObject *ox, *oy;
    int top_k = 3;
    if (!PyArg_ParseTuple(args, "OO|i", &ox, &oy, &top_k)) {
        return NULL;
    }
    Py_buffer bx, by;
    if (PyObject_GetBuffer(ox, &bx, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) != 0) return NULL;
    if (PyObject_GetBuffer(oy, &by, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) != 0) {
        PyBuffer_Release(&bx);
        return NULL;
    }
    if (bx.itemsize != (Py_ssize_t)sizeof(float) || !is_native_f32_format(bx.format) ||
        by.itemsize != (Py_ssize_t)sizeof(float) || !is_native_f32_format(by.format)) {
        PyBuffer_Release(&bx);
        PyBuffer_Release(&by);
        PyErr_SetString(PyExc_TypeError, "x and y must be native float32 contiguous buffers");
        return NULL;
    }
    if (bx.len < 0 || by.len != bx.len || (bx.len % (Py_ssize_t)sizeof(float)) != 0) {
        PyBuffer_Release(&bx);
        PyBuffer_Release(&by);
        PyErr_SetString(PyExc_ValueError, "x and y must be matching float32 buffers");
        return NULL;
    }
    if ((((uintptr_t)bx.buf) % _Alignof(float)) != 0 || (((uintptr_t)by.buf) % _Alignof(float)) != 0) {
        PyBuffer_Release(&bx);
        PyBuffer_Release(&by);
        PyErr_Format(PyExc_ValueError, "x and y buffers must be %zu-byte aligned", (size_t)_Alignof(float));
        return NULL;
    }
    Py_ssize_t n_sz = bx.len / (Py_ssize_t)sizeof(float);
    if (n_sz < 4 || n_sz > INT32_MAX) {
        PyBuffer_Release(&bx);
        PyBuffer_Release(&by);
        PyErr_SetString(PyExc_ValueError, "x and y length must be in [4, INT32_MAX]");
        return NULL;
    }
    int32_t n = (int32_t)n_sz;
    if (top_k < 1) {
        PyBuffer_Release(&bx);
        PyBuffer_Release(&by);
        PyErr_SetString(PyExc_ValueError, "fit_symbolic_1d: top_k must be >= 1");
        return NULL;
    }
    if (top_k > 16) top_k = 16;

    mlx_kans_symbolic_fit_t fits[16];
    int32_t count = 0;
    mlx_kans_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = mlx_kans_fit_symbolic_1d((const float*)bx.buf, (const float*)by.buf, n, top_k, fits, &count);
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bx);
    PyBuffer_Release(&by);

    if (st != MLX_KANS_OK) {
        raise_status_error(st, "fit_symbolic_1d");
        return NULL;
    }

    PyObject* res = PyList_New(count);
    if (!res) return NULL;
    for (int32_t i = 0; i < count; ++i) {
        PyObject* d = Py_BuildValue(
            "{s:i,s:s,s:d,s:d,s:d,s:d,s:d,s:d}",
            "func_id", fits[i].func_id,
            "name", fits[i].name,
            "a", fits[i].a,
            "b", fits[i].b,
            "c", fits[i].c,
            "d", fits[i].d,
            "r2", fits[i].r2,
            "mse", fits[i].mse
        );
        if (!d) {
            Py_DECREF(res);
            return NULL;
        }
        PyList_SET_ITEM(res, i, d);
    }
    return res;
}

static PyObject* py_edge_importance(PyObject* self, PyObject* args) {
    (void)self;
    PyObject *oye, *ol1, *ol2;
    int B, D_out, D_in;
    if (!PyArg_ParseTuple(args, "OOOiii", &oye, &ol1, &ol2, &B, &D_out, &D_in)) {
        return NULL;
    }
    size_t ye_n, out_n;
    if (calc_elems3(B, D_out, D_in, &ye_n, "edge_importance") != 0 ||
        calc_elems2(D_out, D_in, &out_n, "edge_importance") != 0) {
        return NULL;
    }
    Py_buffer bye, bl1, bl2;
    if (get_ro_f32_buf(oye, &bye, ye_n, "y_edges") != 0) return NULL;
    if (get_rw_f32_buf(ol1, &bl1, out_n, "out_l1") != 0) {
        PyBuffer_Release(&bye);
        return NULL;
    }
    if (get_rw_f32_buf(ol2, &bl2, out_n, "out_l2") != 0) {
        PyBuffer_Release(&bye);
        PyBuffer_Release(&bl1);
        return NULL;
    }

    const Py_buffer* ins1[] = {&bye, &bl2};
    const Py_buffer* ins2[] = {&bye};
    if (check_no_overlap(&bl1, ins1, 2, "edge_importance") != 0 ||
        check_no_overlap(&bl2, ins2, 1, "edge_importance") != 0) {
        PyBuffer_Release(&bye);
        PyBuffer_Release(&bl1);
        PyBuffer_Release(&bl2);
        return NULL;
    }

    mlx_kans_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = mlx_kans_edge_importance(
        (const float*)bye.buf, (float*)bl1.buf, (float*)bl2.buf, B, D_out, D_in
    );
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bye);
    PyBuffer_Release(&bl1);
    PyBuffer_Release(&bl2);

    if (st != MLX_KANS_OK) {
        raise_status_error(st, "edge_importance");
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject* py_lut_eval_cpu(PyObject* self, PyObject* args) {
    (void)self;
    PyObject *ox, *olut, *obias, *oy;
    int B, D_in, D_out, lut_size;
    float x_min, x_max;
    if (!PyArg_ParseTuple(
            args, "OOOOiiiiff",
            &ox, &olut, &obias, &oy, &B, &D_in, &D_out, &lut_size, &x_min, &x_max)) {
        return NULL;
    }
    if (lut_size < 2 || lut_size > (1 << 24) + 1) {
        PyErr_SetString(PyExc_ValueError, "lut_eval_cpu: lut_size must be in [2, 16777217]");
        return NULL;
    }
    size_t x_n, lut_n, y_n;
    if (calc_elems2(B, D_in, &x_n, "lut_eval_cpu") != 0 ||
        calc_elems3(D_out, D_in, lut_size, &lut_n, "lut_eval_cpu") != 0 ||
        calc_elems2(B, D_out, &y_n, "lut_eval_cpu") != 0) {
        return NULL;
    }
    Py_buffer bx, blut, bbias, by;
    int has_bias = (obias != Py_None);
    if (get_ro_f32_buf(ox, &bx, x_n, "x") != 0) return NULL;
    if (get_ro_f32_buf(olut, &blut, lut_n, "lut") != 0) {
        PyBuffer_Release(&bx);
        return NULL;
    }
    if (has_bias && get_ro_f32_buf(obias, &bbias, (size_t)D_out, "bias") != 0) {
        PyBuffer_Release(&bx);
        PyBuffer_Release(&blut);
        return NULL;
    }
    if (get_rw_f32_buf(oy, &by, y_n, "y") != 0) {
        PyBuffer_Release(&bx);
        PyBuffer_Release(&blut);
        if (has_bias) PyBuffer_Release(&bbias);
        return NULL;
    }

    const Py_buffer* ins[] = {&bx, &blut, has_bias ? &bbias : NULL};
    if (check_no_overlap(&by, ins, 3, "lut_eval_cpu") != 0) {
        PyBuffer_Release(&bx);
        PyBuffer_Release(&blut);
        if (has_bias) PyBuffer_Release(&bbias);
        PyBuffer_Release(&by);
        return NULL;
    }

    mlx_kans_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = mlx_kans_lut_eval_cpu(
        (const float*)bx.buf, (const float*)blut.buf,
        has_bias ? (const float*)bbias.buf : NULL,
        (float*)by.buf, B, D_in, D_out, lut_size, x_min, x_max
    );
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bx);
    PyBuffer_Release(&blut);
    if (has_bias) PyBuffer_Release(&bbias);
    PyBuffer_Release(&by);

    if (st != MLX_KANS_OK) {
        raise_status_error(st, "lut_eval_cpu");
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject* py_metal_device_info(PyObject* self, PyObject* Py_UNUSED(ignored)) {
    (void)self;
#if MLX_KANS_HAS_METAL
    mlx_kans_metal_device_info_t info;
    mlx_kans_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = mlx_kans_metal_get_device_info(&info);
    Py_END_ALLOW_THREADS
    if (st != MLX_KANS_OK) {
        raise_status_error(st, "metal_device_info");
        return NULL;
    }
    return Py_BuildValue(
        "{s:s,s:K,s:K,s:I,s:O,s:I}",
        "device_name", info.device_name,
        "recommended_max_working_set_bytes", (unsigned long long)info.recommended_max_working_set_bytes,
        "max_buffer_length", (unsigned long long)info.max_buffer_length,
        "max_threads_per_threadgroup", (unsigned int)info.max_threads_per_threadgroup,
        "has_unified_memory", info.has_unified_memory ? Py_True : Py_False,
        "simd_width", (unsigned int)info.simd_width
    );
#else
    PyErr_SetString(PyExc_RuntimeError, "Metal support not compiled on this platform");
    return NULL;
#endif
}

/* Direct Metal API uses output-major weight layouts:
 * w_spl/lut/coef [D_out, D_in, K], w_base [D_out, D_in]. */
static PyObject* py_metal_bspline_forward(PyObject* self, PyObject* args) {
    (void)self;
#if MLX_KANS_HAS_METAL
    PyObject *ox, *og, *ows, *owb, *ob, *oy;
    int B, D_in, D_out, G, k, base_act;
    if (!PyArg_ParseTuple(
            args, "OOOOOOiiiiii",
            &ox, &og, &ows, &owb, &ob, &oy, &B, &D_in, &D_out, &G, &k, &base_act)) {
        return NULL;
    }
    if (B <= 0 || D_in <= 0 || D_out <= 0 || G <= 0 || k < 1 || k > 15 ||
        G > INT_MAX - 2 * k - 1) {
        PyErr_SetString(PyExc_ValueError, "metal_bspline_forward: invalid dimensions or spline order");
        return NULL;
    }
    size_t x_n, g_n, ws_n, wb_n, y_n;
    if (calc_elems2(B, D_in, &x_n, "metal_bspline_forward") != 0 ||
        calc_elems2(D_in, G + 2 * k + 1, &g_n, "metal_bspline_forward") != 0 ||
        calc_elems3(D_out, D_in, G + k, &ws_n, "metal_bspline_forward") != 0 ||
        calc_elems2(D_out, D_in, &wb_n, "metal_bspline_forward") != 0 ||
        calc_elems2(B, D_out, &y_n, "metal_bspline_forward") != 0) {
        return NULL;
    }
    Py_buffer bx, bg, bws, bwb, bb, by;
    int has_wb = (owb != Py_None);
    int has_b = (ob != Py_None);
    if (get_ro_f32_buf(ox, &bx, x_n, "x") != 0) return NULL;
    if (get_ro_f32_buf(og, &bg, g_n, "grid") != 0) {
        PyBuffer_Release(&bx);
        return NULL;
    }
    if (get_ro_f32_buf(ows, &bws, ws_n, "w_spl") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bg);
        return NULL;
    }
    if (has_wb && get_ro_f32_buf(owb, &bwb, wb_n, "w_base") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bg); PyBuffer_Release(&bws);
        return NULL;
    }
    if (has_b && get_ro_f32_buf(ob, &bb, (size_t)D_out, "bias") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bg); PyBuffer_Release(&bws);
        if (has_wb) PyBuffer_Release(&bwb);
        return NULL;
    }
    if (get_rw_f32_buf(oy, &by, y_n, "y") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bg); PyBuffer_Release(&bws);
        if (has_wb) PyBuffer_Release(&bwb);
        if (has_b) PyBuffer_Release(&bb);
        return NULL;
    }

    const Py_buffer* ins[] = {&bx, &bg, &bws, has_wb ? &bwb : NULL, has_b ? &bb : NULL};
    if (check_no_overlap(&by, ins, 5, "metal_bspline_forward") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bg); PyBuffer_Release(&bws);
        if (has_wb) PyBuffer_Release(&bwb);
        if (has_b) PyBuffer_Release(&bb);
        PyBuffer_Release(&by);
        return NULL;
    }

    mlx_kans_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = mlx_kans_metal_bspline_forward(
        (const float*)bx.buf, (const float*)bg.buf, (const float*)bws.buf,
        has_wb ? (const float*)bwb.buf : NULL,
        has_b ? (const float*)bb.buf : NULL,
        (float*)by.buf, B, D_in, D_out, G, k, base_act
    );
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bx); PyBuffer_Release(&bg); PyBuffer_Release(&bws);
    if (has_wb) PyBuffer_Release(&bwb);
    if (has_b) PyBuffer_Release(&bb);
    PyBuffer_Release(&by);

    if (st != MLX_KANS_OK) {
        raise_status_error(st, "metal_bspline_forward");
        return NULL;
    }
    Py_RETURN_NONE;
#else
    (void)args;
    PyErr_SetString(PyExc_RuntimeError, "Metal not available");
    return NULL;
#endif
}

static PyObject* py_metal_lut_forward(PyObject* self, PyObject* args) {
    (void)self;
#if MLX_KANS_HAS_METAL
    PyObject *ox, *olut, *obias, *oy;
    int B, D_in, D_out, lut_size;
    float x_min, x_max;
    if (!PyArg_ParseTuple(
            args, "OOOOiiiiff",
            &ox, &olut, &obias, &oy, &B, &D_in, &D_out, &lut_size, &x_min, &x_max)) {
        return NULL;
    }
    if (lut_size < 2 || lut_size > (1 << 24) + 1) {
        PyErr_SetString(PyExc_ValueError, "metal_lut_forward: lut_size must be in [2, 16777217]");
        return NULL;
    }
    size_t x_n, lut_n, y_n;
    if (calc_elems2(B, D_in, &x_n, "metal_lut_forward") != 0 ||
        calc_elems3(D_out, D_in, lut_size, &lut_n, "metal_lut_forward") != 0 ||
        calc_elems2(B, D_out, &y_n, "metal_lut_forward") != 0) {
        return NULL;
    }
    Py_buffer bx, blut, bbias, by;
    int has_bias = (obias != Py_None);
    if (get_ro_f32_buf(ox, &bx, x_n, "x") != 0) return NULL;
    if (get_ro_f32_buf(olut, &blut, lut_n, "lut") != 0) {
        PyBuffer_Release(&bx); return NULL;
    }
    if (has_bias && get_ro_f32_buf(obias, &bbias, (size_t)D_out, "bias") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&blut); return NULL;
    }
    if (get_rw_f32_buf(oy, &by, y_n, "y") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&blut);
        if (has_bias) PyBuffer_Release(&bbias);
        return NULL;
    }

    const Py_buffer* ins[] = {&bx, &blut, has_bias ? &bbias : NULL};
    if (check_no_overlap(&by, ins, 3, "metal_lut_forward") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&blut);
        if (has_bias) PyBuffer_Release(&bbias);
        PyBuffer_Release(&by);
        return NULL;
    }

    mlx_kans_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = mlx_kans_metal_lut_forward(
        (const float*)bx.buf, (const float*)blut.buf,
        has_bias ? (const float*)bbias.buf : NULL,
        (float*)by.buf, B, D_in, D_out, lut_size, x_min, x_max
    );
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bx); PyBuffer_Release(&blut);
    if (has_bias) PyBuffer_Release(&bbias);
    PyBuffer_Release(&by);

    if (st != MLX_KANS_OK) {
        raise_status_error(st, "metal_lut_forward");
        return NULL;
    }
    Py_RETURN_NONE;
#else
    (void)args;
    PyErr_SetString(PyExc_RuntimeError, "Metal not available");
    return NULL;
#endif
}

static PyObject* py_metal_cheby_forward(PyObject* self, PyObject* args) {
    (void)self;
#if MLX_KANS_HAS_METAL
    PyObject *ox, *oc, *ob, *oy;
    int B, D_in, D_out, degree, kind;
    if (!PyArg_ParseTuple(
            args, "OOOOiiiii",
            &ox, &oc, &ob, &oy, &B, &D_in, &D_out, &degree, &kind)) {
        return NULL;
    }
    if (degree < 1 || degree > 64) {
        PyErr_SetString(PyExc_ValueError, "metal_cheby_forward: degree must be in [1, 64]");
        return NULL;
    }
    size_t x_n, c_n, y_n;
    if (calc_elems2(B, D_in, &x_n, "metal_cheby_forward") != 0 ||
        calc_elems3(D_out, D_in, degree + 1, &c_n, "metal_cheby_forward") != 0 ||
        calc_elems2(B, D_out, &y_n, "metal_cheby_forward") != 0) {
        return NULL;
    }
    Py_buffer bx, bc, bb, by;
    int has_bias = (ob != Py_None);
    if (get_ro_f32_buf(ox, &bx, x_n, "x") != 0) return NULL;
    if (get_ro_f32_buf(oc, &bc, c_n, "coef") != 0) {
        PyBuffer_Release(&bx); return NULL;
    }
    if (has_bias && get_ro_f32_buf(ob, &bb, (size_t)D_out, "bias") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bc); return NULL;
    }
    if (get_rw_f32_buf(oy, &by, y_n, "y") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bc);
        if (has_bias) PyBuffer_Release(&bb);
        return NULL;
    }

    const Py_buffer* ins[] = {&bx, &bc, has_bias ? &bb : NULL};
    if (check_no_overlap(&by, ins, 3, "metal_cheby_forward") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bc);
        if (has_bias) PyBuffer_Release(&bb);
        PyBuffer_Release(&by);
        return NULL;
    }

    mlx_kans_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = mlx_kans_metal_cheby_forward(
        (const float*)bx.buf, (const float*)bc.buf,
        has_bias ? (const float*)bb.buf : NULL,
        (float*)by.buf, B, D_in, D_out, degree, kind
    );
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bx); PyBuffer_Release(&bc);
    if (has_bias) PyBuffer_Release(&bb);
    PyBuffer_Release(&by);

    if (st != MLX_KANS_OK) {
        raise_status_error(st, "metal_cheby_forward");
        return NULL;
    }
    Py_RETURN_NONE;
#else
    (void)args;
    PyErr_SetString(PyExc_RuntimeError, "Metal not available");
    return NULL;
#endif
}

static PyObject* py_amx_bspline_forward(PyObject* self, PyObject* args) {
    (void)self;
    PyObject *ox, *og, *ows, *owb, *ob, *oy;
    int B, D_in, D_out, G, k, base_act;
    if (!PyArg_ParseTuple(
            args, "OOOOOOiiiiii",
            &ox, &og, &ows, &owb, &ob, &oy, &B, &D_in, &D_out, &G, &k, &base_act)) {
        return NULL;
    }
    if (B <= 0 || D_in <= 0 || D_out <= 0 || G <= 0 || k < 1 || k > 15 ||
        G > INT_MAX - 2 * k - 1) {
        PyErr_SetString(PyExc_ValueError, "amx_bspline_forward: invalid dimensions or spline order");
        return NULL;
    }
    size_t x_n, g_n, ws_n, wb_n, y_n;
    if (calc_elems2(B, D_in, &x_n, "amx_bspline_forward") != 0 ||
        calc_elems2(D_in, G + 2 * k + 1, &g_n, "amx_bspline_forward") != 0 ||
        calc_elems3(D_in, G + k, D_out, &ws_n, "amx_bspline_forward") != 0 ||
        calc_elems2(D_in, D_out, &wb_n, "amx_bspline_forward") != 0 ||
        calc_elems2(B, D_out, &y_n, "amx_bspline_forward") != 0) {
        return NULL;
    }
    Py_buffer bx, bg, bws, bwb, bb, by;
    int has_wb = (owb != Py_None);
    int has_b = (ob != Py_None);
    if (get_ro_f32_buf(ox, &bx, x_n, "x") != 0) return NULL;
    if (get_ro_f32_buf(og, &bg, g_n, "grid") != 0) {
        PyBuffer_Release(&bx); return NULL;
    }
    if (get_ro_f32_buf(ows, &bws, ws_n, "w_spl") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bg); return NULL;
    }
    if (has_wb && get_ro_f32_buf(owb, &bwb, wb_n, "w_base") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bg); PyBuffer_Release(&bws); return NULL;
    }
    if (has_b && get_ro_f32_buf(ob, &bb, (size_t)D_out, "bias") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bg); PyBuffer_Release(&bws);
        if (has_wb) PyBuffer_Release(&bwb);
        return NULL;
    }
    if (get_rw_f32_buf(oy, &by, y_n, "y") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bg); PyBuffer_Release(&bws);
        if (has_wb) PyBuffer_Release(&bwb);
        if (has_b) PyBuffer_Release(&bb);
        return NULL;
    }

    const Py_buffer* ins[] = {&bx, &bg, &bws, has_wb ? &bwb : NULL, has_b ? &bb : NULL};
    if (check_no_overlap(&by, ins, 5, "amx_bspline_forward") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bg); PyBuffer_Release(&bws);
        if (has_wb) PyBuffer_Release(&bwb);
        if (has_b) PyBuffer_Release(&bb);
        PyBuffer_Release(&by);
        return NULL;
    }

    mlx_kans_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = mlx_kans_amx_bspline_forward(
        (const float*)bx.buf, (const float*)bg.buf, (const float*)bws.buf,
        has_wb ? (const float*)bwb.buf : NULL,
        has_b ? (const float*)bb.buf : NULL,
        (float*)by.buf, B, D_in, D_out, G, k, base_act
    );
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bx); PyBuffer_Release(&bg); PyBuffer_Release(&bws);
    if (has_wb) PyBuffer_Release(&bwb);
    if (has_b) PyBuffer_Release(&bb);
    PyBuffer_Release(&by);

    if (st != MLX_KANS_OK) { raise_status_error(st, "amx_bspline_forward"); return NULL; }
    Py_RETURN_NONE;
}

static PyObject* py_amx_rbf_forward(PyObject* self, PyObject* args) {
    (void)self;
    PyObject *ox, *oc, *os, *owr, *owb, *ob, *oy;
    int B, D_in, D_out, G, mode, per_in, base_act;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOiiiiiii",
            &ox, &oc, &os, &owr, &owb, &ob, &oy,
            &B, &D_in, &D_out, &G, &mode, &per_in, &base_act)) {
        return NULL;
    }
    size_t x_n, c_n, wr_n, wb_n, y_n;
    if (calc_elems2(B, D_in, &x_n, "amx_rbf_forward") != 0 ||
        calc_elems3(D_in, G, D_out, &wr_n, "amx_rbf_forward") != 0 ||
        calc_elems2(D_in, D_out, &wb_n, "amx_rbf_forward") != 0 ||
        calc_elems2(B, D_out, &y_n, "amx_rbf_forward") != 0) {
        return NULL;
    }
    if (per_in) {
        if (calc_elems2(D_in, G, &c_n, "amx_rbf_forward") != 0) return NULL;
    } else {
        c_n = (size_t)G;
    }
    Py_buffer bx, bc, bs, bwr, bwb, bb, by;
    int has_wb = (owb != Py_None);
    int has_b = (ob != Py_None);
    if (get_ro_f32_buf(ox, &bx, x_n, "x") != 0) return NULL;
    if (get_ro_f32_buf(oc, &bc, c_n, "centers") != 0) { PyBuffer_Release(&bx); return NULL; }
    if (get_ro_f32_buf(os, &bs, c_n, "inv_scale") != 0) { PyBuffer_Release(&bx); PyBuffer_Release(&bc); return NULL; }
    if (get_ro_f32_buf(owr, &bwr, wr_n, "w_rbf") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bc); PyBuffer_Release(&bs); return NULL;
    }
    if (has_wb && get_ro_f32_buf(owb, &bwb, wb_n, "w_base") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bc); PyBuffer_Release(&bs); PyBuffer_Release(&bwr); return NULL;
    }
    if (has_b && get_ro_f32_buf(ob, &bb, (size_t)D_out, "bias") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bc); PyBuffer_Release(&bs); PyBuffer_Release(&bwr);
        if (has_wb) PyBuffer_Release(&bwb);
        return NULL;
    }
    if (get_rw_f32_buf(oy, &by, y_n, "y") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bc); PyBuffer_Release(&bs); PyBuffer_Release(&bwr);
        if (has_wb) PyBuffer_Release(&bwb);
        if (has_b) PyBuffer_Release(&bb);
        return NULL;
    }

    const Py_buffer* ins[] = {&bx, &bc, &bs, &bwr, has_wb ? &bwb : NULL, has_b ? &bb : NULL};
    if (check_no_overlap(&by, ins, 6, "amx_rbf_forward") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bc); PyBuffer_Release(&bs); PyBuffer_Release(&bwr);
        if (has_wb) PyBuffer_Release(&bwb);
        if (has_b) PyBuffer_Release(&bb);
        PyBuffer_Release(&by);
        return NULL;
    }

    mlx_kans_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = mlx_kans_amx_rbf_forward(
        (const float*)bx.buf, (const float*)bc.buf, (const float*)bs.buf,
        (const float*)bwr.buf,
        has_wb ? (const float*)bwb.buf : NULL,
        has_b ? (const float*)bb.buf : NULL,
        (float*)by.buf, B, D_in, D_out, G, mode, per_in, base_act
    );
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bx); PyBuffer_Release(&bc); PyBuffer_Release(&bs); PyBuffer_Release(&bwr);
    if (has_wb) PyBuffer_Release(&bwb);
    if (has_b) PyBuffer_Release(&bb);
    PyBuffer_Release(&by);

    if (st != MLX_KANS_OK) { raise_status_error(st, "amx_rbf_forward"); return NULL; }
    Py_RETURN_NONE;
}

static PyObject* py_amx_relukan_forward(PyObject* self, PyObject* args) {
    (void)self;
    PyObject *ox, *owr, *owb, *ob, *oy;
    int B, D_in, D_out, G, k, base_act;
    float x_min, x_max;
    if (!PyArg_ParseTuple(
            args, "OOOOOiiiiiffi",
            &ox, &owr, &owb, &ob, &oy,
            &B, &D_in, &D_out, &G, &k, &x_min, &x_max, &base_act)) {
        return NULL;
    }
    if (G <= 0 || k < 1 || G > INT_MAX - k) {
        PyErr_SetString(PyExc_ValueError, "amx_relukan_forward: invalid G or k");
        return NULL;
    }
    size_t x_n, wr_n, wb_n, y_n;
    if (calc_elems2(B, D_in, &x_n, "amx_relukan_forward") != 0 ||
        calc_elems3(D_in, G + k, D_out, &wr_n, "amx_relukan_forward") != 0 ||
        calc_elems2(D_in, D_out, &wb_n, "amx_relukan_forward") != 0 ||
        calc_elems2(B, D_out, &y_n, "amx_relukan_forward") != 0) {
        return NULL;
    }
    Py_buffer bx, bwr, bwb, bb, by;
    int has_wb = (owb != Py_None);
    int has_b = (ob != Py_None);
    if (get_ro_f32_buf(ox, &bx, x_n, "x") != 0) return NULL;
    if (get_ro_f32_buf(owr, &bwr, wr_n, "w_relu") != 0) {
        PyBuffer_Release(&bx); return NULL;
    }
    if (has_wb && get_ro_f32_buf(owb, &bwb, wb_n, "w_base") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bwr); return NULL;
    }
    if (has_b && get_ro_f32_buf(ob, &bb, (size_t)D_out, "bias") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bwr);
        if (has_wb) PyBuffer_Release(&bwb);
        return NULL;
    }
    if (get_rw_f32_buf(oy, &by, y_n, "y") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bwr);
        if (has_wb) PyBuffer_Release(&bwb);
        if (has_b) PyBuffer_Release(&bb);
        return NULL;
    }

    const Py_buffer* ins[] = {&bx, &bwr, has_wb ? &bwb : NULL, has_b ? &bb : NULL};
    if (check_no_overlap(&by, ins, 4, "amx_relukan_forward") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bwr);
        if (has_wb) PyBuffer_Release(&bwb);
        if (has_b) PyBuffer_Release(&bb);
        PyBuffer_Release(&by);
        return NULL;
    }

    mlx_kans_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = mlx_kans_amx_relukan_forward(
        (const float*)bx.buf, (const float*)bwr.buf,
        has_wb ? (const float*)bwb.buf : NULL,
        has_b ? (const float*)bb.buf : NULL,
        (float*)by.buf, B, D_in, D_out, G, k, x_min, x_max, base_act
    );
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bx); PyBuffer_Release(&bwr);
    if (has_wb) PyBuffer_Release(&bwb);
    if (has_b) PyBuffer_Release(&bb);
    PyBuffer_Release(&by);

    if (st != MLX_KANS_OK) { raise_status_error(st, "amx_relukan_forward"); return NULL; }
    Py_RETURN_NONE;
}

static PyObject* py_amx_poly_forward(PyObject* self, PyObject* args) {
    (void)self;
    PyObject *ox, *owp, *owb, *ob, *oy;
    int B, D_in, D_out, degree, poly_type, normalize, base_act;
    float alpha, beta;
    if (!PyArg_ParseTuple(
            args, "OOOOOiiiiiffii",
            &ox, &owp, &owb, &ob, &oy,
            &B, &D_in, &D_out, &degree, &poly_type, &alpha, &beta, &normalize, &base_act)) {
        return NULL;
    }
    if (degree < 1 || degree > 32) {
        PyErr_SetString(PyExc_ValueError, "amx_poly_forward: degree must be in [1, 32]");
        return NULL;
    }
    size_t x_n, wp_n, wb_n, y_n;
    if (calc_elems2(B, D_in, &x_n, "amx_poly_forward") != 0 ||
        calc_elems3(D_in, degree + 1, D_out, &wp_n, "amx_poly_forward") != 0 ||
        calc_elems2(D_in, D_out, &wb_n, "amx_poly_forward") != 0 ||
        calc_elems2(B, D_out, &y_n, "amx_poly_forward") != 0) {
        return NULL;
    }
    Py_buffer bx, bwp, bwb, bb, by;
    int has_wb = (owb != Py_None);
    int has_b = (ob != Py_None);
    if (get_ro_f32_buf(ox, &bx, x_n, "x") != 0) return NULL;
    if (get_ro_f32_buf(owp, &bwp, wp_n, "w_poly") != 0) {
        PyBuffer_Release(&bx); return NULL;
    }
    if (has_wb && get_ro_f32_buf(owb, &bwb, wb_n, "w_base") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bwp); return NULL;
    }
    if (has_b && get_ro_f32_buf(ob, &bb, (size_t)D_out, "bias") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bwp);
        if (has_wb) PyBuffer_Release(&bwb);
        return NULL;
    }
    if (get_rw_f32_buf(oy, &by, y_n, "y") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bwp);
        if (has_wb) PyBuffer_Release(&bwb);
        if (has_b) PyBuffer_Release(&bb);
        return NULL;
    }

    const Py_buffer* ins[] = {&bx, &bwp, has_wb ? &bwb : NULL, has_b ? &bb : NULL};
    if (check_no_overlap(&by, ins, 4, "amx_poly_forward") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bwp);
        if (has_wb) PyBuffer_Release(&bwb);
        if (has_b) PyBuffer_Release(&bb);
        PyBuffer_Release(&by);
        return NULL;
    }

    mlx_kans_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = mlx_kans_amx_poly_forward(
        (const float*)bx.buf, (const float*)bwp.buf,
        has_wb ? (const float*)bwb.buf : NULL,
        has_b ? (const float*)bb.buf : NULL,
        (float*)by.buf, B, D_in, D_out, degree, poly_type, alpha, beta, normalize, base_act
    );
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bx); PyBuffer_Release(&bwp);
    if (has_wb) PyBuffer_Release(&bwb);
    if (has_b) PyBuffer_Release(&bb);
    PyBuffer_Release(&by);

    if (st != MLX_KANS_OK) { raise_status_error(st, "amx_poly_forward"); return NULL; }
    Py_RETURN_NONE;
}

static PyObject* py_amx_fourier_forward(PyObject* self, PyObject* args) {
    (void)self;
    PyObject *ox, *owf, *owb, *ob, *oy;
    int B, D_in, D_out, G, base_act;
    if (!PyArg_ParseTuple(
            args, "OOOOOiiiii",
            &ox, &owf, &owb, &ob, &oy,
            &B, &D_in, &D_out, &G, &base_act)) {
        return NULL;
    }
    if (G <= 0 || G > INT_MAX / 2) {
        PyErr_SetString(PyExc_ValueError, "amx_fourier_forward: invalid grid_size");
        return NULL;
    }
    size_t x_n, wf_n, wb_n, y_n;
    if (calc_elems2(B, D_in, &x_n, "amx_fourier_forward") != 0 ||
        calc_elems3(D_in, 2 * G, D_out, &wf_n, "amx_fourier_forward") != 0 ||
        calc_elems2(D_in, D_out, &wb_n, "amx_fourier_forward") != 0 ||
        calc_elems2(B, D_out, &y_n, "amx_fourier_forward") != 0) {
        return NULL;
    }
    Py_buffer bx, bwf, bwb, bb, by;
    int has_wb = (owb != Py_None);
    int has_b = (ob != Py_None);
    if (get_ro_f32_buf(ox, &bx, x_n, "x") != 0) return NULL;
    if (get_ro_f32_buf(owf, &bwf, wf_n, "w_fourier") != 0) {
        PyBuffer_Release(&bx); return NULL;
    }
    if (has_wb && get_ro_f32_buf(owb, &bwb, wb_n, "w_base") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bwf); return NULL;
    }
    if (has_b && get_ro_f32_buf(ob, &bb, (size_t)D_out, "bias") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bwf);
        if (has_wb) PyBuffer_Release(&bwb);
        return NULL;
    }
    if (get_rw_f32_buf(oy, &by, y_n, "y") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bwf);
        if (has_wb) PyBuffer_Release(&bwb);
        if (has_b) PyBuffer_Release(&bb);
        return NULL;
    }

    const Py_buffer* ins[] = {&bx, &bwf, has_wb ? &bwb : NULL, has_b ? &bb : NULL};
    if (check_no_overlap(&by, ins, 4, "amx_fourier_forward") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bwf);
        if (has_wb) PyBuffer_Release(&bwb);
        if (has_b) PyBuffer_Release(&bb);
        PyBuffer_Release(&by);
        return NULL;
    }

    mlx_kans_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = mlx_kans_amx_fourier_forward(
        (const float*)bx.buf, (const float*)bwf.buf,
        has_wb ? (const float*)bwb.buf : NULL,
        has_b ? (const float*)bb.buf : NULL,
        (float*)by.buf, B, D_in, D_out, G, base_act
    );
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bx); PyBuffer_Release(&bwf);
    if (has_wb) PyBuffer_Release(&bwb);
    if (has_b) PyBuffer_Release(&bb);
    PyBuffer_Release(&by);

    if (st != MLX_KANS_OK) { raise_status_error(st, "amx_fourier_forward"); return NULL; }
    Py_RETURN_NONE;
}

static PyObject* py_amx_rational_forward(PyObject* self, PyObject* args) {
    (void)self;
    PyObject *ox, *oa, *ob, *ow, *obias, *oy;
    int B, D_in, D_out, num_groups, m_deg, n_deg;
    if (!PyArg_ParseTuple(
            args, "OOOOOOiiiiii",
            &ox, &oa, &ob, &ow, &obias, &oy,
            &B, &D_in, &D_out, &num_groups, &m_deg, &n_deg)) {
        return NULL;
    }
    if (num_groups <= 0 || num_groups > D_in || m_deg < 1 || n_deg < 1 || m_deg > INT_MAX - 1) {
        PyErr_SetString(PyExc_ValueError, "amx_rational_forward: invalid group or degree parameters");
        return NULL;
    }
    size_t x_n, a_n, b_n, w_n, y_n;
    if (calc_elems2(B, D_in, &x_n, "amx_rational_forward") != 0 ||
        calc_elems2(num_groups, m_deg + 1, &a_n, "amx_rational_forward") != 0 ||
        calc_elems2(num_groups, n_deg, &b_n, "amx_rational_forward") != 0 ||
        calc_elems2(D_in, D_out, &w_n, "amx_rational_forward") != 0 ||
        calc_elems2(B, D_out, &y_n, "amx_rational_forward") != 0) {
        return NULL;
    }
    Py_buffer bx, ba, bb, bw, bbias, by;
    int has_bias = (obias != Py_None);
    if (get_ro_f32_buf(ox, &bx, x_n, "x") != 0) return NULL;
    if (get_ro_f32_buf(oa, &ba, a_n, "a") != 0) { PyBuffer_Release(&bx); return NULL; }
    if (get_ro_f32_buf(ob, &bb, b_n, "b") != 0) { PyBuffer_Release(&bx); PyBuffer_Release(&ba); return NULL; }
    if (get_ro_f32_buf(ow, &bw, w_n, "weight") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&ba); PyBuffer_Release(&bb); return NULL;
    }
    if (has_bias && get_ro_f32_buf(obias, &bbias, (size_t)D_out, "bias") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&ba); PyBuffer_Release(&bb); PyBuffer_Release(&bw); return NULL;
    }
    if (get_rw_f32_buf(oy, &by, y_n, "y") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&ba); PyBuffer_Release(&bb); PyBuffer_Release(&bw);
        if (has_bias) PyBuffer_Release(&bbias);
        return NULL;
    }

    const Py_buffer* ins[] = {&bx, &ba, &bb, &bw, has_bias ? &bbias : NULL};
    if (check_no_overlap(&by, ins, 5, "amx_rational_forward") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&ba); PyBuffer_Release(&bb); PyBuffer_Release(&bw);
        if (has_bias) PyBuffer_Release(&bbias);
        PyBuffer_Release(&by);
        return NULL;
    }

    mlx_kans_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = mlx_kans_amx_rational_forward(
        (const float*)bx.buf, (const float*)ba.buf, (const float*)bb.buf,
        (const float*)bw.buf, has_bias ? (const float*)bbias.buf : NULL,
        (float*)by.buf, B, D_in, D_out, num_groups, m_deg, n_deg
    );
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bx); PyBuffer_Release(&ba); PyBuffer_Release(&bb); PyBuffer_Release(&bw);
    if (has_bias) PyBuffer_Release(&bbias);
    PyBuffer_Release(&by);

    if (st != MLX_KANS_OK) { raise_status_error(st, "amx_rational_forward"); return NULL; }
    Py_RETURN_NONE;
}

static PyObject* py_amx_lut_forward(PyObject* self, PyObject* args) {
    (void)self;
    PyObject *ox, *olut, *obias, *oy;
    int B, D_in, D_out, lut_size, interp;
    float x_min, x_max;
    if (!PyArg_ParseTuple(
            args, "OOOOiiiiffi",
            &ox, &olut, &obias, &oy,
            &B, &D_in, &D_out, &lut_size, &x_min, &x_max, &interp)) {
        return NULL;
    }
    if (lut_size < 2 || lut_size > (1 << 24) + 1) {
        PyErr_SetString(PyExc_ValueError, "amx_lut_forward: lut_size must be in [2, 16777217]");
        return NULL;
    }
    size_t x_n, lut_n, y_n;
    if (calc_elems2(B, D_in, &x_n, "amx_lut_forward") != 0 ||
        calc_elems3(D_in, lut_size, D_out, &lut_n, "amx_lut_forward") != 0 ||
        calc_elems2(B, D_out, &y_n, "amx_lut_forward") != 0) {
        return NULL;
    }
    Py_buffer bx, blut, bbias, by;
    int has_bias = (obias != Py_None);
    if (get_ro_f32_buf(ox, &bx, x_n, "x") != 0) return NULL;
    if (get_ro_f32_buf(olut, &blut, lut_n, "lut") != 0) {
        PyBuffer_Release(&bx); return NULL;
    }
    if (has_bias && get_ro_f32_buf(obias, &bbias, (size_t)D_out, "bias") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&blut); return NULL;
    }
    if (get_rw_f32_buf(oy, &by, y_n, "y") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&blut);
        if (has_bias) PyBuffer_Release(&bbias);
        return NULL;
    }

    const Py_buffer* ins[] = {&bx, &blut, has_bias ? &bbias : NULL};
    if (check_no_overlap(&by, ins, 3, "amx_lut_forward") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&blut);
        if (has_bias) PyBuffer_Release(&bbias);
        PyBuffer_Release(&by);
        return NULL;
    }

    mlx_kans_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = mlx_kans_amx_lut_forward(
        (const float*)bx.buf, (const float*)blut.buf,
        has_bias ? (const float*)bbias.buf : NULL,
        (float*)by.buf, B, D_in, D_out, lut_size, x_min, x_max, interp
    );
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bx); PyBuffer_Release(&blut);
    if (has_bias) PyBuffer_Release(&bbias);
    PyBuffer_Release(&by);

    if (st != MLX_KANS_OK) { raise_status_error(st, "amx_lut_forward"); return NULL; }
    Py_RETURN_NONE;
}

static PyObject* py_amx_wav_forward(PyObject* self, PyObject* args) {
    (void)self;
    PyObject *ox, *oww, *omu, *osc, *owb, *ob, *oy;
    int B, D_in, D_out, wavelet, base_act;
    if (!PyArg_ParseTuple(
            args, "OOOOOOOiiiii",
            &ox, &oww, &omu, &osc, &owb, &ob, &oy,
            &B, &D_in, &D_out, &wavelet, &base_act)) {
        return NULL;
    }
    size_t x_n, w_n, y_n;
    if (calc_elems2(B, D_in, &x_n, "amx_wav_forward") != 0 ||
        calc_elems2(D_in, D_out, &w_n, "amx_wav_forward") != 0 ||
        calc_elems2(B, D_out, &y_n, "amx_wav_forward") != 0) {
        return NULL;
    }
    Py_buffer bx, bww, bmu, bsc, bwb, bb, by;
    int has_wb = (owb != Py_None);
    int has_b = (ob != Py_None);
    if (get_ro_f32_buf(ox, &bx, x_n, "x") != 0) return NULL;
    if (get_ro_f32_buf(oww, &bww, w_n, "w_wav") != 0) { PyBuffer_Release(&bx); return NULL; }
    if (get_ro_f32_buf(omu, &bmu, w_n, "mu") != 0) { PyBuffer_Release(&bx); PyBuffer_Release(&bww); return NULL; }
    if (get_ro_f32_buf(osc, &bsc, w_n, "scale") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bww); PyBuffer_Release(&bmu); return NULL;
    }
    if (has_wb && get_ro_f32_buf(owb, &bwb, w_n, "w_base") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bww); PyBuffer_Release(&bmu); PyBuffer_Release(&bsc); return NULL;
    }
    if (has_b && get_ro_f32_buf(ob, &bb, (size_t)D_out, "bias") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bww); PyBuffer_Release(&bmu); PyBuffer_Release(&bsc);
        if (has_wb) PyBuffer_Release(&bwb);
        return NULL;
    }
    if (get_rw_f32_buf(oy, &by, y_n, "y") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bww); PyBuffer_Release(&bmu); PyBuffer_Release(&bsc);
        if (has_wb) PyBuffer_Release(&bwb);
        if (has_b) PyBuffer_Release(&bb);
        return NULL;
    }

    const Py_buffer* ins[] = {&bx, &bww, &bmu, &bsc, has_wb ? &bwb : NULL, has_b ? &bb : NULL};
    if (check_no_overlap(&by, ins, 6, "amx_wav_forward") != 0) {
        PyBuffer_Release(&bx); PyBuffer_Release(&bww); PyBuffer_Release(&bmu); PyBuffer_Release(&bsc);
        if (has_wb) PyBuffer_Release(&bwb);
        if (has_b) PyBuffer_Release(&bb);
        PyBuffer_Release(&by);
        return NULL;
    }

    mlx_kans_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = mlx_kans_amx_wav_forward(
        (const float*)bx.buf, (const float*)bww.buf, (const float*)bmu.buf, (const float*)bsc.buf,
        has_wb ? (const float*)bwb.buf : NULL,
        has_b ? (const float*)bb.buf : NULL,
        (float*)by.buf, B, D_in, D_out, wavelet, base_act
    );
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&bx); PyBuffer_Release(&bww); PyBuffer_Release(&bmu); PyBuffer_Release(&bsc);
    if (has_wb) PyBuffer_Release(&bwb);
    if (has_b) PyBuffer_Release(&bb);
    PyBuffer_Release(&by);

    if (st != MLX_KANS_OK) { raise_status_error(st, "amx_wav_forward"); return NULL; }
    Py_RETURN_NONE;
}

static PyMethodDef MlxKansMethods[] = {
    {"bspline_basis_cpu", py_bspline_basis_cpu, METH_VARARGS, "Evaluate B-spline basis on CPU."},
    {"compute_adaptive_grid", py_compute_adaptive_grid, METH_VARARGS, "Compute adaptive quantile+uniform B-spline grid."},
    {"fit_bspline_coeffs", py_fit_bspline_coeffs, METH_VARARGS, "Ridge-regularized Cholesky B-spline least-squares refit."},
    {"fit_symbolic_1d", py_fit_symbolic_1d, METH_VARARGS, "Fit top-k symbolic functions y ~= a*f(b*x+c)+d."},
    {"edge_importance", py_edge_importance, METH_VARARGS, "Compute ARM64 NEON L1/L2 edge importance norms."},
    {"lut_eval_cpu", py_lut_eval_cpu, METH_VARARGS, "Evaluate baked piecewise-linear LUT on CPU."},
    {"metal_device_info", py_metal_device_info, METH_NOARGS, "Query Apple Silicon Metal GPU properties."},
    {"metal_bspline_forward", py_metal_bspline_forward, METH_VARARGS, "Direct Metal B-spline KAN forward pass."},
    {"metal_lut_forward", py_metal_lut_forward, METH_VARARGS, "Direct Metal Baked-LUT KAN forward pass."},
    {"metal_cheby_forward", py_metal_cheby_forward, METH_VARARGS, "Direct Metal Chebyshev KAN forward pass."},
    {"amx_bspline_forward", py_amx_bspline_forward, METH_VARARGS, "Apple AMX + NEON B-spline KAN forward pass."},
    {"amx_rbf_forward", py_amx_rbf_forward, METH_VARARGS, "Apple AMX + vForce RBF/RSWAF KAN forward pass."},
    {"amx_relukan_forward", py_amx_relukan_forward, METH_VARARGS, "Apple AMX + NEON ReLU-KAN forward pass."},
    {"amx_poly_forward", py_amx_poly_forward, METH_VARARGS, "Apple AMX + vForce Polynomial KAN forward pass."},
    {"amx_fourier_forward", py_amx_fourier_forward, METH_VARARGS, "Apple AMX FourierKAN forward pass."},
    {"amx_rational_forward", py_amx_rational_forward, METH_VARARGS, "Apple AMX Safe Pade Rational KAN forward pass."},
    {"amx_lut_forward", py_amx_lut_forward, METH_VARARGS, "ARM64 NEON 4-wide Baked-LUT KAN forward pass."},
    {"amx_wav_forward", py_amx_wav_forward, METH_VARARGS, "CPU/AMX Wavelet KAN forward pass."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef mlx_kans_c_module = {
    PyModuleDef_HEAD_INIT,
    "_mlx_kans_c",
    "Native C, ARM64 NEON, and Metal GPU runtime bindings for mlx_kans",
    -1,
    MlxKansMethods,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit__mlx_kans_c(void) {
    return PyModule_Create(&mlx_kans_c_module);
}
