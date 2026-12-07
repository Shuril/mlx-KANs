"""Metal shader loader and JIT compiler cache for MLX custom kernels."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple

import mlx.core as mx

METAL_DIR = Path(__file__).resolve().parent.parent / "metal"

_KERNEL_RE = re.compile(r"^//\s*@kernel:\s*(\w+)\s*$")
_HEADER_RE = re.compile(r"^//\s*@header\s*$")


@lru_cache(maxsize=32)
def _read_metal_text(filename: str) -> str:
    path = (METAL_DIR / filename).resolve()
    if not path.is_relative_to(METAL_DIR):
        raise ValueError(f"Invalid shader path: {filename!r}")
    return path.read_text(encoding="utf-8")


@lru_cache(maxsize=32)
def parse_metal_file(filename: str) -> Tuple[str, Dict[str, str]]:
    """Parse a .metal file into (header_source, {kernel_name: kernel_body})."""
    common = _read_metal_text("common.metal")
    raw = _read_metal_text(filename)

    header_lines = [common, "\n"]
    kernels: Dict[str, list[str]] = {}
    current_kernel: str | None = None
    in_header = False

    for line in raw.splitlines(keepends=True):
        m_kern = _KERNEL_RE.match(line.strip())
        if m_kern:
            current_kernel = m_kern.group(1)
            kernels[current_kernel] = []
            in_header = False
            continue
        if _HEADER_RE.match(line.strip()):
            in_header = True
            current_kernel = None
            continue

        if current_kernel is not None:
            kernels[current_kernel].append(line)
        elif in_header:
            header_lines.append(line)

    header = "".join(header_lines)
    kernel_bodies = {k: "".join(v) for k, v in kernels.items()}
    return header, kernel_bodies


@lru_cache(maxsize=128)
def get_metal_kernel(
    filename: str,
    kernel_name: str,
    input_names: Tuple[str, ...],
    output_names: Tuple[str, ...],
    atomic_outputs: bool = False,
    ensure_row_contiguous: bool = True,
    math_mode: str = "fast",
):
    """Compile and cache an mx.fast.metal_kernel from our .metal library."""
    header, bodies = parse_metal_file(filename)
    if kernel_name not in bodies:
        raise KeyError(f"Kernel '{kernel_name}' not found in {filename}. Available: {list(bodies)}")
    return mx.fast.metal_kernel(
        name=f"mlx_kans_{kernel_name}",
        input_names=list(input_names),
        output_names=list(output_names),
        source=bodies[kernel_name],
        header=header,
        ensure_row_contiguous=ensure_row_contiguous,
        atomic_outputs=atomic_outputs,
        compile_options={"math_mode": math_mode},
    )


def choose_tg_2d(gx: int, gy: int, max_x: int = 32, max_y: int = 8) -> Tuple[int, int, int]:
    """Choose Apple Silicon SIMD-friendly 2D threadgroup dimensions."""
    tx = min(max_x, max(1, gx))
    ty = min(max_y, max(1, gy))
    while tx * ty > 256 and ty > 1:
        ty //= 2
    return (tx, ty, 1)


def choose_tg_3d(gx: int, gy: int, gz: int) -> Tuple[int, int, int]:
    tx = min(32, max(1, gx))
    ty = min(8, max(1, gy))
    tz = min(4, max(1, gz))
    while tx * ty * tz > 256:
        if tz > 1:
            tz //= 2
        elif ty > 1:
            ty //= 2
        else:
            tx = max(1, tx // 2)
    return (tx, ty, tz)
