# Contributing to mlx-KANs

Want to contribute, or share benchmark numbers from an M2/M3/M4 (Pro/Max/Ultra) Mac? Please open an issue or pull request on GitHub.

## Bugs and questions

If something doesn't work, you have a question, or you'd like another KAN variant, open an issue at <https://github.com/Shuril/mlx-KANs/issues>. When reporting a bug, please include your macOS version, your Apple Silicon chip, your Python and MLX versions, and a small script showing how you're hitting the problem along with the full traceback.

## Building locally

You'll need to be running macOS on Apple Silicon, with Xcode's Command Line Tools (`xcode-select --install`) and Python 3.10+. Then run:

```bash
git clone https://github.com/Shuril/mlx-KANs.git
cd mlx-KANs
pip install "mlx>=0.20.0" "numpy>=1.24.0" "pytest>=8.0" hypothesis
pip install --no-build-isolation -e .
```

If you'd also like to build the standalone C library (`libmlx_kans.dylib`), run:

```bash
make
```

## Tests and benchmarks

Before submitting a pull request, run:

```bash
pytest tests/
```

This tests that the layers compute what they should, that their derivatives match finite differences, that the C bindings behave properly, and various other properties via Hypothesis. You can also benchmark how fast they are compared to naive MLX implementations in `benchmarks/bench_all.py`:

```bash
python3 benchmarks/bench_all.py
```

## Pull requests

1. Fork the repo and make a branch off `main`.
2. If your pull request adds or changes a layer, Metal kernel, or C function, include tests for it under `tests/` (with gradient tests in `tests/test_backward.py`).
3. Run `pytest tests/` and make sure nothing fails or produces `NaN`/`Inf` values.
4. Describe any performance or memory differences in your pull request.
