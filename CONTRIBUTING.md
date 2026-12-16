# Contributing to mlx-KANs

Contributions, bug reports, and benchmark measurements on additional Apple Silicon hardware (M2, M3, M4, Pro/Max/Ultra) are welcome.

## Reporting bugs and asking questions

For bug reports, open an issue at <https://github.com/Shuril/mlx-KANs/issues> with your macOS version, Apple Silicon chip, Python and MLX versions, a minimal reproducing snippet, and the full traceback. For feature requests or questions, open a GitHub issue describing the target KAN variant, kernel optimization, or API use case.

## Development setup

`mlx-KANs` requires macOS on Apple Silicon with Xcode Command Line Tools (`xcode-select --install`) and Python 3.10+.

```bash
git clone https://github.com/Shuril/mlx-KANs.git
cd mlx-KANs
pip install "mlx>=0.20.0" "numpy>=1.24.0" "pytest>=8.0" hypothesis
pip install --no-build-isolation -e .
```

To build the standalone C dynamic library (`libmlx_kans.dylib`):

```bash
make
```

## Running tests and benchmarks

Before opening a pull request, run the full test suite (forward checks, finite-difference gradient checks, C extension tests, and Hypothesis property tests):

```bash
pytest tests/
```

To check Metal kernel performance against naive MLX baselines:

```bash
python3 benchmarks/bench_all.py
```

## Pull request guidelines

1. Fork the repository and create a feature branch from `main`.
2. Add or update unit tests in `tests/` for any new layer, Metal kernel, or C routine, especially finite-difference gradient tests in `tests/test_backward.py`.
3. Keep changes focused and verify that `pytest tests/` passes with zero failures or `NaN`/`Inf` outputs.
4. Open a pull request describing the change and any measured speed or memory impact.
