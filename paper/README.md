# mlx-KANs arXiv Paper Package

Standalone LaTeX manuscript, bibliography, figures, and reproducible experiment scripts (kept completely separate from `project_docs/`).

## Files

- `mlx_kans_arxiv.tex`: arXiv LaTeX manuscript (`article` class, standard packages only).
- `references.bib`: BibTeX bibliography.
- `run_experiments.py`: runs all 5 benchmarks/ablations and writes `results.json`.
- `make_figures.py`: generates vector PDF and PNG figures in `figures/` from `results.json`.
- `results.json`: raw measured numbers collected on Apple M1 (macOS 26.3.1, Python 3.12.6, PyTorch 2.15.0, `mlx-KANs` 0.1.1).

## Reproduce experiments and figures

```bash
python3 paper/run_experiments.py
python3 paper/make_figures.py
```

If you run `run_experiments.py` on an M3/M4 or Pro/Max Mac, you can add a second-device column directly to Table 1 / Figure 1 before submitting.

## Compile to PDF

Upload the `paper/` folder (`mlx_kans_arxiv.tex`, `references.bib`, and `figures/*.pdf`) to [Overleaf](https://www.overleaf.com/), or compile locally if TeX Live / MacTeX is installed:

```bash
cd paper
pdflatex mlx_kans_arxiv.tex
bibtex mlx_kans_arxiv
pdflatex mlx_kans_arxiv.tex
pdflatex mlx_kans_arxiv.tex
```
