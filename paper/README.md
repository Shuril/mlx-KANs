# mlx-KANs arXiv paper

The arXiv paper is written in LaTeX. You'll find the `.tex` file (using the standard `article` document class) and the corresponding `.bib` file for the references in `mlx_kans_arxiv.tex` and `references.bib`. The plots shown in the paper (as both PDF and PNG files) are in `figures/`.

All the numbers reported in the paper were obtained on an Apple M1 running macOS 26.3.1, Python 3.12.6, PyTorch 2.15.0, and `mlx-KANs` version 0.1.1, and saved in `results.json`. To reproduce the five experiments and regenerate the plots in `figures/`, run:

```bash
python3 paper/run_experiments.py
python3 paper/make_figures.py
```

If you happen to be running `run_experiments.py` on an M3 or M4 (or Pro/Max) Mac, you can append another device column directly to the results in Table 1 / Figure 1 before submitting.

## Compile to PDF

To generate the PDF of the paper you can upload the `paper/` folder (`mlx_kans_arxiv.tex`, `references.bib`, and the PDF files in `figures/`) to [Overleaf](https://www.overleaf.com/), or, if you have a LaTeX distribution (TeX Live or MacTeX) installed, run:

```bash
cd paper
pdflatex mlx_kans_arxiv.tex
bibtex mlx_kans_arxiv
pdflatex mlx_kans_arxiv.tex
pdflatex mlx_kans_arxiv.tex
```
