"""Generate publication-grade PDF and PNG figures from paper/results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
DATA = json.loads((BASE / "results.json").read_text(encoding="utf-8"))
FIG_DIR = BASE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.dpi": 220,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_both(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight")
    plt.close(fig)


def make_fig1():
    """Fig 1: Cross-framework BSplineKAN latency + Fused WavKAN memory/speed ablation."""
    e1 = DATA["exp1"]
    e2 = DATA["exp2"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Left: Cross-framework latency
    keys = ["pytorch_mps", "pytorch_cpu", "naive_mlx", "mlx_kans_metal", "mlx_mlp_ref"]
    labels = ["PyTorch\nMPS", "PyTorch\nCPU", "Naive MLX\n(mlx-kan)", "mlx-KANs\n(Metal)", "MLX MLP\n(ref)"]
    fwd = [e1[k]["fwd_ms"] for k in keys]
    fb = [e1[k]["fb_ms"] for k in keys]

    x = np.arange(len(keys))
    w = 0.36
    b1 = ax1.bar(x - w / 2, fwd, width=w, color="#1F4E79", label="Forward")
    b2 = ax1.bar(x + w / 2, fb, width=w, color="#2E7D32", label="Forward + Backward")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Latency, ms (lower is better)")
    ax1.set_title("(a) BSplineKAN vs. Frameworks (B=128, D=256, fp32)")
    ax1.set_ylim(0, 6.2)
    ax1.grid(True, axis="y", ls=":", alpha=0.5)
    ax1.legend(loc="upper right", frameon=True)

    # Right: WavKAN peak memory (log scale)
    m_labels = ["Forward\nPeak Mem", "Fwd+Bwd\nPeak Mem"]
    naive_mem = [e2["naive"]["fwd_peak_mb"], e2["naive"]["fb_peak_mb"]]
    fused_mem = [e2["fused_metal"]["fwd_peak_mb"], e2["fused_metal"]["fb_peak_mb"]]
    xm = np.arange(2)
    bm1 = ax2.bar(xm - w / 2, naive_mem, width=w, color="#B71C1C", alpha=0.85, label="Naive MLX (3D tensor)")
    bm2 = ax2.bar(xm + w / 2, fused_mem, width=w, color="#1565C0", label="Fused Metal Kernel")
    ax2.set_yscale("log")
    for bars in (bm1, bm2):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{h:.1f} MB", (bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(m_labels)
    ax2.set_ylabel("Peak Memory, MB (log scale)")
    ax2.set_title("(b) WavKAN Kernel Fusion Memory Impact")
    ax2.set_ylim(1.0, 1200)
    ax2.grid(True, axis="y", which="both", ls=":", alpha=0.45)
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    save_both(fig, "fig1_cross_framework")


def make_fig2():
    """Fig 2: CPU/Accelerate AMX vs. Metal GPU across batch size B and width D."""
    e3 = DATA["exp3"]
    batches = e3["batches"]
    widths = e3["widths"]
    colors = {64: "#2E7D32", 128: "#1F4E79", 256: "#E65100"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.7))

    for D in widths:
        d_str = str(D)
        metal = [e3["grid"][d_str][str(b)]["metal_ms"] for b in batches]
        amx = [e3["grid"][d_str][str(b)]["amx_ms"] for b in batches]
        # Skip cold-start spike at D=64, B=1 in line plot visual clarity or plot all faithfully
        ax1.plot(batches, metal, "o--", color=colors[D], lw=1.4, alpha=0.75, label=f"Metal GPU (D={D})")
        ax1.plot(batches, amx, "s-", color=colors[D], lw=1.8, label=f"CPU/AMX (D={D})")

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(batches)
    ax1.set_xticklabels([str(b) for b in batches])
    ax1.set_xlabel("Batch size B")
    ax1.set_ylabel("Forward latency, ms (log scale)")
    ax1.set_title("(a) Forward Latency: Metal GPU vs. CPU/AMX")
    ax1.grid(True, which="both", ls=":", alpha=0.45)
    ax1.legend(ncol=2, fontsize=7.5, loc="lower right")

    # Right: Speedup ratio (Metal / AMX) for B >= 2 (plus B=1 for D=128, 256)
    for D in widths:
        d_str = str(D)
        bs_plot = batches[1:] if D == 64 else batches
        spds = [e3["grid"][d_str][str(b)]["speedup"] for b in bs_plot]
        ax2.plot(bs_plot, spds, "o-", color=colors[D], lw=1.8, label=f"D = {D}")

    ax2.axhline(1.0, color="#B71C1C", ls="--", lw=1.1, label="Parity (1.0x)")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(batches)
    ax2.set_xticklabels([str(b) for b in batches])
    ax2.set_xlabel("Batch size B")
    ax2.set_ylabel("CPU/AMX speedup over Metal GPU (x)")
    ax2.set_title("(b) CPU/AMX Speedup Across Widths")
    ax2.set_ylim(0, 17.5)
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    save_both(fig, "fig2_amx_crossover")


def make_fig3():
    """Fig 3: BakedLUT accuracy and latency trade-off across table size L."""
    e4 = DATA["exp4"]
    rows = e4["rows"]
    Ls = [32, 64, 128, 256, 512]

    def series(interp, dtype, key):
        return [r[key] for L in Ls for r in rows if r["L"] == L and r["interp"] == interp and r["dtype"] == dtype]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.6))

    ax1.plot(Ls, series("linear", "fp32", "rmse"), "o-", color="#1F4E79", lw=1.8, label="Linear (fp32)")
    ax1.plot(Ls, series("linear", "fp16", "rmse"), "s--", color="#1565C0", lw=1.4, label="Linear (fp16)")
    ax1.plot(Ls, series("cubic", "fp32", "rmse"), "^-", color="#E65100", lw=1.8, label="Cubic Catmull-Rom (fp32)")
    ax1.plot(Ls, series("cubic", "fp16", "rmse"), "v--", color="#F57C00", lw=1.4, label="Cubic Catmull-Rom (fp16)")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(Ls)
    ax1.set_xticklabels([str(l) for l in Ls])
    ax1.set_xlabel("LUT entries per edge (L)")
    ax1.set_ylabel("Approximation RMSE (log scale)")
    ax1.set_title("(a) BakedLUT Approximation Error vs. Table Size")
    ax1.grid(True, which="both", ls=":", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=8.0)

    ax2.plot(Ls, series("linear", "fp32", "latency_ms"), "o-", color="#1F4E79", lw=1.8, label="Linear (fp32)")
    ax2.plot(Ls, series("linear", "fp16", "latency_ms"), "s--", color="#2E7D32", lw=1.8, label="Linear (fp16)")
    ax2.plot(Ls, series("cubic", "fp32", "latency_ms"), "^-", color="#E65100", lw=1.8, label="Cubic (fp32)")
    ax2.plot(Ls, series("cubic", "fp16", "latency_ms"), "v--", color="#6A1B9A", lw=1.8, label="Cubic (fp16)")
    ax2.axhline(e4["exact_bspline_ms"], color="#B71C1C", ls=":", lw=1.3, label=f"Exact Metal B-Spline ({e4['exact_bspline_ms']:.2f} ms)")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(Ls)
    ax2.set_xticklabels([str(l) for l in Ls])
    ax2.set_xlabel("LUT entries per edge (L)")
    ax2.set_ylabel("Forward latency, ms (B=128, D=256)")
    ax2.set_title("(b) BakedLUT Inference Latency vs. Precision")
    ax2.set_ylim(0.5, 2.55)
    ax2.grid(True, ls=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=7.6)

    fig.tight_layout()
    save_both(fig, "fig3_lut_ablation")


def make_fig4():
    """Fig 4: Feynman scientific approximation test RMSE across architectures."""
    e5 = DATA["exp5"]
    ds_keys = ["sin_quad", "rel_vel", "wave_interf"]
    ds_labels = [
        "sin(pi*x1) + 0.5*x2^2\n(2D KAN benchmark)",
        "Feynman I.15.3x\n(u+v)/(1+uv)",
        "Feynman I.29.16\nWave interference (3D)",
    ]
    models = [
        ("BSplineKAN_ext", "BSplineKAN (extend_grid)", "#1F4E79"),
        ("FastKAN", "FastKAN (RBF)", "#2E7D32"),
        ("ChebyKAN", "ChebyKAN (deg=6)", "#E65100"),
        ("MLP", "MLP (SiLU, ~3x params)", "#757575"),
    ]

    x = np.arange(len(ds_keys))
    w = 0.19
    fig, ax = plt.subplots(figsize=(9.2, 3.7))

    for idx, (mkey, mlabel, color) in enumerate(models):
        vals = [e5[d][mkey]["test_rmse"] for d in ds_keys]
        offset = (idx - 1.5) * w
        bars = ax.bar(x + offset, vals, width=w, color=color, label=mlabel)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.4f}", (bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.2, rotation=20)

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels)
    ax.set_ylabel("Test RMSE (log scale, lower is better)")
    ax.set_title("Scientific Function Approximation on Apple M1 (300 AdamW steps)")
    ax.set_ylim(0.001, 0.25)
    ax.grid(True, axis="y", which="both", ls=":", alpha=0.45)
    ax.legend(loc="upper left", ncol=2, fontsize=8.2)

    fig.tight_layout()
    save_both(fig, "fig4_feynman")


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Generated all 4 PDF+PNG figures in", FIG_DIR)


if __name__ == "__main__":
    main()
