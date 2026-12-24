"""
Generate Publication-Quality Architectural Evolution & WOLO 2.0 Pipeline Schematic (Final Visual QA Polish).
Sized at 9.6 x 5.8 in so body fonts print at >= 6.2-7.2 pt at 180 mm journal double-column width.
"""
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\Users\Legos\dev\WOLO")
OUT_DIR = ROOT / "SUBMISSION_V2" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def box(ax, x, y, w, h, title, body="", fc="#F7F9FC", ec="#2B4C7E", lw=1.15,
        title_col="#111111", title_sz=8.2, body_sz=7.4, rad=0.12, left_body=False):
    p = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.04,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(p)
    if body:
        if left_body:
            ax.text(x + 0.16, y + h - 0.18, title, ha="left", va="top",
                    fontsize=title_sz, fontweight="bold", color=title_col)
            ax.text(x + 0.16, y + h - 0.50, body, ha="left", va="top",
                    fontsize=body_sz, color="#222222", linespacing=1.30)
        else:
            ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
                    fontsize=title_sz, fontweight="bold", color=title_col)
            ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                    fontsize=body_sz, color="#222222", linespacing=1.22)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_sz, fontweight="bold", color=title_col, linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, col="#444444", lw=1.35):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, shrinkA=2, shrinkB=2),
    )


def main():
    fig, ax = plt.subplots(figsize=(9.8, 5.85))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9.55)
    ax.axis("off")

    # Panel A header
    ax.text(0.15, 9.28, "A", fontsize=13.5, fontweight="bold", va="center")
    ax.text(0.55, 9.28, "Architectural & Training Overhaul: WOLO 1.0 to WOLO 2.0",
            fontsize=10.2, fontweight="bold", va="center", color="#1A1A1A")

    # --- TOP STRIP: Legacy WOLO 1.0 ---
    bg1 = mpatches.FancyBboxPatch((0.2, 7.05), 15.6, 1.90, boxstyle="round,pad=0.04,rounding_size=0.16",
                                  facecolor="#FFF6F2", edgecolor="#D55E00", linewidth=1.1, linestyle="--")
    ax.add_patch(bg1)
    ax.text(0.45, 8.70, "Legacy WOLO 1.0 (Scratch VGG-style CNN, 17.07M params)",
            fontsize=8.4, fontweight="bold", color="#A84300", va="center")

    box(ax, 0.45, 7.26, 2.55, 1.15, "128×128 RGB Crop", "Temporal 80/20 split\n(100% ant ID leakage)", fc="white", ec="#D55E00", title_sz=7.9, body_sz=7.1)
    arrow(ax, 3.05, 7.83, 3.43, 7.83, "#A84300")
    box(ax, 3.48, 7.26, 2.85, 1.15, "3× [(Conv–BN)×2–Pool]", "32 → 64 → 128 ch\n(0.29M params; 1.7%)", fc="white", ec="#D55E00", title_sz=7.7, body_sz=7.1)
    arrow(ax, 6.38, 7.83, 6.76, 7.83, "#A84300")
    box(ax, 6.81, 7.26, 3.40, 1.15, "Flatten (32,768) → Dense", "16.78M params (98.3%)\nPosition-sensitive head", fc="#FFE4D6", ec="#D55E00", lw=1.35, title_sz=7.9, body_sz=7.1)
    arrow(ax, 10.26, 7.83, 10.64, 7.83, "#A84300")
    box(ax, 10.69, 7.26, 4.86, 1.15, "Discrete Argmax or Linear MSE", "Cross-entropy bins vs. linear MSE\nLegacy bug: double 1/255 scaling", fc="white", ec="#D55E00", title_sz=7.9, body_sz=7.1)

    # --- MIDDLE STRIP: WOLO 2.0 Pipeline ---
    bg2 = mpatches.FancyBboxPatch((0.2, 3.25), 15.6, 3.45, boxstyle="round,pad=0.04,rounding_size=0.16",
                                  facecolor="#F2F8FC", edgecolor="#0072B2", linewidth=1.3)
    ax.add_patch(bg2)
    ax.text(0.45, 6.45, "WOLO 2.0 (Zero-Leakage Protocol, Corrected Normalization, 2×2 Architecture × Pretraining)",
            fontsize=8.4, fontweight="bold", color="#005282", va="center")

    box(ax, 0.45, 3.48, 2.75, 2.66, "128×128 Input &\nAugmentation",
        "ID & LOEO 5-Fold\n60/20/20 ant-disjoint\nH/V flip, 360° rot.\nWB/gamma, grayscale\nIso. scale + replicAnt",
        fc="white", ec="#0072B2", title_sz=8.0, body_sz=7.1)
    arrow(ax, 3.25, 4.81, 3.63, 4.81, "#005282")

    bg_bb = mpatches.FancyBboxPatch((3.68, 3.48), 6.24, 2.66, boxstyle="round,pad=0.04,rounding_size=0.12",
                                    facecolor="white", edgecolor="#0072B2", linewidth=1.15)
    ax.add_patch(bg_bb)
    ax.text(6.80, 5.91, "Backbone Comparison (Model-Specific Norm)",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color="#005282")

    box(ax, 3.86, 4.71, 2.84, 0.94, "Scratch Baselines", "WoloCNN (17.1M)\nWoloCNN-GAP (0.32M)", fc="#F4F6F8", ec="#6C7A89", lw=0.95, title_sz=7.6, body_sz=7.0, rad=0.08)
    box(ax, 6.90, 4.71, 2.84, 0.94, "Classic CNNs (IN-1k)", "ResNet-18 (11.2M)\nEfficientNet-B0 (4.0M)", fc="#EEF6F2", ec="#009E73", lw=0.95, title_sz=7.6, body_sz=7.0, rad=0.08)
    box(ax, 3.86, 3.63, 2.84, 0.94, "Modern CNN (27.8M)", "ConvNeXt-Tiny:\nIN-22k vs. DINOv3", fc="#E8F3FA", ec="#0072B2", lw=1.15, title_sz=7.6, body_sz=7.0, rad=0.08)
    box(ax, 6.90, 3.63, 2.84, 0.94, "Vision Transformer", "ViT-Small (21.6M):\nIN-21k vs. DINOv3", fc="#F5EEF8", ec="#884EA0", lw=1.15, title_sz=7.6, body_sz=7.0, rad=0.08)

    arrow(ax, 9.97, 4.81, 10.35, 4.81, "#005282")

    bg_obj = mpatches.FancyBboxPatch((10.40, 3.48), 5.15, 2.66, boxstyle="round,pad=0.04,rounding_size=0.12",
                                     facecolor="white", edgecolor="#009E73", linewidth=1.15)
    ax.add_patch(bg_obj)
    ax.text(12.98, 5.91, "Log-Mass Regression Objectives",
            ha="center", va="center", fontsize=8.0, fontweight="bold", color="#006B4E")

    box(ax, 10.58, 4.71, 2.30, 0.94, "Log-Huber / MSE", r"Direct $z = \log_{10}(m)$" + "\nEqual relative weight", fc="#EBF7F2", ec="#009E73", lw=1.0, title_sz=7.4, body_sz=6.9, rad=0.08)
    box(ax, 13.07, 4.71, 2.30, 0.94, "HL-Gauss (K = 64)", r"Smooth $\log_{10}(m)$ bins" + "\n" + r"$\mathbb{E}[z]=\sum p_k c_k$", fc="#EBF7F2", ec="#009E73", lw=1.0, title_sz=7.4, body_sz=6.9, rad=0.08)
    box(ax, 10.58, 3.63, 4.79, 0.94, "Controls & Human-Parity Head",
        "Linear-MSE · MAPE (bias controls)\n5-Class CE (matched human single-frame task)",
        fc="#F8F9FA", ec="#7F8C8D", lw=0.95, title_sz=7.5, body_sz=6.9, rad=0.08)

    # --- BOTTOM STRIP: Panel B (compact height, larger readable body text) ---
    ax.text(0.15, 2.86, "B", fontsize=13.5, fontweight="bold", va="center")
    ax.text(0.55, 2.86, "Evaluation Suite & Mechanistic Scale-Response Probe",
            fontsize=10.2, fontweight="bold", va="center", color="#1A1A1A")

    box(ax, 0.20, 0.22, 4.95, 2.30, "1. Relative-Error Metrics",
        "• Primary: ant-median $\\log_{10}$-MAE\n"
        "  (GMFE = $10^{\\mathrm{MAE}}$, error factor)\n"
        "• Secondary: MAPE, MedAPE, $R^2$, ICC\n"
        "• 3-cam sync MAD & error vs. $k$ frames\n"
        "• 95% CIs: 10k ant-cluster resamples",
        fc="#FAFBFD", ec="#2B4C7E", lw=1.1, title_sz=8.2, body_sz=7.3, left_body=True)

    box(ax, 5.42, 0.22, 5.10, 2.30, "2. Isotropic Scale-Response Probe",
        "• Rescale crops $s \\in [0.60\\times, 1.60\\times]$\n"
        "• Slope $\\beta = \\mathrm{d}(\\log_{10}\\hat{m})\\,/\\,\\mathrm{d}(\\log_{10} s)$:\n"
        "  – $\\beta \\approx 3.0$: isometric size ruler ($m\\!\\propto\\!L^3$)\n"
        "  – $\\beta \\approx 0.0$: scale-invariant shape\n"
        "• Separates allometry from pixel size",
        fc="#FFFBF0", ec="#D68910", lw=1.2, title_sz=8.2, body_sz=7.3, left_body=True)

    box(ax, 10.78, 0.22, 5.02, 2.30, "3. OOD & Human Benchmarks",
        "• Test-B: 153 foraging ants (30.5k frames)\n"
        "  + colony mass-distribution recovery\n"
        "• Test-A: 140 mono Petri-dish bouts\n"
        "  (compound illumination & range shift)\n"
        "• Humans ($n=14$): single-frame parity",
        fc="#F4FAF7", ec="#009E73", lw=1.1, title_sz=8.2, body_sz=7.3, left_body=True)

    plt.subplots_adjust(left=0.01, right=0.99, top=0.985, bottom=0.015)
    fig.savefig(OUT_DIR / "Fig2_Architecture_Pipeline.png", dpi=300)
    fig.savefig(OUT_DIR / "Fig2_Architecture_Pipeline.pdf")
    plt.close(fig)
    print("Saved FINAL Fig2_Architecture_Pipeline.{png,pdf} cleanly!")


if __name__ == "__main__":
    main()
