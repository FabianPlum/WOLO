"""
Figure 2 (Modern Cohesive WOLO Publication Style):
  (A) Cropped input & real/replicAnt augmentation pool
  (B) Four vision backbone families trained under identical individual-disjoint splits
  (C) Interchangeable output heads (continuous log10-Huber, HL-Gauss, 5-class CE)
  (D) Regression loss weighting and HL-Gauss target smoothing curves
"""
import sys
from pathlib import Path

import cv2
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\Users\Legos\dev\WOLO")
sys.path.insert(0, str(ROOT))
from wolo_v2.dataset import ARCHIVE_PATHS
from wolo_v2.wolo_style import C, apply_wolo_rc, draw_bracket, panel_tag, style_legend, style_open_axes

OUT_DIR = ROOT / "SUBMISSION_V2" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fetch_sample_crop():
    df = pd.read_parquet(ROOT / "data_cache" / "master_index.parquet")
    sub = df[(df["dataset"] == "multicamants") & (df["camera"] == "DSLR") & (df["mass_mg"].between(10.0, 22.0))]
    if len(sub) == 0:
        sub = df[df["dataset"] == "multicamants"]
    handles = {k: open(v, "rb") for k, v in ARCHIVE_PATHS.items()}
    best_img, best_score, best_m = None, -1e9, 15.0
    for i in np.linspace(0, len(sub) - 1, min(60, len(sub)), dtype=int):
        row = sub.iloc[int(i)]
        fh = handles[str(row["archive"])]
        fh.seek(int(row["offset"]))
        buf = fh.read(int(row["size"]))
        img = cv2.cvtColor(cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        if gray[:8, :].mean() < 25 or gray[-8:, :].mean() < 25:
            continue
        score = abs(float(gray[38:90, 38:90].mean()) - float(gray.mean())) + 0.3 * float(gray[38:90, 38:90].std())
        if score > best_score:
            best_score, best_img, best_m = score, img, float(row["mass_mg"])
    for h in handles.values():
        h.close()
    return best_img, best_m


def card_box(ax, x, y, w, h, title, sub="", fc=None, ec=None, lw=0.80,
             title_col=None, sub_col=None, title_size=7.0, sub_size=5.8, accent_bar=None):
    fc = fc or C["card_bg"]
    ec = ec or "#B8C4D0"
    title_col = title_col or C["ink"]
    sub_col = sub_col or C["muted"]
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(rect)
    if accent_bar is not None:
        bar = mpatches.FancyBboxPatch(
            (x + 0.06, y + 0.10), 0.12, h - 0.20,
            boxstyle="round,pad=0.0,rounding_size=0.05",
            facecolor=accent_bar, edgecolor="none", zorder=4,
        )
        ax.add_patch(bar)
        tx = x + 0.30
        ha = "left"
    else:
        tx = x + w / 2
        ha = "center"
    if sub:
        ax.text(tx, y + h * 0.64, title, ha=ha, va="center",
                fontsize=title_size, fontweight="bold", color=title_col, zorder=5)
        ax.text(tx, y + h * 0.28, sub, ha=ha, va="center",
                fontsize=sub_size, color=sub_col, linespacing=1.18, zorder=5)
    else:
        ax.text(tx, y + h / 2, title, ha=ha, va="center",
                fontsize=title_size, fontweight="bold", color=title_col, zorder=5)


def arrow_h(ax, x0, x1, y, color=None, lw=0.9):
    ax.annotate(
        "", xy=(x1, y), xytext=(x0, y),
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18",
                        color=color or C["spine"], lw=lw, shrinkA=0, shrinkB=0),
        zorder=4,
    )


def main():
    apply_wolo_rc()
    crop_img, crop_mass = fetch_sample_crop()

    fig = plt.figure(figsize=(8.0, 3.65), facecolor="white")
    gs = gridspec.GridSpec(
        1, 2, figure=fig, width_ratios=[3.35, 1.15],
        wspace=0.14, left=0.014, right=0.985, top=0.915, bottom=0.125,
    )

    panel_tag(fig, 0.012, 0.978, "A")
    panel_tag(fig, 0.172, 0.978, "B")
    panel_tag(fig, 0.515, 0.978, "C")
    panel_tag(fig, 0.728, 0.978, "D")

    # =========================================================================
    # LEFT: Panels A, B, C — Clean Modern Pipeline Schematic
    # =========================================================================
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 16.0)
    ax.set_ylim(0, 6.80)
    ax.axis("off")

    for xd in [3.22, 10.72]:
        ax.plot([xd, xd], [0.15, 6.68], color="#CBD3DC", lw=0.75, ls=(0, (6, 4)), zorder=1)

    # --- SECTION A: Input crop & augmentation pool ---
    ax.text(1.56, 6.40, "Cropped input", ha="center", va="bottom",
            fontsize=7.5, fontweight="bold", color=C["ink"])
    ax.imshow(crop_img, extent=[0.66, 2.46, 4.46, 6.26], zorder=3)
    ax.add_patch(mpatches.Rectangle((0.66, 4.46), 1.80, 1.80, fill=False,
                                    edgecolor=C["spine"], lw=0.80, zorder=4))
    ax.text(1.56, 4.28, "128 × 128 × 3  (or 224²)", ha="center", va="top",
            fontsize=6.3, color=C["ink"])
    ax.text(1.56, 3.84, f"Example: {crop_mass:.1f} mg", ha="center", va="top",
            fontsize=6.0, color=C["muted"])

    card_box(
        ax, 0.16, 1.56, 2.80, 1.62,
        "Real + replicAnt pool",
        sub="standard · photo-gray\nscale-probe (0.5×–2.0×)",
        fc="#EEF4F9", ec="#9EB8D1", lw=0.80, title_size=6.8, sub_size=5.7,
    )
    ax.annotate(
        "", xy=(1.56, 3.55), xytext=(1.56, 3.18),
        arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.16", color=C["spine"], lw=0.85),
    )

    # Distribution bus from input to all 4 backbones
    ax.plot([2.46, 3.55], [5.36, 5.36], color=C["spine"], lw=0.85)
    ax.plot([3.55, 3.55], [1.46, 5.76], color=C["spine"], lw=0.85)

    ax.text(1.56, 0.72, "Reference-free crops\n(no absolute scale bar)",
            ha="center", va="center", fontsize=6.1, color=C["muted"], linespacing=1.25)

    # --- SECTION B: Four Backbone Families ---
    ax.text(6.95, 6.40, "Backbone families (unified training protocol)",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C["ink"])

    tracks = [
        (5.22, "Scratch-CNN (17.1M)",    "3-block VGG + Flatten(32k)→512  ·  GAP control",   C["muted"], False),
        (3.80, "Classic IN-1k CNNs",     "ResNet-18 (11.2M)  ·  EfficientNet-B0 (4.0M)",      C["val"],   False),
        (2.38, "Supervised Modern",      "ConvNeXt-Tiny (IN-22k)  ·  ViT-Small (IN-21k)",     C["real"],  False),
        (0.96, "Self-Supervised DINOv3", "ConvNeXt-T (28M, primary OOD)  ·  ViT-S (21M)", C["accent"], True),
    ]

    for y0, title, sub, bar_col, is_hi in tracks:
        ec = C["accent"] if is_hi else "#B8C4D0"
        fc = C["card_hi"] if is_hi else C["card_bg"]
        tc = C["accent"] if is_hi else C["ink"]
        lw = 1.15 if is_hi else 0.75
        yc = y0 + 0.54
        arrow_h(ax, 3.55, 3.92, yc, color=(C["accent"] if is_hi else C["spine"]), lw=0.85)
        card_box(
            ax, 3.92, y0, 6.08, 1.08, title, sub=sub,
            fc=fc, ec=ec, lw=lw, title_col=tc, title_size=7.4, sub_size=6.3, accent_bar=bar_col,
        )
        ax.plot([10.00, 10.38], [yc, yc], color=(C["accent"] if is_hi else C["spine"]), lw=0.85, zorder=2)

    ax.plot([10.38, 10.38], [1.50, 5.76], color=C["spine"], lw=0.85)
    draw_bracket(ax, 3.92, 10.00, 0.48, height=0.16, orientation="down", lw=0.75)
    ax.text(6.96, 0.20, "Separate networks  ·  identical individual-disjoint splits",
            ha="center", va="top", fontsize=6.5, color=C["muted"])

    # --- SECTION C: Interchangeable Output Heads ---
    ax.text(13.36, 6.40, "Interchangeable heads", ha="center", va="bottom",
            fontsize=7.5, fontweight="bold", color=C["ink"])
    ax.plot([10.38, 11.18], [3.62, 3.62], color=C["spine"], lw=0.85)
    ax.plot([11.18, 11.18], [1.46, 5.46], color=C["spine"], lw=0.85)

    heads = [
        (5.46, 0.50, "1 × 1",  "log10-Huber regression",  "continuous mass [primary]", True),
        (3.56, 1.38, "64 × 1", "HL-Gauss distributional", "64 log-mass bins (σ = 0.75)", False),
        (1.46, 0.72, "5 × 1",  "5-class cross-entropy",   "human-survey parity head", False),
    ]

    for yc, bh, dim_lbl, htitle, hsub, is_hi in heads:
        ec = C["accent"] if is_hi else C["spine"]
        tc = C["accent"] if is_hi else C["ink"]
        fc = C["card_hi"] if is_hi else "#EBF2F8"
        lw = 1.15 if is_hi else 0.75
        arrow_h(ax, 11.18, 11.62, yc, color=ec, lw=0.85)
        bar_w = 0.30
        ax.add_patch(mpatches.FancyBboxPatch(
            (11.62, yc - bh / 2), bar_w, bh,
            boxstyle="round,pad=0.0,rounding_size=0.06",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        ))
        ax.text(11.77, yc - bh / 2 - 0.12, dim_lbl, ha="center", va="top",
                fontsize=6.3, fontweight="bold", color=tc)
        ax.text(12.10, yc + 0.18, htitle, ha="left", va="center",
                fontsize=7.2, fontweight="bold", color=tc)
        ax.text(12.10, yc - 0.21, hsub, ha="left", va="center",
                fontsize=6.3, color=C["muted"])

    draw_bracket(ax, 11.05, 15.80, 0.48, height=0.16, orientation="down", lw=0.75)
    ax.text(13.42, 0.20, "Single-frame  or  track-median",
            ha="center", va="top", fontsize=6.5, color=C["muted"])

    # =========================================================================
    # RIGHT: Panel D — Target & Loss Representations
    # =========================================================================
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1], hspace=0.62)

    ax_d1 = fig.add_subplot(gs_d[0])
    style_open_axes(ax_d1, ygrid=True)
    r = np.linspace(-0.45, 0.45, 300)
    delta = 0.08
    huber = np.where(np.abs(r) <= delta, 0.5 * r**2, delta * (np.abs(r) - 0.5 * delta))
    mse = 0.5 * r**2
    mape_asym = np.abs(10.0**r - 1.0)
    ax_d1.plot(r, huber / huber.max(), color=C["accent"], lw=1.60, label="log10-Huber (δ=0.08)")
    ax_d1.plot(r, mse / mse.max(), color=C["c_navy"], lw=1.25, label="log10-MSE")
    ax_d1.plot(r, mape_asym / mape_asym.max(), color=C["c_teal"], lw=1.20, ls="--", label="MAPE (asymmetric)")
    ax_d1.set_xlim(-0.45, 0.45)
    ax_d1.set_ylim(-0.04, 1.18)
    ax_d1.set_yticks([0.0, 0.5, 1.0])
    ax_d1.set_xlabel("log10 residual [dex]", fontsize=6.9, labelpad=2)
    ax_d1.set_ylabel("Scaled loss", fontsize=6.9)
    ax_d1.set_title("Regression loss weighting", fontsize=7.4, fontweight="bold", pad=4)
    ax_d1.tick_params(labelsize=6.5)
    leg_d1 = ax_d1.legend(loc="upper center", fontsize=5.6, handlelength=1.2,
                          borderpad=0.25, labelspacing=0.16)
    style_legend(leg_d1)

    ax_d2 = fig.add_subplot(gs_d[1])
    style_open_axes(ax_d2, ygrid=True)
    bins_x = np.arange(64)
    center_bin = 32.0
    for sig, col, lbl in [
        (0.5,  C["c_navy"],   "σ = 0.5"),
        (0.75, C["c_teal"],   "σ = 0.75"),
        (2.0,  C["c_violet"], "σ = 2.0"),
        (4.0,  C["c_coral"],  "σ = 4.0"),
    ]:
        y_g = np.exp(-0.5 * ((bins_x - center_bin) / sig) ** 2)
        ax_d2.plot(bins_x, y_g / y_g.max(), color=col, lw=1.25, label=lbl)
    ax_d2.set_xlim(18, 46)
    ax_d2.set_ylim(-0.05, 1.44)
    ax_d2.set_yticks([0.0, 0.5, 1.0])
    ax_d2.set_xticks([20, 26, 32, 38, 44])
    ax_d2.set_xlabel("log-mass bin index (64 bins)", fontsize=6.9, labelpad=2)
    ax_d2.set_ylabel("Target weight", fontsize=6.9)
    ax_d2.set_title("HL-Gauss target smoothing", fontsize=7.4, fontweight="bold", pad=4)
    ax_d2.tick_params(labelsize=6.5)
    leg_d2 = ax_d2.legend(loc="upper center", ncol=2, fontsize=5.6, handlelength=1.1,
                          columnspacing=0.8, borderpad=0.22, labelspacing=0.14)
    style_legend(leg_d2)

    for ext in ("png", "pdf"):
        outp = OUT_DIR / f"Fig2_Architecture_Pipeline.{ext}"
        fig.savefig(outp, dpi=350, facecolor="white")
        print("Saved:", outp)
    plt.close(fig)


if __name__ == "__main__":
    main()
