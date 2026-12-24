"""
Generate Publication-Quality Figure 1 (Final Visual QA Polish):
  (A) Exact 128x128 network input crop gallery across 5 mass classes & all 5 datasets
  (B) Body-mass distributions on log10 scale across datasets (exact bin edge at 25.3 mg)
  (C) Zero-leakage evaluation protocols (Legacy 80/20 Temporal vs ID-5Fold, LOEO-5Fold, LMO)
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

OUT_DIR = ROOT / "SUBMISSION_V2" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_crop(row, handles):
    fh = handles[str(row["archive"])]
    fh.seek(int(row["offset"]))
    buf = fh.read(int(row["size"]))
    img_bgr = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def pick_representative_crop(sub_df, target_mass, handles, bg_pref=None, seed=42):
    if len(sub_df) == 0:
        return None, None
    cand = sub_df
    if bg_pref is not None and "background" in cand.columns:
        sub_bg = cand[cand["background"] == bg_pref]
        if len(sub_bg) > 0:
            cand = sub_bg
    ants = cand.groupby("ant_id", observed=True)["mass_mg"].first()
    best_ant = (np.abs(np.log10(ants) - np.log10(target_mass))).idxmin()
    ant_rows = cand[cand["ant_id"] == best_ant]
    if "camera" in ant_rows.columns and (ant_rows["camera"] == "DSLR").any():
        ant_rows = ant_rows[ant_rows["camera"] == "DSLR"]

    rng = np.random.default_rng(seed)
    idxs = rng.choice(len(ant_rows), size=min(100, len(ant_rows)), replace=False)
    best_img, best_score, best_m = None, -1e9, float(ant_rows["mass_mg"].iloc[0])

    for i in idxs:
        row = ant_rows.iloc[int(i)]
        img = load_crop(row, handles)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)

        # Strictly reject any black padding bars along any 10px edge strip (row or column mean < 20)
        if (
            gray[:10, :].mean(axis=1).min() < 20.0
            or gray[-10:, :].mean(axis=1).min() < 20.0
            or gray[:, :10].mean(axis=0).min() < 20.0
            or gray[:, -10:].mean(axis=0).min() < 20.0
        ):
            continue

        # Reject very dark frames
        if float(gray.mean()) < 55.0:
            continue

        # Favor clear centered subject with quiet, uncluttered outer frame (avoids photobombing neighbors!)
        center = gray[38:90, 38:90]
        outer_mask = np.ones_like(gray, dtype=bool)
        outer_mask[28:100, 28:100] = False
        outer = gray[outer_mask]
        c_contrast = abs(float(center.mean()) - float(outer.mean())) + 0.7 * float(center.std())
        outer_clutter = float(outer.std())
        sharpness = min(float(cv2.Laplacian(center, cv2.CV_32F).var()), 1200.0) * 0.03
        score = c_contrast + sharpness - 0.75 * outer_clutter
        if score > best_score:
            best_score = score
            best_img = img
            best_m = float(row["mass_mg"])

    if best_img is None:
        row = ant_rows.iloc[0]
        best_img = load_crop(row, handles)
        best_m = float(row["mass_mg"])
    return best_img, best_m


def main():
    df = pd.read_parquet(ROOT / "data_cache" / "master_index.parquet")
    handles = {k: open(v, "rb") for k, v in ARCHIVE_PATHS.items()}

    targets = [1.1, 3.0, 6.8, 15.5, 40.0]
    col_titles = [
        "Class 1 (Minims)\n0.4–2.0 mg",
        "Class 2 (Small)\n2.0–4.6 mg",
        "Class 3 (Media)\n4.6–10.4 mg",
        "Class 4 (Large)\n10.4–23.6 mg",
        "Class 5 (Majors)\n23.6–58.8 mg",
    ]
    mca_bgs = ["plain", "plain-fragments", "dry-soil", "dry-leaves", "brown-forest"]
    mca_bg_short = ["plain", "fragments", "dry-soil", "dry-leaves", "forest"]

    row_specs = [
        ("MultiCamAnts\n(Real Train,\n5 substrates)", df[df["dataset"] == "multicamants"], mca_bgs),
        ("replicAnt\nSimple\n(Synthetic)", df[df["dataset"] == "synth_simple"], [None]*5),
        ("replicAnt\nStandard\n(Synth Clutter)", df[df["dataset"] == "synth_standard"], [None]*5),
        ("Test-B (OOD)\nForaging Trail\n(153 ants)", df[df["dataset"] == "test_b"], [None]*5),
        ("Test-A (OOD)\nMono Dish\n(140 bouts)", df[df["dataset"] == "test_a"], [None]*5),
    ]

    fig = plt.figure(figsize=(10.2, 10.6))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.75, 1.0], hspace=0.23)

    # --- PANEL A: 5x5 Crop Gallery ---
    gs_a = gridspec.GridSpecFromSubplotSpec(5, 5, subplot_spec=outer[0], wspace=0.05, hspace=0.06)
    for r, (rlabel, rdf, bgs) in enumerate(row_specs):
        for c, tm in enumerate(targets):
            ax = fig.add_subplot(gs_a[r, c])
            ax.set_box_aspect(1)
            ax.set_xticks([])
            ax.set_yticks([])
            img, mass = pick_representative_crop(rdf, tm, handles, bg_pref=bgs[c], seed=211 + r*23 + c*7)
            ax.imshow(img)
            for sp in ax.spines.values():
                sp.set_edgecolor("#333333")
                sp.set_linewidth(0.75)
            mass_txt = f"{mass:.1f} mg (max)" if (r == 4 and c == 4) else f"{mass:.1f} mg"
            ax.text(
                0.04, 0.04, mass_txt, transform=ax.transAxes,
                fontsize=6.8, color="white", fontweight="bold", ha="left", va="bottom",
                bbox=dict(boxstyle="round,pad=0.20", facecolor=(0, 0, 0, 0.72), edgecolor="none"),
            )
            if r == 0:
                ax.text(
                    0.04, 0.96, mca_bg_short[c], transform=ax.transAxes,
                    fontsize=6.4, color="#FFF7E0", ha="left", va="top",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor=(0, 0, 0, 0.62), edgecolor="none"),
                )
            if r == 0:
                ax.set_title(col_titles[c], fontsize=8.3, pad=5)
            if c == 0:
                ax.set_ylabel(rlabel, fontsize=7.9, fontweight="bold", rotation=0, ha="right", va="center", labelpad=8)

    fig.text(0.018, 0.968, "A", fontsize=13.5, fontweight="bold")

    # --- BOTTOM ROW: Panel B & Panel C ---
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.10, 1.0], wspace=0.26)

    # Panel B: Mass distributions
    ax_b = fig.add_subplot(gs_bot[0])
    mca_ants = df[df["dataset"] == "multicamants"].groupby("ant_id", observed=True)["mass_mg"].first().to_numpy()
    tb_ants = df[df["dataset"] == "test_b"].groupby("ant_id", observed=True)["mass_mg"].first().to_numpy()
    ta_ants = df[df["dataset"] == "test_a"].groupby("ant_id", observed=True)["mass_mg"].first().to_numpy()
    sy_mass = df[df["dataset"] == "synth_simple"]["mass_mg"].sample(50000, random_state=0).to_numpy()

    cut_log = np.log10(25.3)
    bins_left = np.linspace(np.log10(0.18), cut_log, 22)
    bins_right = np.linspace(cut_log, np.log10(66.0), 6)[1:]
    bins = np.concatenate([bins_left, bins_right])

    colors = {"mca": "#0072B2", "tb": "#E69F00", "ta": "#CC79A7", "sy": "#009E73"}
    ax_b.hist(np.log10(mca_ants), bins=bins, density=True, alpha=0.30, color=colors["mca"], edgecolor=colors["mca"], linewidth=1.1, label=f"MultiCamAnts (n = {len(mca_ants)} ants)")
    ax_b.hist(np.log10(tb_ants), bins=bins, density=True, histtype="step", linewidth=2.0, color=colors["tb"], label=f"Test-B Foraging Trail (n = {len(tb_ants)} ants)")
    ax_b.hist(np.log10(ta_ants), bins=bins, density=True, histtype="step", linewidth=1.8, linestyle="--", color=colors["ta"], label=f"Test-A Mono Dish (n = {len(ta_ants)} bouts)")
    ax_b.hist(np.log10(sy_mass), bins=bins, density=True, histtype="step", linewidth=1.4, linestyle=":", color=colors["sy"], label="replicAnt Synthetic (1.63M frames)")

    edges_mg = [0.4, 2.0, 4.6, 10.4, 23.6, 58.8]
    for e in edges_mg[1:-1]:
        ax_b.axvline(np.log10(e), color="#999999", linestyle=":", linewidth=0.85, alpha=0.75, zorder=1)
    ax_b.axvline(cut_log, color="#CC79A7", linestyle="-", linewidth=1.0, alpha=0.7, zorder=1)
    ax_b.axvspan(cut_log, np.log10(68.0), color="#CC79A7", alpha=0.08, zorder=0)

    ylim_top = ax_b.get_ylim()[1] * 1.18
    ax_b.set_ylim(0, ylim_top)
    ax_b.text(np.log10(41.5), ylim_top * 0.62, "Absent in\nTest-A\n(>25.3 mg)", ha="center", va="center", fontsize=7.0, color="#8E3B6B", style="italic")

    ticks_mg = [0.2, 0.5, 1, 2, 5, 10, 20, 50]
    ax_b.set_xticks([np.log10(t) for t in ticks_mg])
    ax_b.set_xticklabels([str(t) for t in ticks_mg])
    ax_b.set_xlim(np.log10(0.17), np.log10(68.0))
    ax_b.set_xlabel("Ground-truth body mass (mg, log$_{10}$ scale)")
    ax_b.set_ylabel("Probability density")
    ax_b.set_title("Body-Mass Coverage Across Datasets", pad=8)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    leg = ax_b.legend(frameon=True, facecolor="white", framealpha=0.96, edgecolor="#DDDDDD", loc="upper left", fontsize=6.9)
    leg.set_zorder(10)

    # Panel C: Evaluation Protocols (short clean title, zero collision with panel letter!)
    ax_c = fig.add_subplot(gs_bot[1])
    ax_c.set_xlim(-0.25, 10.25)
    ax_c.set_ylim(-0.2, 10.3)
    ax_c.axis("off")
    ax_c.set_title("Evaluation Protocols (MultiCamAnts)", pad=8)

    # Consistent figure-level panel letters B and C
    fig.text(0.018, 0.375, "B", fontsize=13.5, fontweight="bold")
    fig.text(0.542, 0.375, "C", fontsize=13.5, fontweight="bold")

    protocols = [
        ("Legacy Temporal Split (100% ID Leakage)", 8.0, [
            (0.0, 7.8, "#D55E00", "white", "First 80% frames (99 ants)"),
            (8.0, 2.0, "#F5B796", "#222222", "Last 20%"),
        ], "Same 99 ants in train & val (1 ant excluded); rewards memorization"),
        ("WOLO 2.0: ID-5Fold (Zero ID Overlap, n = 100)", 5.4, [
            (0.0, 5.8, "#0072B2", "white", "60 Train ants"),
            (6.0, 1.9, "#56B4E9", "#111111", "20 Val"),
            (8.1, 1.9, "#009E73", "white", "20 Test"),
        ], "Latin-square rotated across 5 folds; each ant tested unseen once"),
        ("WOLO 2.0: LOEO-5Fold (Unseen Substrate, n = 100)", 2.8, [
            (0.0, 5.8, "#0072B2", "white", "60 Train (4 bgs)"),
            (6.0, 1.9, "#56B4E9", "#111111", "20 Val"),
            (8.1, 1.9, "#E69F00", "#111111", "20 Held bg"),
        ], "Matched 60/20/20 size; held-out substrate absent from train & val"),
        ("WOLO 2.0: LMO Interpolation (Held-Out Masses, n = 100)", 0.2, [
            (0.0, 6.2, "#0072B2", "white", "64 Train (16 cls)"),
            (6.4, 1.5, "#56B4E9", "#111111", "16 Val"),
            (8.1, 1.9, "#CC79A7", "white", "20 Test"),
        ], "4 interior classes (3, 7, 11, 15) removed from real & synth train"),
    ]

    for title, y, bars, note in protocols:
        ax_c.text(0.0, y + 1.50, title, fontsize=7.5, fontweight="bold", color="#1A1A1A", va="bottom")
        for x0, w, col, tcol, lbl in bars:
            rect = mpatches.FancyBboxPatch(
                (x0, y + 0.55), w, 0.82,
                boxstyle="round,pad=0.04,rounding_size=0.14",
                facecolor=col, edgecolor="white", linewidth=0.9,
            )
            ax_c.add_patch(rect)
            ax_c.text(x0 + w / 2, y + 0.96, lbl, ha="center", va="center", fontsize=6.5, color=tcol, fontweight="bold")
        ax_c.text(0.0, y + 0.36, note, fontsize=6.4, color="#555555", ha="left", va="top", style="italic")

    for fh in handles.values():
        fh.close()

    plt.subplots_adjust(left=0.145, right=0.975, top=0.945, bottom=0.055)
    fig.savefig(OUT_DIR / "Fig1_Datasets_Protocol.png", dpi=300)
    fig.savefig(OUT_DIR / "Fig1_Datasets_Protocol.pdf")
    plt.close(fig)
    print("Saved FINAL Fig1_Datasets_Protocol.{png,pdf} cleanly!")


if __name__ == "__main__":
    main()
