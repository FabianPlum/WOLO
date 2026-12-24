"""
Figure 1 (Modern Cohesive WOLO Publication Style):
  (A) Cropped sample gallery (4 datasets x 5 mass classes)
  (B) Linear and log-scaled body-mass distributions across all datasets
  (C) Individual-disjoint evaluation protocols + within-individual temporal diagnostic
"""
import sys
from pathlib import Path

import cv2
import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\Users\Legos\dev\WOLO")
sys.path.insert(0, str(ROOT))
from wolo_v2.dataset import ARCHIVE_PATHS
from wolo_v2.wolo_style import C, apply_wolo_rc, panel_tag, style_legend, style_open_axes

OUT_DIR = ROOT / "SUBMISSION_V2" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_crop(row, handles):
    fh = handles[str(row["archive"])]
    fh.seek(int(row["offset"]))
    buf = fh.read(int(row["size"]))
    img_bgr = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def pick_representative_crop(sub_df, target_mass, handles, bg_pref=None, seed=42):
    if len(sub_df) == 0:
        return np.full((128, 128, 3), 240, dtype=np.uint8), float(target_mass), ""
    cand = sub_df
    if bg_pref is not None and "background" in cand.columns:
        sub_bg = cand[cand["background"].astype(str).str.lower() == bg_pref.lower()]
        if len(sub_bg) > 0:
            cand = sub_bg
    ants = cand.groupby("ant_id", observed=True)["mass_mg"].first()
    best_ant = (np.abs(np.log10(ants) - np.log10(target_mass))).idxmin()
    ant_rows = cand[cand["ant_id"] == best_ant]
    if "camera" in ant_rows.columns and (ant_rows["camera"] == "DSLR").any():
        ant_rows = ant_rows[ant_rows["camera"] == "DSLR"]

    rng = np.random.default_rng(seed)
    idxs = rng.choice(len(ant_rows), size=min(120, len(ant_rows)), replace=False)
    best_img, best_score, best_m = None, -1e9, float(ant_rows["mass_mg"].iloc[0])
    best_bg = str(ant_rows["background"].iloc[0]) if "background" in ant_rows.columns else ""

    for i in idxs:
        row = ant_rows.iloc[int(i)]
        img = load_crop(row, handles)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        if (
            gray[:10, :].mean(axis=1).min() < 20.0
            or gray[-10:, :].mean(axis=1).min() < 20.0
            or gray[:, :10].mean(axis=0).min() < 20.0
            or gray[:, -10:].mean(axis=0).min() < 20.0
        ):
            continue
        if float(gray.mean()) < 50.0:
            continue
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
            best_bg = str(row["background"]) if "background" in row.index else ""

    if best_img is None:
        row = ant_rows.iloc[0]
        best_img = load_crop(row, handles)
        best_m = float(row["mass_mg"])
    return best_img, best_m, best_bg


def draw_vbracket(ax, x, y0, y1, width=0.055, lw=0.75, color=None):
    ax.plot(
        [x + width, x, x, x + width],
        [y0, y0, y1, y1],
        color=color or C["spine"], lw=lw, solid_capstyle="butt",
        transform=ax.transAxes, clip_on=False,
    )


def main():
    apply_wolo_rc()
    df = pd.read_parquet(ROOT / "data_cache" / "master_index.parquet")
    handles = {k: open(v, "rb") for k, v in ARCHIVE_PATHS.items()}

    fig = plt.figure(figsize=(7.5, 7.6), facecolor="white")
    outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.18, 1.05],
        hspace=0.25, left=0.148, right=0.980, top=0.935, bottom=0.068,
    )

    panel_tag(fig, 0.012, 0.968, "A")
    panel_tag(fig, 0.012, 0.466, "B")
    panel_tag(fig, 0.548, 0.466, "C")

    # =========================================================================
    # PANEL A: Cropped Sample Gallery (4 rows x 5 mass-class columns)
    # =========================================================================
    gs_a = gridspec.GridSpecFromSubplotSpec(
        4, 5, subplot_spec=outer[0], hspace=0.35, wspace=0.10,
    )

    targets = [1.0, 3.0, 6.8, 15.5, 42.0]
    class_hdrs = [
        "Class 0\n0.5–2.1 mg",
        "Class 1\n2.2–4.7 mg",
        "Class 2\n4.7–10.2 mg",
        "Class 3\n10.3–24.4 mg",
        "Class 4\n24.4–59 mg",
    ]
    mc_df = df[df["dataset"] == "multicamants"]
    tb_df = df[df["dataset"] == "test_b"]
    ta_df = df[df["dataset"] == "test_a"]
    syn_df = df[df["dataset"].isin(["synth_standard", "synth_simple"])]

    actual_bgs = sorted(mc_df["background"].dropna().unique().tolist())
    pref_order = ["plain", "dry-soil", "dry-leaves", "brown-forest", "plain-fragments"]
    mc_bgs = [b if b in actual_bgs else None for b in pref_order]

    row_specs = [
        ("MultiCamAnts\n(5 substrates)", mc_df, mc_bgs),
        ("Test-B\n(OOD trail)", tb_df, [None] * 5),
        ("Test-A\n(OOD mono rig)", ta_df, [None] * 5),
        ("replicAnt\n(synthetic)", syn_df, [None] * 5),
    ]

    for r_idx, (r_label, sub_df, bgs) in enumerate(row_specs):
        for c_idx in range(5):
            ax = fig.add_subplot(gs_a[r_idx, c_idx])
            img, mass, _ = pick_representative_crop(
                sub_df, targets[c_idx], handles, bg_pref=bgs[c_idx], seed=42 + r_idx * 17 + c_idx,
            )
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(C["spine"])
                sp.set_linewidth(0.65)
            ax.text(
                0.5, -0.08, f"{mass:.1f} mg", transform=ax.transAxes,
                ha="center", va="top", fontsize=6.9, color=C["ink"],
            )
            if r_idx == 0:
                ax.text(
                    0.5, 1.06, class_hdrs[c_idx], transform=ax.transAxes,
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold",
                    color=C["ink"], linespacing=1.18,
                )
            if c_idx == 0:
                draw_vbracket(ax, x=-0.10, y0=0.05, y1=0.95, width=0.055, lw=0.75)
                ax.text(
                    -0.16, 0.50, r_label, transform=ax.transAxes,
                    ha="right", va="center", fontsize=6.9, fontweight="bold",
                    color=C["ink"], linespacing=1.18,
                )

    # =========================================================================
    # BOTTOM HALF: Panel B (Distributions) + Panel C (Evaluation Protocols)
    # =========================================================================
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[1], width_ratios=[1.02, 1.05], wspace=0.22,
    )
    gs_b = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs_bot[0], hspace=0.56,
    )

    mc_ants = mc_df.groupby("ant_id", observed=True)["mass_mg"].first().to_numpy()
    tb_ants = tb_df.groupby("ant_id", observed=True)["mass_mg"].first().to_numpy()
    ta_ants = ta_df.groupby("ant_id", observed=True)["mass_mg"].first().to_numpy()
    syn_masses = syn_df["mass_mg"].to_numpy()

    c20_edges = np.sort(mc_df.groupby("class20", observed=True)["mass_mg"].max().to_numpy())
    c5_edges = [2.15, 4.70, 10.25, 24.40]

    # Top of B: Linear mass distribution
    ax_b1 = fig.add_subplot(gs_b[0])
    style_open_axes(ax_b1, ygrid=True)
    bins_lin = np.linspace(0.0, 62.0, 26)
    for arr, lbl, col, fill_a in [
        (mc_ants, f"MultiCamAnts (n={len(mc_ants)})", C["real"], 0.24),
        (tb_ants, f"Test-B (n={len(tb_ants)})", C["ood"], 0.20),
        (ta_ants, f"Test-A (n={len(ta_ants)})", C["mono"], 0.14),
    ]:
        ax_b1.hist(arr, bins=bins_lin, density=True, histtype="stepfilled",
                   facecolor=mpl.colors.to_rgba(col, fill_a), edgecolor=col, lw=1.05, label=lbl)
    ax_b1.hist(syn_masses, bins=bins_lin, density=True, histtype="step",
               color=C["synth"], lw=1.25, ls="--", label="replicAnt (synth)")
    ax_b1.plot(c20_edges, np.zeros_like(c20_edges), "|", color=C["val"], ms=5.5, mew=0.95, zorder=5)
    ax_b1.set_xlim(0, 62)
    ax_b1.set_ylim(0, None)
    ax_b1.set_title("Body-mass distribution (linear scale)", fontsize=7.8, pad=4)
    ax_b1.set_xlabel("Body mass [mg]", fontsize=7.5, labelpad=2)
    ax_b1.set_ylabel("Density", fontsize=7.5)
    leg1 = ax_b1.legend(loc="upper right", fontsize=6.2, handlelength=1.4, borderpad=0.32, labelspacing=0.20)
    style_legend(leg1)

    # Bottom of B: Log-scaled distribution
    ax_b2 = fig.add_subplot(gs_b[1])
    style_open_axes(ax_b2, ygrid=True)
    bins_log = np.geomspace(0.45, 65.0, 22)
    for arr, col, fill_a in [
        (mc_ants, C["real"], 0.24),
        (tb_ants, C["ood"], 0.20),
        (ta_ants, C["mono"], 0.14),
    ]:
        counts, edges = np.histogram(np.log10(arr), bins=np.log10(bins_log), density=True)
        ax_b2.stairs(counts, 10 ** edges, fill=True, facecolor=mpl.colors.to_rgba(col, fill_a),
                     edgecolor=col, lw=1.05)
    counts_s, edges_s = np.histogram(np.log10(syn_masses), bins=np.log10(bins_log), density=True)
    ax_b2.stairs(counts_s, 10 ** edges_s, fill=False, edgecolor=C["synth"], lw=1.25, ls="--")

    for ce in c5_edges:
        ax_b2.axvline(ce, color=C["muted"], lw=0.65, ls=":", zorder=1)
    ax_b2.plot(c20_edges, np.zeros_like(c20_edges), "|", color=C["val"], ms=5.5, mew=0.95, zorder=5)
    ax_b2.set_xscale("log")
    ax_b2.set_xlim(0.45, 65.0)
    ax_b2.set_ylim(0, None)
    ax_b2.xaxis.set_major_locator(mticker.FixedLocator([0.5, 1, 2, 5, 10, 20, 50]))
    ax_b2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax_b2.xaxis.set_minor_locator(mticker.NullLocator())
    ax_b2.set_title("Log-scaled distribution (dotted: 5-class edges)", fontsize=7.8, pad=4)
    ax_b2.set_xlabel("Body mass [mg]", fontsize=7.5, labelpad=2)
    ax_b2.set_ylabel("Log-density", fontsize=7.5)

    # --- Panel C: Individual-Disjoint Evaluation Protocols + Diagnostic ---
    ax_c = fig.add_subplot(gs_bot[1])
    ax_c.set_xlim(0, 10.0)
    ax_c.set_ylim(0, 10.0)
    ax_c.axis("off")

    ax_c.text(5.0, 9.95, "Individual-disjoint evaluation protocols", ha="center", va="top",
              fontsize=8.0, fontweight="bold", color=C["ink"])

    def proto_row(y, title, sub, segments, muted_border=False):
        ec = C["expert"] if muted_border else C["spine"]
        ax_c.text(0.08, y + 0.72, title, ha="left", va="bottom",
                  fontsize=6.9, fontweight="bold",
                  color=(C["expert"] if muted_border else C["ink"]))
        ax_c.text(9.92, y + 0.72, sub, ha="right", va="bottom",
                  fontsize=6.2, color=C["muted"])
        x_cur = 0.08
        total_w = 9.84
        gap = 0.06
        n_seg = len(segments)
        avail_w = total_w - gap * (n_seg - 1)
        for idx, (frac, txt, fc, tc) in enumerate(segments):
            w = frac * avail_w
            rect = mpatches.FancyBboxPatch(
                (x_cur, y), w, 0.64,
                boxstyle="round,pad=0.0,rounding_size=0.10",
                facecolor=fc, edgecolor=ec, linewidth=(0.85 if muted_border else 0.60),
            )
            ax_c.add_patch(rect)
            ax_c.text(x_cur + w / 2, y + 0.32, txt, ha="center", va="center",
                      fontsize=6.1, fontweight=("bold" if tc == "white" else "regular"), color=tc)
            x_cur += w + gap

    proto_row(
        8.28, "ID 5-fold (unseen individuals)", "n = 100 pooled",
        [
            (0.60, "train (60 ants)", "#EBF2F8", C["ink"]),
            (0.20, "val (20)", "#D4E4F2", C["ink"]),
            (0.20, "test (20)", C["val"], "white"),
        ],
    )
    proto_row(
        6.68, "LOEO 5-fold (unseen substrate & ants)", "5 substrates",
        [
            (0.56, "train (60 ants, 4 subst.)", "#EBF2F8", C["ink"]),
            (0.18, "val (20)", "#D4E4F2", C["ink"]),
            (0.26, "test (1 subst.)", C["real"], "white"),
        ],
    )
    proto_row(
        5.08, "LMO (held-out interior mass bins)", "4 unseen bins",
        [
            (0.14, "train", "#EBF2F8", C["ink"]),
            (0.08, "t", C["mono"], "white"),
            (0.15, "train", "#EBF2F8", C["ink"]),
            (0.08, "t", C["mono"], "white"),
            (0.15, "train", "#EBF2F8", C["ink"]),
            (0.08, "t", C["mono"], "white"),
            (0.14, "train", "#EBF2F8", C["ink"]),
            (0.08, "t", C["mono"], "white"),
            (0.10, "train", "#EBF2F8", C["ink"]),
        ],
    )
    proto_row(
        3.48, "Zero-shot OOD (unseen colonies & cameras)", "fixed test sets",
        [
            (0.56, "Test-B: trail (153 ants, OAK-D)", C["ood"], "white"),
            (0.44, "Test-A: mono rig (140 ants)", C["navy"], "white"),
        ],
    )

    # Subtle divider separating core individual-disjoint protocols from the temporal diagnostic
    ax_c.plot([0.08, 9.92], [2.85, 2.85], color="#B5BFC9", lw=0.75, ls=(0, (6, 4)))
    ax_c.text(5.0, 2.52, "Diagnostic comparison (frame-level vs. individual-level splitting)",
              ha="center", va="center", fontsize=6.3, style="italic", color=C["muted"])

    proto_row(
        1.15, "Within-individual temporal split", "same 100 ants",
        [
            (0.76, "train (first 80% frames / ant)", "#FDF0ED", C["ink"]),
            (0.24, "test (last 20%)", "#F4C2B8", C["expert"]),
        ],
        muted_border=True,
    )

    ax_c.text(
        0.08, 0.62,
        "Core protocols group all frames strictly by ant_id (zero individual overlap);\n"
        "5-fold pooling evaluates all n = 100 MultiCamAnts individuals out of fold.",
        ha="left", va="top", fontsize=6.1, color=C["muted"], linespacing=1.28,
    )

    for fh in handles.values():
        fh.close()

    for ext in ("png", "pdf"):
        outp = OUT_DIR / f"Fig1_Datasets_Protocol.{ext}"
        fig.savefig(outp, dpi=350, facecolor="white")
        print("Saved:", outp)
    plt.close(fig)


if __name__ == "__main__":
    main()
