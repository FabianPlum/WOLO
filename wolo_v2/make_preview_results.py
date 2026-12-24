"""
Preview Figures 3 & 4 (Fabian Plum Original WOLO Paper Aesthetic — QA-Polished):
  Preview_Fig3_Results_Scale.{png,pdf}:
    - Identical square sizes & strict row alignment across A, B, C and D, E, F
    - Regular-weight panel letters aligned cleanly on shared row baselines
    - Panel D ticks with exact mg class centers (1.3, 3.0, 6.8, 15.4, 35.1) matching FIG_RES_B
    - Panel E annotations strictly inside open whitespace with zero curve collisions
    - Panel F xlim=(0.04, 0.285) showing all 8 backbones including WoloCNN (GAP) + upper-right legend

  Preview_Fig4_Human_vs_WOLO.{png,pdf} (Exact replica of Fig_6_NEW_RESUB):
    - 4 cleanly separated x-offsets so zero diamonds or circles overlap
    - Single aligned top legend row (dataset box left, human scorers box right) with tight top margin
    - Regular-weight panel letters A, B, C, D strictly aligned in columns above titles
    - Generous hspace in Panels C & D 2x3 sample strips so zero text crowds row 2 headers
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\Users\Legos\dev\WOLO")
RUNS = ROOT / "runs"
sys.path.insert(0, str(ROOT))
from wolo_v2.dataset import ARCHIVE_PATHS
from wolo_v2.wolo_style import (
    C, apply_wolo_rc, plot_confmat, plot_parity,
)

OUT_DIR = ROOT / "SUBMISSION_V2" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EDGES_5 = np.array([0.0, 2.15, 4.70, 10.25, 24.40, 1000.0])
CLASS5_MG_LABELS = ["1.3", "3.0", "6.8", "15.4", "35.1"]


def mass_to_c5(m):
    return np.clip(np.digitize(m, EDGES_5) - 1, 0, 4)


def load_ant_medians(run_name, split):
    df = pd.read_parquet(RUNS / run_name / f"preds_{split}.parquet")
    g = df.groupby("ant_id", observed=True).agg(
        mass_mg=("mass_mg", "first"),
        pred_mg=("pred_mg", "median"),
        class5=("class5", "first"),
    )
    m_t = g["mass_mg"].to_numpy(dtype=np.float64)
    m_p = np.clip(g["pred_mg"].to_numpy(dtype=np.float64), 1e-4, None)
    zt, zp = np.log10(m_t), np.log10(m_p)
    lmae = float(np.mean(np.abs(zp - zt)))
    mape = float(np.mean(np.abs(m_p - m_t) / m_t) * 100.0)
    r2 = float(1.0 - np.sum((zp - zt) ** 2) / np.sum((zt - zt.mean()) ** 2))
    c_t = mass_to_c5(m_t)
    c_p = mass_to_c5(m_p)
    acc5 = float(np.mean(c_t == c_p) * 100.0)
    return m_t, m_p, c_t, c_p, dict(lmae=lmae, mape=mape, r2=r2, acc5=acc5, n=len(m_t))


def eval_1frame_and_ant(run_name):
    out = {}
    for sp in ("test_id", "test_b", "test_a"):
        df = pd.read_parquet(RUNS / run_name / f"preds_{sp}.parquet")
        m_t = df["mass_mg"].to_numpy(dtype=np.float64)
        m_p = np.clip(df["pred_mg"].to_numpy(dtype=np.float64), 1e-4, None)
        c_t = mass_to_c5(m_t)
        c_p = mass_to_c5(m_p)
        f_acc = float(np.mean(c_t == c_p))
        f_mape = float(np.mean(np.abs(m_p - m_t) / m_t) * 100.0)

        g = df.groupby("ant_id", observed=True).agg(
            mass_mg=("mass_mg", "first"), pred_mg=("pred_mg", "median")
        )
        am_t = g["mass_mg"].to_numpy(dtype=np.float64)
        am_p = np.clip(g["pred_mg"].to_numpy(dtype=np.float64), 1e-4, None)
        a_acc = float(np.mean(mass_to_c5(am_t) == mass_to_c5(am_p)))
        a_mape = float(np.mean(np.abs(am_p - am_t) / am_t) * 100.0)
        out[sp] = dict(f_acc=f_acc, f_mape=f_mape, a_acc=a_acc, a_mape=a_mape)
    out["mix"] = dict(
        f_acc=float(np.mean([out[s]["f_acc"] for s in ("test_id", "test_b", "test_a")])),
        f_mape=float(np.mean([out[s]["f_mape"] for s in ("test_id", "test_b", "test_a")])),
        a_acc=float(np.mean([out[s]["a_acc"] for s in ("test_id", "test_b", "test_a")])),
        a_mape=float(np.mean([out[s]["a_mape"] for s in ("test_id", "test_b", "test_a")])),
    )
    return out


# =============================================================================
# FIGURE 3: Parity Plots + TEST-B ConfMat + Scale Response + Backbone Ladder
# =============================================================================
def make_fig3():
    apply_wolo_rc()
    fig = plt.figure(figsize=(8.4, 5.85), facecolor="white")
    # Equal column widths so ALL 3 top parity plots have identical square dimensions!
    gs = gridspec.GridSpec(
        2, 3, figure=fig,
        height_ratios=[1.0, 1.0], width_ratios=[1.0, 1.0, 1.0],
        hspace=0.38, wspace=0.36,
        left=0.078, right=0.975, top=0.920, bottom=0.095,
    )

    # Regular-weight panel letters on exact shared row/column baselines
    for letter, xf in [("A", 0.015), ("B", 0.342), ("C", 0.668)]:
        fig.text(xf, 0.968, letter, fontsize=12.5, fontweight="regular", color="black", ha="left", va="top")
    for letter, xf in [("D", 0.015), ("E", 0.342), ("F", 0.668)]:
        fig.text(xf, 0.482, letter, fontsize=12.5, fontweight="regular", color="black", ha="left", va="top")

    # --- Panel A: Unseen ID Parity (ConvNeXt-Tiny DINOv3 224) ---
    ax_a = fig.add_subplot(gs[0, 0])
    mt, mp, _, _, st = load_ant_medians("stageC1_id_fold_0_convnext_tiny_dinov3_224_log_huber", "test_id")
    mtxt = f"log10 MAE = {st['lmae']:.3f}\nMAPE = {st['mape']:.1f}%\nR² = {st['r2']:.3f}\n5-cl ACC = {st['acc5']:.0f}%"
    plot_parity(ax_a, mt, mp, C["regressor"], mtxt, title=f"unseen ID (ConvNeXt-D3, n={st['n']})", s=24)

    # --- Panel B: Unseen Substrate LOEO Parity (ViT-Small DINOv3 dry-leaves) ---
    ax_b = fig.add_subplot(gs[0, 1])
    mt, mp, _, _, st = load_ant_medians("stageBC_loeo_loeo_dry-leaves_vitD3_log_huber", "test_id")
    mtxt = f"log10 MAE = {st['lmae']:.3f}\nMAPE = {st['mape']:.1f}%\nR² = {st['r2']:.3f}\n5-cl ACC = {st['acc5']:.0f}%"
    plot_parity(ax_b, mt, mp, C["real"], mtxt, title=f"unseen substrate LOEO (ViT-D3, n={st['n']})", s=24)

    # --- Panel C: Zero-Shot OOD TEST-B Parity (ConvNeXt-Tiny DINOv3 photo_gray) ---
    ax_c = fig.add_subplot(gs[0, 2])
    mt, mp, _, _, st = load_ant_medians("stageA_id_fold_0_convnextD3_photo_gray", "test_b")
    mtxt = f"log10 MAE = {st['lmae']:.3f}\nMAPE = {st['mape']:.1f}%\nR² = {st['r2']:.3f}\n5-cl ACC = {st['acc5']:.1f}%"
    plot_parity(ax_c, mt, mp, C["ood"], mtxt, title=f"OOD TEST-B (ConvNeXt-D3, n={st['n']})", s=14)

    # --- Panel D: OOD TEST-B 5-Class Confusion Matrix (mg class centers, matching FIG_RES_B) ---
    ax_d = fig.add_subplot(gs[1, 0])
    _, _, ct_std, cp_std, st_std = load_ant_medians("stageA_id_fold_0_convnextD3_standard", "test_b")
    cm = np.zeros((5, 5), dtype=np.float64)
    for t_i, p_i in zip(ct_std, cp_std):
        cm[t_i, p_i] += 1.0
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    plot_confmat(
        ax_d, cm_norm, CLASS5_MG_LABELS, cmap_key="real",
        title=f"OOD TEST-B 5-class (ACC = {st_std['acc5']:.1f}%)", show_cbar=True,
    )
    ax_d.tick_params(axis="both", labelsize=6.0)
    for r in range(5):
        for c in range(5):
            val = cm_norm[r, c]
            if val >= 0.04:
                ax_d.text(
                    c, r, f"{val*100:.0f}", ha="center", va="center",
                    fontsize=6.2, color=("white" if val > 0.52 else C["ink"]),
                )

    # --- Panel E: Mechanistic Scale-Response Curve (zero annotation collisions!) ---
    ax_e = fig.add_subplot(gs[1, 1])
    ax_e.set_box_aspect(1)

    scale_runs = [
        ("stageA_id_fold_0_convnextD3_none",         "none",          C["c_red"],    "-"),
        ("stageA_id_fold_0_convnextD3_standard",     "standard",      C["c_blue"],   "-"),
        ("stageA_id_fold_0_convnextD3_photo_gray",   "photo-gray",    C["c_purple"], "--"),
        ("stageA_id_fold_0_convnextD3_scale_mild",   "scale ±10%",    C["c_teal"],   "-"),
        ("stageA_id_fold_0_convnextD3_scale_strong", "scale 0.5–2×",  C["accent"],   "-"),
    ]
    xs_ref = np.linspace(np.log10(0.60), np.log10(1.60), 50)
    ax_e.plot(xs_ref, 2.0 * xs_ref, color="#777777", lw=0.65, ls=":", zorder=1)
    ax_e.plot(xs_ref, 3.0 * xs_ref, color="#AAAAAA", lw=0.55, ls=":", zorder=1)
    ax_e.axhline(0.0, color="black", lw=0.55, ls=(0, (8, 5)), zorder=1)
    ax_e.axvline(0.0, color="#BBBBBB", lw=0.5, ls=":", zorder=1)

    for rn, lbl, col, ls in scale_runs:
        sjson = json.loads((RUNS / rn / "summary.json").read_text())
        sr = sjson["scale_response"]["test_id"]
        scales = sr["scales"]
        ps = sr["per_scale"]
        ref_y = ps["1.00"]["mean_log10_pred"]
        xs = [np.log10(s) for s in scales]
        ys = [ps[f"{s:.2f}"]["mean_log10_pred"] - ref_y for s in scales]
        beta = sr["narrow_scale_slope"]
        ax_e.plot(xs, ys, marker="o", ms=2.8, color=col, lw=1.1, ls=ls,
                  label=f"{lbl} (β={beta:+.2f})", zorder=3)

    # Cleanly placed strictly inside open whitespace!
    ax_e.text(0.115, 0.435, "β=3", fontsize=5.5, color="#888888", ha="right")
    ax_e.text(0.215, 0.435, "β=2 (ruler)", fontsize=5.5, color="#666666", ha="right")
    ax_e.text(0.215, -0.055, "β=0 (scale-free)", fontsize=5.5, color="#444444", ha="right", va="top")
    ax_e.set_xlim(-0.24, 0.23)
    ax_e.set_ylim(-0.46, 0.49)
    ax_e.set_xlabel("log10 zoom factor s", fontsize=7.4)
    ax_e.set_ylabel("Δ log10 predicted mass [dex]", fontsize=7.4)
    ax_e.set_title("mechanistic scale-response probe", fontsize=7.6, pad=6)
    leg_e = ax_e.legend(loc="upper left", fontsize=5.1, frameon=True, fancybox=False,
                        edgecolor="black", handlelength=1.1, borderpad=0.22, labelspacing=0.14)
    leg_e.get_frame().set_linewidth(0.5)

    # --- Panel F: Backbone & Pretraining Ladder (all 8 models visible + upper-right legend) ---
    ax_f = fig.add_subplot(gs[1, 2])
    ax_f.set_box_aspect(1)

    bb_specs = [
        ("WoloCNN\n(GAP)",     "stageC1_id_fold_0_wolo_cnn_gap_log_huber"),
        ("WoloCNN\n(legacy)",  "stageC1_id_fold_0_wolo_cnn_log_huber"),
        ("ResNet-18",          "stageC1_id_fold_0_resnet18_log_huber"),
        ("EffNet-B0",          "stageC1_id_fold_0_efficientnet_b0_log_huber"),
        ("ConvNeXt\nIN-22k",   "stageC1_id_fold_0_convnext_tiny_in22k_log_huber"),
        ("ViT-S\nIN-21k",      "stageC1_id_fold_0_vit_small_in21k_log_huber"),
        ("ViT-S\nDINOv3",      "stageBC_id_fold_0_vitD3_log_huber"),
        ("ConvNeXt\nDINOv3",   "stageA_id_fold_0_convnextD3_standard"),
    ]

    id_vals, tb_vals = [], []
    for _, rn in bb_specs:
        d = json.loads((RUNS / rn / "summary.json").read_text())["results"]
        id_vals.append(d["test_id"]["ant_median"]["log10_MAE"])
        tb_vals.append(d["test_b"]["ant_median"]["log10_MAE"])

    y_pos = np.arange(len(bb_specs))
    ax_f.spines["top"].set_visible(False)
    ax_f.spines["right"].set_visible(False)
    ax_f.grid(axis="x", color=C["grid_fig6"], lw=0.45, zorder=0)
    ax_f.tick_params(axis="x", direction="inout", length=3.8, width=0.55)

    for yi, vid, vtb in zip(y_pos, id_vals, tb_vals):
        ax_f.plot([vid, vtb], [yi, yi], color="#CCCCCC", lw=1.2, zorder=1)
    ax_f.scatter(id_vals, y_pos, s=34, color=C["val"], edgecolor="black", lw=0.45, label="unseen ID", zorder=3)
    ax_f.scatter(tb_vals, y_pos, s=34, color=C["ood"], edgecolor="black", lw=0.45, label="OOD TEST-B", zorder=4)

    ax_f.set_yticks(y_pos)
    ax_f.set_yticklabels([b[0] for b in bb_specs], fontsize=5.8)
    ax_f.set_xlim(0.04, 0.285)
    ax_f.set_xticks([0.05, 0.10, 0.15, 0.20, 0.25])
    ax_f.set_xlabel("ant-median log10 MAE [dex]  ↓", fontsize=7.4)
    ax_f.set_title("backbone × pretraining ladder", fontsize=7.6, pad=6)
    leg_f = ax_f.legend(loc="upper right", fontsize=5.6, frameon=True, fancybox=False,
                        edgecolor="black", handletextpad=0.3, borderpad=0.28)
    leg_f.get_frame().set_linewidth(0.5)

    for ext in ("png", "pdf"):
        outp = OUT_DIR / f"Preview_Fig3_Results_Scale.{ext}"
        fig.savefig(outp, dpi=350, facecolor="white")
        print("Saved:", outp)
    plt.close(fig)


# =============================================================================
# FIGURE 4: Exact Replica of Fabian's Fig_6_NEW_RESUB (Human vs WOLO 2.0)
# =============================================================================
def pick_sample_strips(master_df, handles):
    run_dir = RUNS / "stageA_id_fold_0_convnextD3_standard"
    correct_items, error_items = [], []

    for ds_name, split_file, tag in [
        ("multicamants", "preds_test_id.parquet", "ID"),
        ("test_b",       "preds_test_b.parquet",  "TEST-B"),
        ("test_a",       "preds_test_a.parquet",  "TEST-A"),
    ]:
        pdf = pd.read_parquet(run_dir / split_file)
        sub_m = master_df[master_df["dataset"] == ds_name][
            ["ant_id", "camera", "frame_id", "archive", "offset", "size"]
        ]
        if ds_name == "multicamants" and (pdf["camera"] == "DSLR").any():
            pdf = pdf[pdf["camera"] == "DSLR"].iloc[::30].copy()
            sub_m = sub_m[sub_m["camera"] == "DSLR"]
        merged = pdf.merge(sub_m, on=["ant_id", "camera", "frame_id"], how="inner")
        merged["c5_t"] = mass_to_c5(merged["mass_mg"].to_numpy())
        merged["c5_p"] = mass_to_c5(np.clip(merged["pred_mg"].to_numpy(), 1e-4, None))
        merged["rel_err"] = np.abs(merged["pred_mg"] - merged["mass_mg"]) / merged["mass_mg"] * 100.0

        def find_clean(cand_df, want_n=2):
            picked, used_ants, used_c5 = [], set(), set()
            for _, row in cand_df.iterrows():
                if row["ant_id"] in used_ants:
                    continue
                if row["c5_t"] in used_c5 and len(used_c5) < 5:
                    continue
                fh = handles[str(row["archive"])]
                fh.seek(int(row["offset"]))
                buf = fh.read(int(row["size"]))
                img = cv2.cvtColor(cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
                if gray[:8, :].mean(axis=1).min() < 18 or gray[-8:, :].mean(axis=1).min() < 18:
                    continue
                if gray[:, :8].mean(axis=0).min() < 18 or gray[:, -8:].mean(axis=0).min() < 18:
                    continue
                if float(gray.mean()) < 45:
                    continue
                picked.append(dict(
                    img=img, tag=tag,
                    m_t=float(row["mass_mg"]), m_p=float(row["pred_mg"]),
                    c5_t=int(row["c5_t"]), c5_p=int(row["c5_p"]),
                    err=float(row["rel_err"]),
                ))
                used_ants.add(row["ant_id"])
                used_c5.add(int(row["c5_t"]))
                if len(picked) >= want_n:
                    break
            return picked

        good_cand = merged[(merged["c5_t"] == merged["c5_p"]) & (merged["rel_err"] < 8.0)].sample(frac=1.0, random_state=42)
        correct_items.extend(find_clean(good_cand, want_n=2))

        bad_cand = merged[(merged["c5_t"] != merged["c5_p"]) & (merged["rel_err"].between(45.0, 220.0))].sample(frac=1.0, random_state=99)
        error_items.extend(find_clean(bad_cand, want_n=2))

    return correct_items, error_items


def make_fig4():
    apply_wolo_rc()
    master_df = pd.read_parquet(ROOT / "data_cache" / "master_index.parquet")
    handles = {k: open(v, "rb") for k, v in ARCHIVE_PATHS.items()}

    m_legacy = eval_1frame_and_ant("stageC1_id_fold_0_wolo_cnn_log_huber")
    m_cn     = eval_1frame_and_ant("stageA_id_fold_0_convnextD3_standard")
    m_vit    = eval_1frame_and_ant("stageC1_id_fold_0_vit_small_dinov3_224_log_huber")

    col_labels = [
        "WoloCNN\n(legacy, 1-fr)",
        "ConvNeXt-D3\n(1-frame)",
        "ViT-S-D3\n(1-frame)",
        "ConvNeXt-D3\n(track med.)",
        "ViT-S-D3\n(track med.)",
        "human\nscorers",
    ]
    model_series = [
        (m_legacy, "f"),
        (m_cn,     "f"),
        (m_vit,    "f"),
        (m_cn,     "a"),
        (m_vit,    "a"),
    ]

    h_acc  = dict(avg=0.398, sd=0.102, exp=0.453, non=0.376)
    h_mape = dict(avg=114.8, sd=52.8,  exp=93.4,  non=126.6)

    fig = plt.figure(figsize=(8.4, 6.25), facecolor="white")
    outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.05, 1.05],
        hspace=0.36, left=0.075, right=0.985, top=0.900, bottom=0.068,
    )

    # Regular-weight panel letters strictly aligned in 2 columns (A/C at left, B/D at mid)
    fig.text(0.012, 0.975, "A", fontsize=12.5, fontweight="regular", color="black", ha="left", va="top")
    fig.text(0.515, 0.975, "B", fontsize=12.5, fontweight="regular", color="black", ha="left", va="top")
    fig.text(0.012, 0.478, "C", fontsize=12.5, fontweight="regular", color="black", ha="left", va="top")
    fig.text(0.515, 0.478, "D", fontsize=12.5, fontweight="regular", color="black", ha="left", va="top")

    # Shared top legend boxes at IDENTICAL vertical height (exact Fig_6_NEW_RESUB header!)
    h_ds = [
        mlines.Line2D([], [], color="none", marker="o", ms=5.2, mfc=C["val"], mec="black", mew=0.4, label="ID (unseen)"),
        mlines.Line2D([], [], color="none", marker="o", ms=5.2, mfc=C["ood"], mec="black", mew=0.4, label="OOD TEST-B"),
        mlines.Line2D([], [], color="none", marker="o", ms=5.2, mfc=C["crals"], mec="black", mew=0.4, label="OOD TEST-A"),
        mlines.Line2D([], [], color="none", marker="D", ms=4.5, mfc=C["ink"], mec="white", mew=0.4, label="survey mix"),
    ]
    h_hu = [
        mlines.Line2D([], [], color="none", marker="o", ms=5.2, mfc=C["expert"], mec="black", mew=0.4, label="expert"),
        mlines.Line2D([], [], color="none", marker="o", ms=5.2, mfc=C["average"], mec="black", mew=0.4, label="average (±SD)"),
        mlines.Line2D([], [], color="none", marker="o", ms=5.2, mfc=C["nonexpert"], mec="black", mew=0.4, label="non-expert"),
    ]
    leg_l = fig.legend(
        handles=h_ds, loc="upper left", bbox_to_anchor=(0.075, 0.980),
        ncol=4, fontsize=5.8, frameon=True, fancybox=False, edgecolor="black",
        handletextpad=0.18, columnspacing=0.75, borderpad=0.30,
    )
    leg_l.get_frame().set_linewidth(0.6)
    leg_r = fig.legend(
        handles=h_hu, loc="upper right", bbox_to_anchor=(0.985, 0.980),
        ncol=3, fontsize=5.8, frameon=True, fancybox=False, edgecolor="black",
        handletextpad=0.18, columnspacing=0.75, borderpad=0.30,
    )
    leg_r.get_frame().set_linewidth(0.6)

    # =========================================================================
    # TOP ROW: Panels A (ACC) and B (MAPE) — 4 non-overlapping x offsets!
    # =========================================================================
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.22)

    for p_idx, (metric_key, ylabel, ylim, yticks, tag_txt, h_dict) in enumerate([
        ("acc",  "5-class accuracy", (0.0, 1.02),  [0.0, 0.25, 0.50, 0.75, 1.00], "ACC ↑",  h_acc),
        ("mape", "MAPE [%]",         (0.0, 185.0), [0, 50, 100, 150],             "MAPE ↓", h_mape),
    ]):
        ax = fig.add_subplot(gs_top[p_idx])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.75)
        ax.spines["bottom"].set_linewidth(0.75)
        ax.grid(axis="y", color=C["grid_fig6"], lw=0.55, zorder=0)
        ax.tick_params(axis="y", direction="inout", length=4.5, width=0.65)
        ax.tick_params(axis="x", length=0)

        ax.axvline(2.5, color="#888888", lw=0.65, ls=(0, (6, 4)), zorder=1)
        ax.axvline(4.5, color="#444444", lw=0.75, ls=(0, (6, 4)), zorder=1)

        # 4 strictly separated x-offsets so NO marker ever covers another!
        offsets = {"test_id": -0.25, "test_b": -0.085, "test_a": 0.085, "mix": 0.25}
        colors  = {"test_id": C["val"], "test_b": C["ood"], "test_a": C["crals"]}
        for x_i, (md, mode) in enumerate(model_series):
            k = f"{mode}_{metric_key}"
            for sp in ("test_id", "test_b", "test_a"):
                ax.scatter(
                    x_i + offsets[sp], md[sp][k], s=42, color=colors[sp],
                    edgecolor="black", lw=0.45, zorder=4,
                )
            ax.scatter(
                x_i + offsets["mix"], md["mix"][k], s=36, marker="D", color=C["ink"],
                edgecolor="white", lw=0.45, zorder=5,
            )

        xh = 5.0
        ax.errorbar(
            xh, h_dict["avg"], yerr=h_dict["sd"], fmt="o",
            color=C["average"], markeredgecolor="black", markeredgewidth=0.5,
            markersize=6.5, ecolor="black", elinewidth=0.85, capsize=3.2, capthick=0.8, zorder=4,
        )
        ax.scatter(xh - 0.22, h_dict["exp"], s=46, color=C["expert"], edgecolor="black", lw=0.5, zorder=5)
        ax.scatter(xh + 0.22, h_dict["non"], s=46, color=C["nonexpert"], edgecolor="black", lw=0.5, zorder=5)

        ax.set_xlim(-0.55, 5.55)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        if metric_key == "acc":
            ax.set_yticklabels([f"{v:.2f}" if v > 0 else "0" for v in yticks])
        ax.set_xticks(range(6))
        ax.set_xticklabels(col_labels, fontsize=5.8)
        ax.set_ylabel(ylabel, fontsize=7.5)
        ax.text(0.03, 0.96, tag_txt, transform=ax.transAxes,
                ha="left", va="top", fontsize=7.8, fontweight="bold", color=C["ink"])

    # =========================================================================
    # BOTTOM ROW: Panels C & D (generous hspace, titles cleanly aligned!)
    # =========================================================================
    correct_items, error_items = pick_sample_strips(master_df, handles)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.14)

    fig.text(0.075, 0.468, "accurately estimated (single raw frame, ConvNeXt-D3)",
             fontsize=7.4, color=C["ink"], ha="left", va="top")
    fig.text(0.558, 0.468, "challenging / error cases (single raw frame, ConvNeXt-D3)",
             fontsize=7.4, color=C["ink"], ha="left", va="top")

    for strip_idx, items in enumerate([correct_items, error_items]):
        gs_s = gridspec.GridSpecFromSubplotSpec(
            2, 3, subplot_spec=gs_bot[strip_idx], hspace=0.82, wspace=0.12,
        )
        for i in range(min(6, len(items))):
            it = items[i]
            r_i, c_i = divmod(i, 3)
            ax = fig.add_subplot(gs_s[r_i, c_i])
            ax.imshow(it["img"])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("black")
                sp.set_linewidth(0.65)
            ax.text(0.5, 1.05, it["tag"], transform=ax.transAxes,
                    ha="center", va="bottom", fontsize=5.7, color="#444444")
            ax.text(
                0.5, -0.07,
                f"true: {it['m_t']:.1f} mg (cl {it['c5_t']})\n"
                f"pred: {it['m_p']:.1f} mg (cl {it['c5_p']})\n"
                f"err: {it['err']:.1f}%",
                transform=ax.transAxes, ha="center", va="top",
                fontsize=5.5, linespacing=1.16, color=C["ink"],
            )

    for fh in handles.values():
        fh.close()

    for ext in ("png", "pdf"):
        outp = OUT_DIR / f"Preview_Fig4_Human_vs_WOLO.{ext}"
        fig.savefig(outp, dpi=350, facecolor="white")
        print("Saved:", outp)
    plt.close(fig)


if __name__ == "__main__":
    make_fig3()
    make_fig4()
