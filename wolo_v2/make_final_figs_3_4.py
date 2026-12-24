"""
Final Publication Figures 3 & 5 (Modern Cohesive WOLO Publication Style):
  Fig3_Results_Scale.{png,pdf}:
    - Panel A: 5-fold pooled unseen ID parity (best ID model: ConvNeXt-T IN-22k, n = 100)
    - Panel B: 5-fold pooled unseen substrate LOEO parity (best LOEO model: ConvNeXt-T IN-22k, n = 100)
    - Panel C: Zero-shot OOD Test-B 5-fold ensemble parity (best OOD model: ConvNeXt-D3 photo, n = 153)
    - Panel D: OOD Test-B 5-class confusion matrix (ConvNeXt-D3 photo 5-fold ens, 88.9% ACC)
    - Panel E: Mechanistic scale-response curve across 5 augmentation regimes (muted cohesive palette)
    - Panel F: 5-fold pooled backbone x pretraining dumbbell ladder (open-spine modern style)

  Fig5_Human_vs_WOLO.{png,pdf}:
    - Single unified top legend strip (datasets + human scorers)
    - Strict single-frame parity & track-median aggregation vs human scorers (n = 14)
    - Representative accurately estimated (C) and misestimated (D) single-frame cutouts
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\Users\Legos\dev\WOLO")
RUNS = ROOT / "runs"
METRICS_JSON = ROOT / "SUBMISSION_V2" / "tables" / "all_paper_metrics.json"
POOLED_DIR = ROOT / "SUBMISSION_V2" / "tables" / "pooled_ant_preds"
OUT_DIR = ROOT / "SUBMISSION_V2" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
from wolo_v2.dataset import ARCHIVE_PATHS
from wolo_v2.wolo_style import (
    C, apply_wolo_rc, panel_tag, plot_confmat, plot_parity, style_legend, style_open_axes,
)

EDGES_5 = np.array([0.0, 2.15, 4.70, 10.25, 24.40, 1000.0])
CLASS5_MG_LABELS = ["1.3", "3.0", "6.8", "15.4", "35.1"]


def mass_to_c5(m):
    return np.clip(np.digitize(m, EDGES_5) - 1, 0, 4)


def load_pooled_parity(parquet_name: str):
    df = pd.read_parquet(POOLED_DIR / parquet_name)
    m_t = df["mass_mg"].to_numpy(dtype=np.float64)
    m_p = np.clip(df["pred_mg"].to_numpy(dtype=np.float64), 1e-4, None)
    zt, zp = np.log10(m_t), np.log10(m_p)
    lmae = float(np.mean(np.abs(zp - zt)))
    mape = float(np.mean(np.abs(m_p - m_t) / m_t) * 100.0)
    r2 = float(1.0 - np.sum((zp - zt) ** 2) / np.sum((zt - zt.mean()) ** 2))
    c_t, c_p = mass_to_c5(m_t), mass_to_c5(m_p)
    acc5 = float(np.mean(c_t == c_p) * 100.0)
    return m_t, m_p, c_t, c_p, dict(lmae=lmae, mape=mape, r2=r2, acc5=acc5, n=len(m_t))


# =============================================================================
# FIGURE 3: 5-Fold Pooled Parity + Test-B ConfMat + Scale Response + Ladder
# =============================================================================
def make_fig3(d):
    apply_wolo_rc()
    fig = plt.figure(figsize=(8.2, 5.75), facecolor="white")

    gs_top = gridspec.GridSpec(
        1, 3, figure=fig,
        wspace=0.35,
        left=0.075, right=0.975, top=0.915, bottom=0.555,
    )
    gs_bot = gridspec.GridSpec(
        1, 3, figure=fig,
        wspace=0.58,
        left=0.075, right=0.975, top=0.435, bottom=0.095,
    )

    for letter, xf in [("A", 0.010), ("B", 0.340), ("C", 0.668)]:
        panel_tag(fig, xf, 0.968, letter)
    for letter, xf in [("D", 0.010), ("E", 0.328), ("F", 0.648)]:
        panel_tag(fig, xf, 0.486, letter)

    # --- Panel A: 5-fold pooled Unseen ID Parity (winner: ConvNeXt-T IN-22k, n=100) ---
    ax_a = fig.add_subplot(gs_top[0, 0])
    mt, mp, _, _, st = load_pooled_parity("ID_convnextIN22k_test_id.parquet")
    mtxt = f"log10 MAE = {st['lmae']:.3f}\nMAPE = {st['mape']:.1f}%\n$R^2$ = {st['r2']:.3f}\n5-cl ACC = {st['acc5']:.1f}%"
    plot_parity(ax_a, mt, mp, C["regressor"], mtxt, title=f"Unseen ID (ConvNeXt-IN22k, n={st['n']})", s=16)

    # --- Panel B: 5-fold pooled Unseen Substrate LOEO Parity (winner: ConvNeXt-T IN-22k, n=100) ---
    ax_b = fig.add_subplot(gs_top[0, 1])
    mt, mp, _, _, st = load_pooled_parity("LOEO_convnextIN22k_test_id.parquet")
    mtxt = f"log10 MAE = {st['lmae']:.3f}\nMAPE = {st['mape']:.1f}%\n$R^2$ = {st['r2']:.3f}\n5-cl ACC = {st['acc5']:.1f}%"
    plot_parity(ax_b, mt, mp, C["real"], mtxt, title=f"Unseen LOEO (ConvNeXt-IN22k, n={st['n']})", s=16)

    # --- Panel C: Zero-Shot OOD Test-B 5-Fold Ensemble Parity (winner: ConvNeXt-D3 photo, n=153) ---
    ax_c = fig.add_subplot(gs_top[0, 2])
    mt_b, mp_b, ct_b, cp_b, st_b = load_pooled_parity("ID_convnextD3_photo_test_b.parquet")
    mtxt = f"log10 MAE = {st_b['lmae']:.3f}\nMAPE = {st_b['mape']:.1f}%\n$R^2$ = {st_b['r2']:.3f}\n5-cl ACC = {st_b['acc5']:.1f}%"
    plot_parity(ax_c, mt_b, mp_b, C["ood"], mtxt, title=f"OOD Test-B (ConvNeXt-D3 photo, n={st_b['n']})", lim=(0.45, 78.0), s=14)

    # --- Panel D: OOD Test-B 5-Class Confusion Matrix ---
    ax_d = fig.add_subplot(gs_bot[0, 0])
    cm = np.zeros((5, 5), dtype=np.float64)
    for t_i, p_i in zip(ct_b, cp_b):
        cm[t_i, p_i] += 1.0
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    plot_confmat(
        ax_d, cm_norm, CLASS5_MG_LABELS, cmap_key="ood",
        title=f"OOD Test-B 5-class (ACC = {st_b['acc5']:.1f}%)", show_cbar=True,
    )
    ax_d.tick_params(axis="both", labelsize=6.6)
    for r in range(5):
        for c in range(5):
            val = cm_norm[r, c]
            if val >= 0.04:
                ax_d.text(
                    c, r, f"{val*100:.0f}", ha="center", va="center",
                    fontsize=6.6, fontweight="bold" if r == c else "regular",
                    color=("white" if val > 0.50 else C["ink"]),
                )

    # --- Panel E: Mechanistic Scale-Response Curve (cohesive muted palette) ---
    ax_e = fig.add_subplot(gs_bot[0, 1])
    style_open_axes(ax_e, ygrid=True)
    ax_e.set_box_aspect(1)
    scale_runs = [
        ("stageA_id_fold_0_convnextD3_none",         "none",         C["c_coral"],   "-"),
        ("stageA_id_fold_0_convnextD3_standard",     "standard",     C["c_navy"],    "-"),
        ("stageA_id_fold_0_convnextD3_photo_gray",   "photo-gray",   C["c_teal"],    "-"),
        ("stageA_id_fold_0_convnextD3_scale_mild",   "scale mild",   C["c_violet"],  "--"),
        ("stageA_id_fold_0_convnextD3_scale_strong", "scale strong", C["c_emerald"], "--"),
    ]
    xs_ref = np.linspace(-0.24, 0.23, 60)
    ax_e.plot(xs_ref, 3.0 * xs_ref, color="#AEB8C2", lw=0.75, ls=":", zorder=1)
    ax_e.plot(xs_ref, 2.0 * xs_ref, color="#8A96A3", lw=0.75, ls="--", zorder=1)
    ax_e.axhline(0.0, color="#6B7785", lw=0.75, ls="-.", zorder=1)
    ax_e.axvline(0.0, color=C["grid"], lw=0.6, ls=":", zorder=1)

    for rn, lbl, col, ls in scale_runs:
        sjson = json.loads((RUNS / rn / "summary.json").read_text())
        sr = sjson["scale_response"]["test_id"]
        scales = sr["scales"]
        ps = sr["per_scale"]
        ref_y = ps["1.00"]["mean_log10_pred"]
        xs = [np.log10(s) for s in scales]
        ys = [ps[f"{s:.2f}"]["mean_log10_pred"] - ref_y for s in scales]
        beta = sr["narrow_scale_slope"]
        ax_e.plot(xs, ys, marker="o", ms=2.8, color=col, lw=1.35, ls=ls,
                  label=f"{lbl} ($\\beta$={beta:+.2f})", zorder=3)

    ax_e.text(-0.105, -0.42, r"$\beta=3$", fontsize=6.0, color=C["muted"], ha="left", va="bottom")
    ax_e.text(0.185, 0.415, r"$\beta=2$", fontsize=6.0, color=C["muted"], ha="right", va="top",
              bbox=dict(fc="white", ec="none", pad=0.30, alpha=0.9), zorder=6)
    ax_e.text(0.218, -0.045, r"$\beta=0$ (scale-free)", fontsize=5.8, color=C["muted"], ha="right", va="top")

    ax_e.set_xlim(-0.24, 0.23)
    ax_e.set_ylim(-0.46, 0.49)
    ax_e.set_xlabel("log10 zoom factor s", fontsize=7.6)
    ax_e.set_ylabel(r"$\Delta$ log10 mass [dex]", fontsize=7.6)
    ax_e.set_title("Mechanistic scale-response probe", fontsize=8.0, pad=6)
    leg_e = ax_e.legend(loc="upper left", fontsize=5.6, handlelength=1.35, borderpad=0.28, labelspacing=0.20)
    style_legend(leg_e)

    # --- Panel F: 5-Fold Pooled Backbone x Pretraining Dumbbell Ladder ---
    ax_f = fig.add_subplot(gs_bot[0, 2])
    style_open_axes(ax_f, ygrid=False, xgrid=True)
    ax_f.set_box_aspect(1)

    c2 = d["stageC2_5fold"]

    def _entry_5f(lbl, grp_key):
        g = c2[grp_key]
        id_m, tb_m = g["test_id"], g["test_b"]
        return dict(
            label=lbl,
            id_val=id_m["log10_MAE"],
            id_lo=id_m["log10_MAE"] - id_m["ci95"]["log10_MAE_ci95"][0],
            id_hi=id_m["ci95"]["log10_MAE_ci95"][1] - id_m["log10_MAE"],
            tb_ens=tb_m["ensemble"]["log10_MAE"],
        )

    def _entry_f0(lbl, bucket, rn):
        r = d[bucket][rn]
        return dict(
            label=lbl,
            id_val=r["test_id"]["ant_median"]["log10_MAE"],
            id_lo=0.0, id_hi=0.0,
            tb_ens=r["test_b"]["ant_median"]["log10_MAE"],
        )

    entries = [
        _entry_f0("Scratch-CNN GAP (f0)", "stageC1", "stageC1_id_fold_0_wolo_cnn_gap_log_huber"),
        _entry_5f("Scratch-CNN",          "ID_woloCNN"),
        _entry_f0("ResNet-18 (f0)",       "stageC1", "stageC1_id_fold_0_resnet18_log_huber"),
        _entry_5f("EffNet-B0 (IN-1k)",    "ID_effnetB0"),
        _entry_5f("ConvNeXt-T (IN-22k)",  "ID_convnextIN22k"),
        _entry_5f("ViT-S (IN-21k)",       "ID_vitIN21k"),
        _entry_5f("ViT-S (DINOv3)",       "ID_vitD3_std"),
        _entry_5f("ConvNeXt-T (D3, std)", "ID_convnextD3_std"),
        _entry_5f("ConvNeXt-T (D3, photo)", "ID_convnextD3_photo"),
    ]
    y_pos = np.arange(len(entries))

    dy = 0.14
    for yi, e in zip(y_pos, entries):
        ax_f.plot([e["id_val"], e["tb_ens"]], [yi + dy, yi - dy], color="#C4CED8", lw=1.15, zorder=1)
        if e["id_lo"] > 0:
            ax_f.errorbar(
                e["id_val"], yi + dy, xerr=[[e["id_lo"]], [e["id_hi"]]],
                fmt="none", ecolor=C["val"], elinewidth=0.95, capsize=1.5, zorder=2,
            )

    ax_f.scatter([e["id_val"] for e in entries], y_pos + dy, s=32, marker="o", color=C["val"],
                 edgecolor=C["ink"], lw=0.45, label="Unseen ID (95% CI)", zorder=3)
    ax_f.scatter([e["tb_ens"] for e in entries], y_pos - dy, s=30, marker="D", color=C["navy"],
                 edgecolor="white", lw=0.50, label="OOD Test-B (ens)", zorder=4)

    ax_f.set_yticks(y_pos)
    ax_f.set_yticklabels([e["label"] for e in entries], fontsize=6.1)
    ax_f.set_xlim(0.04, 0.285)
    ax_f.set_xticks([0.05, 0.10, 0.15, 0.20, 0.25])
    ax_f.set_xlabel("Ant-median log10 MAE [dex]", fontsize=7.6)
    ax_f.set_title("Backbone × pretraining ladder", fontsize=8.0, pad=6)
    leg_f = ax_f.legend(loc="upper right", fontsize=5.8, handletextpad=0.35, borderpad=0.28)
    style_legend(leg_f)

    for ext in ("png", "pdf"):
        outp = OUT_DIR / f"Fig3_Results_Scale.{ext}"
        fig.savefig(outp, dpi=350, facecolor="white")
        print("Saved:", outp)
    plt.close(fig)


# =============================================================================
# FIGURE 5: Human Scorers vs WOLO (5-Fold Pooled + Representative Cutouts)
# =============================================================================
def pick_sample_strips(master_df, handles):
    run_dir = RUNS / "stageA_id_fold_0_convnextD3_photo_gray"
    correct_items, error_items = [], []

    for ds_name, split_file, tag in [
        ("multicamants", "preds_test_id.parquet", "ID"),
        ("test_b",       "preds_test_b.parquet",  "Test-B"),
        ("test_a",       "preds_test_a.parquet",  "Test-A"),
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


def _group_to_fig5(d, grp_key):
    g = d["stageC2_5fold"][grp_key]
    id_m, b_m, a_m = g["test_id"], g["test_b"], g["test_a"]
    out = {
        "test_id": dict(f_acc=id_m["acc5_1frame"], f_mape=id_m["mape_1frame"],
                        a_acc=id_m["acc5_ant"], a_mape=id_m["MAPE"]),
        "test_b":  dict(f_acc=b_m["acc5_1frame_mean"], f_mape=b_m["mape_1frame_mean"],
                        a_acc=b_m["ensemble"]["acc5_ant"], a_mape=b_m["ensemble"]["MAPE"]),
        "test_a":  dict(f_acc=a_m["acc5_1frame_mean"], f_mape=a_m["mape_1frame_mean"],
                        a_acc=a_m["ensemble"]["acc5_ant"], a_mape=a_m["ensemble"]["MAPE"]),
    }
    out["mix"] = {
        k: float(np.mean([out[s][k] for s in ("test_id", "test_b", "test_a")]))
        for k in ("f_acc", "f_mape", "a_acc", "a_mape")
    }
    return out


def _5class_to_fig5(d):
    c5 = d["stageE_5class"]["convnextD3_5fold"]
    out = {}
    for sp in ("test_id", "test_b", "test_a"):
        out[sp] = dict(
            f_acc=c5[sp]["frame_acc_mean"],
            f_mape=c5[sp]["frame_MAPE_mean"],
            a_acc=c5[sp]["ant_acc_mean"],
            a_mape=c5[sp]["frame_MAPE_mean"],
        )
    out["mix"] = {
        k: float(np.mean([out[s][k] for s in ("test_id", "test_b", "test_a")]))
        for k in ("f_acc", "f_mape", "a_acc", "a_mape")
    }
    return out


def make_fig5(d):
    apply_wolo_rc()
    master_df = pd.read_parquet(ROOT / "data_cache" / "master_index.parquet")
    handles = {k: open(v, "rb") for k, v in ARCHIVE_PATHS.items()}

    m_scratch = _group_to_fig5(d, "ID_woloCNN")
    m_5cl     = _5class_to_fig5(d)
    m_photo   = _group_to_fig5(d, "ID_convnextD3_photo")
    m_std     = _group_to_fig5(d, "ID_convnextD3_std")

    col_labels = [
        "Scratch-\nCNN\n(1-fr)",
        "ConvNeXt-\nD3\n(5-cl 1-fr)",
        "ConvNeXt-\nD3\n(photo 1-fr)",
        "ConvNeXt-\nD3\n(photo trk)",
        "ConvNeXt-\nD3\n(std trk)",
        "Human\nscorers",
    ]
    model_series = [
        (m_scratch, "f"),
        (m_5cl,     "f"),
        (m_photo,   "f"),
        (m_photo,   "a"),
        (m_std,     "a"),
    ]

    h_acc  = dict(avg=39.8, sd=10.2, exp=45.3, non=37.6)
    h_mape = dict(avg=114.8, sd=52.8,  exp=93.4,  non=126.6)

    fig = plt.figure(figsize=(8.2, 6.45), facecolor="white")
    outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.06, 1.02],
        hspace=0.44, left=0.075, right=0.985, top=0.878, bottom=0.068,
    )

    panel_tag(fig, 0.012, 0.922, "A")
    panel_tag(fig, 0.506, 0.922, "B")
    panel_tag(fig, 0.012, 0.460, "C")
    panel_tag(fig, 0.506, 0.460, "D")

    # Single unified centered top legend strip
    h_all = [
        mlines.Line2D([], [], color="none", marker="o", ms=5.4, mfc=C["val"], mec=C["ink"], mew=0.45, label="Unseen ID"),
        mlines.Line2D([], [], color="none", marker="o", ms=5.4, mfc=C["ood"], mec=C["ink"], mew=0.45, label="OOD Test-B"),
        mlines.Line2D([], [], color="none", marker="o", ms=5.4, mfc=C["navy"], mec=C["ink"], mew=0.45, label="OOD Test-A"),
        mlines.Line2D([], [], color="none", marker="D", ms=4.8, mfc=C["ink"], mec="white", mew=0.45, label="Survey mix"),
        mlines.Line2D([], [], color="none", marker="o", ms=5.4, mfc=C["expert"], mec=C["ink"], mew=0.45, label="Expert"),
        mlines.Line2D([], [], color="none", marker="o", ms=5.4, mfc=C["average"], mec=C["ink"], mew=0.45, label="All humans (±SD)"),
        mlines.Line2D([], [], color="none", marker="o", ms=5.4, mfc=C["nonexpert"], mec=C["ink"], mew=0.45, label="Non-expert"),
    ]
    leg_top = fig.legend(
        handles=h_all, loc="upper center", bbox_to_anchor=(0.53, 0.984),
        ncol=7, fontsize=6.1, handletextpad=0.18, columnspacing=0.75, borderpad=0.35,
    )
    style_legend(leg_top)

    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.24)

    for p_idx, (metric_key, ylabel, ylim, yticks, title_txt, h_dict) in enumerate([
        ("acc",  "5-class accuracy [%]", (0.0, 103.0), [0, 25, 50, 75, 100], "5-class accuracy: WOLO vs. human scorers", h_acc),
        ("mape", "MAPE [%]",         (0.0, 180.0), [0, 30, 60, 90, 120, 150, 180],"MAPE: WOLO vs. human scorers",             h_mape),
    ]):
        ax = fig.add_subplot(gs_top[0, p_idx])
        style_open_axes(ax, ygrid=True)
        ax.tick_params(axis="y", direction="out", length=3.5, width=0.65)
        ax.tick_params(axis="x", direction="out", length=3.0, width=0.65)

        ax.axhline(h_dict["exp"], color=C["expert"], lw=0.95, ls="--", alpha=0.82, zorder=1)
        if metric_key == "acc":
            ax.text(
                0.015, h_dict["exp"] - 2.5,
                f"Human expert ({h_dict['exp']:.1f}%)",
                fontsize=6.0, fontweight="bold", color=C["expert"], ha="left", va="top",
                transform=ax.get_yaxis_transform(),
            )
        else:
            ax.text(
                0.015, h_dict["exp"] + 3.8,
                f"Human expert ({h_dict['exp']:.1f}%)",
                fontsize=6.0, fontweight="bold", color=C["expert"], ha="left", va="bottom",
                transform=ax.get_yaxis_transform(),
            )

        x_ds_off = [-0.21, -0.07, +0.07]
        x_mix_off = +0.21
        for xi, (m_dict, mode) in enumerate(model_series):
            k_full = f"{mode}_{metric_key}"
            vals = [m_dict[sp][k_full] for sp in ("test_id", "test_b", "test_a")]
            cols = [C["val"], C["ood"], C["navy"]]
            for dx, v, col in zip(x_ds_off, vals, cols):
                ax.scatter(xi + dx, v, s=38, color=col, edgecolor=C["ink"], lw=0.45, zorder=4)
            vmix = m_dict["mix"][k_full]
            ax.scatter(xi + x_mix_off, vmix, s=34, marker="D", color=C["ink"], edgecolor="white", lw=0.50, zorder=5)

        xh = 5.0
        ax.errorbar(
            xh, h_dict["avg"], yerr=h_dict["sd"], fmt="o", ms=6.0,
            color=C["average"], mec=C["ink"], mew=0.50,
            ecolor=C["ink"], elinewidth=1.0, capsize=3.2, zorder=4,
        )
        ax.scatter(xh - 0.22, h_dict["exp"], s=38, color=C["expert"], edgecolor=C["ink"], lw=0.45, zorder=5)
        ax.scatter(xh + 0.22, h_dict["non"], s=38, color=C["nonexpert"], edgecolor=C["ink"], lw=0.45, zorder=5)

        ax.set_xlim(-0.55, 5.55)
        ax.set_ylim(ylim)
        ax.set_yticks(yticks)
        ax.set_xticks(range(6))
        ax.set_xticklabels(col_labels, fontsize=6.2, ha="center", linespacing=1.08)
        ax.set_ylabel(ylabel, fontsize=8.0)
        ax.set_title(title_txt, fontsize=8.1, pad=6)

    correct_items, error_items = pick_sample_strips(master_df, handles)
    for h in handles.values():
        h.close()

    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.14)
    for b_idx, (items, title, border_col) in enumerate([
        (correct_items, "Accurately estimated single frames (ConvNeXt-D3 photo)", C["synth"]),
        (error_items,   "Misestimated single frames (occlusion / pose / blur)",   C["expert"]),
    ]):
        sub_box = gs_bot[0, b_idx]
        ax_hdr = fig.add_subplot(sub_box)
        ax_hdr.axis("off")
        ax_hdr.set_title(title, fontsize=7.8, fontweight="bold", pad=10, color=C["ink"])

        inner_grid = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=sub_box, hspace=0.52, wspace=0.10)
        for idx, it in enumerate(items[:6]):
            ax_im = fig.add_subplot(inner_grid[idx // 3, idx % 3])
            ax_im.imshow(it["img"])
            ax_im.set_xticks([])
            ax_im.set_yticks([])
            for sp in ax_im.spines.values():
                sp.set_edgecolor(border_col)
                sp.set_linewidth(1.15)
            ax_im.set_title(f"{it['tag']} · c{it['c5_t']}→c{it['c5_p']}", fontsize=6.2, fontweight="bold", pad=2.5, color=C["ink"])
            ax_im.set_xlabel(f"GT {it['m_t']:.1f} · pred {it['m_p']:.1f} mg", fontsize=5.9, labelpad=2.0, color=C["ink"])

    for ext in ("png", "pdf"):
        outp = OUT_DIR / f"Fig5_Human_vs_WOLO.{ext}"
        fig.savefig(outp, dpi=350, facecolor="white")
        print("Saved:", outp)
    plt.close(fig)


if __name__ == "__main__":
    metrics = json.loads(METRICS_JSON.read_text())
    make_fig3(metrics)
    make_fig5(metrics)
