"""
Figure 4 (Modern Cohesive WOLO Publication Style):
  (A) Split-protocol diagnostic (within-individual temporal vs. individual-disjoint) & LMO interpolation
  (B) Synthetic data augmentation ablation (replicAnt) across unseen-substrate LOEO & OOD Test-B
  (C) Multi-frame track aggregation (k = 1, 5, 20, 50, all) & 3-camera synchronous agreement
  (D) Colony-level mass-frequency distribution recovery on wild OOD Test-B (n = 153 foragers)
"""
import json
import sys
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\Users\Legos\dev\WOLO")
sys.path.insert(0, str(ROOT))
from wolo_v2.wolo_style import C, apply_wolo_rc, panel_tag, style_legend, style_open_axes

METRICS_JSON = ROOT / "SUBMISSION_V2" / "tables" / "all_paper_metrics.json"
POOLED_DIR = ROOT / "SUBMISSION_V2" / "tables" / "pooled_ant_preds"
OUT_DIR = ROOT / "SUBMISSION_V2" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_fig4():
    apply_wolo_rc()
    d = json.loads(METRICS_JSON.read_text())

    fig = plt.figure(figsize=(8.0, 6.0), facecolor="white")
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.0, 1.0], width_ratios=[1.0, 1.0],
        hspace=0.42, wspace=0.28,
        left=0.082, right=0.978, top=0.925, bottom=0.095,
    )

    panel_tag(fig, 0.012, 0.975, "A")
    panel_tag(fig, 0.512, 0.975, "B")
    panel_tag(fig, 0.012, 0.478, "C")
    panel_tag(fig, 0.512, 0.478, "D")

    # =========================================================================
    # PANEL A: Split-Protocol Diagnostic & LMO Continuous Interpolation
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    style_open_axes(ax_a, ygrid=True)

    temp_cn = d["stageE_temporal_leakage"]["convnextD3_5fold"]
    temp_w = d["stageE_temporal_leakage"]["woloCNN_fold0"]
    lmo_cn = d["stageE"]["stageE_lmo_convnext_tiny_dinov3_synth_none"]["test_id"]["ant_median"]["log10_MAE"]
    lmo_vit = d["stageE"]["stageE_lmo_vit_small_dinov3_synth_none"]["test_id"]["ant_median"]["log10_MAE"]
    lmo_w = d["stageE"]["stageE_lmo_wolo_cnn_synth_none"]["test_id"]["ant_median"]["log10_MAE"]

    w = 0.34
    x_leak = np.array([0.0, 1.05])
    seen_vals = [temp_cn["seen_track_mae_mean"], temp_w["seen_track_mae_mean"]]
    seen_sd = [temp_cn["seen_track_mae_sd"], 0.0]
    unseen_vals = [temp_cn["unseen_track_mae_mean"], temp_w["unseen_track_mae_mean"]]
    unseen_sd = [temp_cn["unseen_track_mae_sd"], 0.0]

    ax_a.bar(
        x_leak - w / 2, seen_vals, width=w,
        color=C["nonexpert"], edgecolor=C["spine"], lw=0.65,
        label="Temporal split (seen ants)", zorder=3,
    )
    ax_a.bar(
        x_leak + w / 2, unseen_vals, width=w,
        color=C["expert"], edgecolor=C["spine"], lw=0.65,
        label="Disjoint ID (unseen ants)", zorder=3,
    )
    ax_a.errorbar(x_leak[0] - w / 2, seen_vals[0], yerr=seen_sd[0], fmt="none",
                  ecolor=C["ink"], elinewidth=0.85, capsize=2.5, zorder=4)
    ax_a.errorbar(x_leak[0] + w / 2, unseen_vals[0], yerr=unseen_sd[0], fmt="none",
                  ecolor=C["ink"], elinewidth=0.85, capsize=2.5, zorder=4)

    ax_a.axvline(1.78, color="#B5BFC9", lw=0.80, ls="--", zorder=2)

    x_lmo = np.array([2.45, 3.25, 4.05])
    lmo_vals = [lmo_cn, lmo_vit, lmo_w]
    ax_a.bar(
        x_lmo, lmo_vals, width=0.52,
        color=C["regressor"], edgecolor=C["spine"], lw=0.65,
        label="LMO unseen mass bins", zorder=3,
    )

    ratio_cn = temp_cn["pooled_track_ratio"]
    ratio_w = temp_w["pooled_track_ratio"]

    y_br1 = unseen_vals[0] + unseen_sd[0] + 0.009
    ax_a.plot(
        [x_leak[0] - w / 2, x_leak[0] - w / 2, x_leak[0] + w / 2, x_leak[0] + w / 2],
        [y_br1 - 0.004, y_br1, y_br1, y_br1 - 0.004],
        color=C["spine"], lw=0.70,
    )
    ax_a.text(x_leak[0], y_br1 + 0.003, f"{ratio_cn:.2f}× error", ha="center", va="bottom",
              fontsize=6.5, fontweight="bold", color=C["expert"])

    y_br2 = unseen_vals[1] + 0.009
    ax_a.plot(
        [x_leak[1] - w / 2, x_leak[1] - w / 2, x_leak[1] + w / 2, x_leak[1] + w / 2],
        [y_br2 - 0.004, y_br2, y_br2, y_br2 - 0.004],
        color=C["spine"], lw=0.70,
    )
    ax_a.text(x_leak[1], y_br2 + 0.003, f"{ratio_w:.2f}× error", ha="center", va="bottom",
              fontsize=6.5, fontweight="bold", color=C["expert"])

    for xi, vi in zip(x_lmo, lmo_vals):
        ax_a.text(xi, vi + 0.003, f"{vi:.3f}", ha="center", va="bottom", fontsize=6.3, color=C["ink"])

    ax_a.text(0.52, 0.152, "Frame vs. individual split", ha="center", va="top",
              fontsize=6.4, style="italic", color=C["muted"])
    ax_a.text(3.25, 0.152, r"LMO interpolation ($R^2 > 0.95$)", ha="center", va="top",
              fontsize=6.4, style="italic", color=C["muted"])

    ax_a.set_xticks([0.0, 1.05, 2.45, 3.25, 4.05])
    ax_a.set_xticklabels(["ConvNeXt-D3\n(5-fold)", "Scratch-CNN\n(fold 0)", "ConvNeXt\nD3", "ViT-S\nD3", "Scratch\nCNN"], fontsize=6.3)
    ax_a.set_ylim(0.0, 0.162)
    ax_a.set_yticks([0.0, 0.03, 0.06, 0.09, 0.12, 0.15])
    ax_a.set_ylabel("Ant-median log10 MAE [dex]")
    ax_a.set_title("Split strategy & mass interpolation", pad=6)
    leg_a = ax_a.legend(loc="upper right", bbox_to_anchor=(0.99, 0.87), fontsize=5.8,
                        borderpad=0.30, handletextpad=0.35)
    style_legend(leg_a)

    # =========================================================================
    # PANEL B: Synthetic Data Augmentation Ablation (replicAnt)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    style_open_axes(ax_b, ygrid=True)

    def _mae(bucket, rn, sp):
        return d[bucket][rn][sp]["ant_median"]["log10_MAE"]

    regimes = [
        ("Real\nonly",      _mae("stageA", "stageA_loeo_loeo_dry-leaves_convnextD3_standard", "test_id"),
                            _mae("stageA", "stageA_id_fold_0_convnextD3_standard", "test_b")),
        ("+Synth\nsimple",  _mae("stageD", "stageD_loeo_dry-leaves_convnextD3_synth_simple", "test_id"),
                            _mae("stageD", "stageD_id_fold_0_convnextD3_synth_simple", "test_b")),
        ("+Synth\nstandard",_mae("stageD", "stageD_loeo_dry-leaves_convnextD3_synth_standard", "test_id"),
                            _mae("stageD", "stageD_id_fold_0_convnextD3_synth_standard", "test_b")),
        ("+Synth\nall",     _mae("stageD", "stageD_loeo_dry-leaves_convnextD3_synth_all", "test_id"),
                            _mae("stageD", "stageD_id_fold_0_convnextD3_synth_all", "test_b")),
        ("Synth\nonly",     _mae("stageD", "stageD_id_fold_0_convnextD3_synth_only_all", "test_id"),
                            _mae("stageD", "stageD_id_fold_0_convnextD3_synth_only_all", "test_b")),
    ]
    x_reg = np.arange(len(regimes)) * 1.24
    loeo_v = [r[1] for r in regimes]
    tb_v = [r[2] for r in regimes]
    bw = 0.34
    gap = 0.06

    ax_b.bar(x_reg[:4] - bw / 2 - gap / 2, loeo_v[:4], width=bw, color=C["synth"], edgecolor=C["spine"], lw=0.65,
             label="Unseen substrate LOEO (dry leaves)", zorder=3)
    ax_b.bar(x_reg[4] - bw / 2 - gap / 2, loeo_v[4], width=bw, color=C["val"], edgecolor=C["spine"], lw=0.65,
             hatch="///", label="Zero-shot unseen ID (fold 0)", zorder=3)
    ax_b.bar(x_reg + bw / 2 + gap / 2, tb_v, width=bw, color=C["ood"], edgecolor=C["spine"], lw=0.65,
             label="OOD Test-B (foraging trail)", zorder=3)

    ax_b.axhline(loeo_v[0], color=C["synth"], lw=0.75, ls=":", alpha=0.80, zorder=2)
    ax_b.axhline(tb_v[0], color=C["ood"], lw=0.75, ls=":", alpha=0.80, zorder=2)

    lbl_bg = dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.92)
    for xi, (vl, vb) in zip(x_reg, zip(loeo_v, tb_v)):
        ax_b.text(xi - bw / 2 - gap / 2, vl + 0.008, f"{vl:.3f}", ha="center", va="bottom",
                  fontsize=5.3, color=C["ink"], bbox=lbl_bg, zorder=6)
        ax_b.text(xi + bw / 2 + gap / 2, vb + 0.008, f"{vb:.3f}", ha="center", va="bottom",
                  fontsize=5.3, color=C["ink"], bbox=lbl_bg, zorder=6)

    ax_b.text(x_reg[4], 0.372, "Zero-shot\n(0 real imgs)", ha="center", va="bottom",
              fontsize=5.7, style="italic", color=C["muted"])

    ax_b.set_xticks(x_reg)
    ax_b.set_xticklabels([r[0] for r in regimes], fontsize=6.4)
    ax_b.set_xlim(-0.65, x_reg[-1] + 0.72)
    ax_b.set_ylim(0.0, 0.455)
    ax_b.set_yticks([0.0, 0.10, 0.20, 0.30, 0.40])
    ax_b.set_ylabel("Ant-median log10 MAE [dex]")
    ax_b.set_title("Synthetic augmentation ablation (replicAnt)", pad=6)
    leg_b = ax_b.legend(loc="upper left", fontsize=5.8, borderpad=0.30, handletextpad=0.35)
    style_legend(leg_b)

    # =========================================================================
    # PANEL C: Multi-Frame Aggregation (k = 1, 5, 20, 50, all) & 3-Cam Sync
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0])
    style_open_axes(ax_c, ygrid=True)

    ks_labels = ["1", "5", "20", "50", "all"]
    ks_x = np.array([1.0, 5.0, 20.0, 50.0, 220.0])

    series_c = [
        ("ID_convnextD3_photo", "test_b",  "ConvNeXt-D3 photo (OOD Test-B)", C["ood"],       "o", "-"),
        ("ID_convnextD3_photo", "test_id", "ConvNeXt-D3 photo (unseen ID)",  C["regressor"], "s", "-"),
        ("ID_convnextD3_std",   "test_b",  "ConvNeXt-D3 std (OOD Test-B)",   C["expert"],    "^", "--"),
        ("ID_vitD3_std",        "test_id", "ViT-S-D3 std (unseen ID)",       C["onehot"],    "D", ":"),
    ]
    for grp, sp, lbl, col, mk, ls in series_c:
        evk = d["stageC2_5fold"][grp][sp]["error_vs_k_frames"]
        means = np.array([evk[k]["mean"] for k in ks_labels])
        sds = np.array([evk[k]["sd"] for k in ks_labels])
        ax_c.plot(ks_x, means, color=col, lw=1.45, ls=ls, marker=mk, ms=4.2,
                  mec=C["ink"], mew=0.40, label=lbl, zorder=4)
        if grp == "ID_convnextD3_photo" and sp == "test_b":
            ax_c.fill_between(ks_x, means - sds, means + sds, color=col, alpha=0.18, lw=0, zorder=2)
        elif grp == "ID_convnextD3_std" and sp == "test_b":
            ax_c.fill_between(ks_x, means - sds, means + sds, color=col, alpha=0.09, lw=0, zorder=1)

    ax_c.axvline(20.0, color="#B5BFC9", lw=0.75, ls=":", zorder=1)
    ax_c.text(
        18.0, 0.168, "k = 20 frames (~0.7 s)\n94% of full-track gain",
        fontsize=5.8, color=C["ink"], ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#CBD3DC", lw=0.55, alpha=0.98),
        zorder=7,
    )

    sync_d = d["stageC2_5fold"]["ID_convnextD3_std"]["test_id"]["cross_camera_sync"]
    r_do = sync_d["DSLR_vs_OAK-D"]["pearson_r_log10"]
    r_co = sync_d["C920_vs_OAK-D"]["pearson_r_log10"]
    r_cd = sync_d["C920_vs_DSLR"]["pearson_r_log10"]
    sync_txt = f"3-cam sync (ConvNeXt-D3 std, N≈980k)\nDSLR–OAK-D r = {r_do:.3f}\nC920–OAK-D r = {r_co:.3f} · C920–DSLR r = {r_cd:.3f}"
    ax_c.text(
        0.50, 0.04, sync_txt, transform=ax_c.transAxes, fontsize=5.6,
        va="bottom", ha="center", zorder=8,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#CBD3DC", lw=0.55, alpha=0.98),
    )

    ax_c.set_xscale("log")
    ax_c.set_xticks(ks_x)
    ax_c.set_xticklabels(["1", "5", "20", "50", "all"], fontsize=6.9)
    ax_c.xaxis.set_minor_locator(plt.NullLocator())
    ax_c.set_xlim(0.75, 340.0)
    ax_c.set_ylim(0.015, 0.285)
    ax_c.set_yticks([0.05, 0.10, 0.15, 0.20, 0.25])
    ax_c.set_xlabel("Aggregated frames per track [k]")
    ax_c.set_ylabel("log10 MAE [dex] (5-fold mean ± SD)")
    ax_c.set_title("Track aggregation & 3-camera agreement", pad=6)
    leg_c = ax_c.legend(loc="upper right", fontsize=5.5, borderpad=0.28,
                        borderaxespad=0.45, handletextpad=0.35)
    style_legend(leg_c)
    leg_c.set_zorder(9)

    # =========================================================================
    # PANEL D: OOD Test-B Colony Mass-Frequency Distribution Recovery
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    style_open_axes(ax_d, ygrid=True)

    tb_df = pd.read_parquet(POOLED_DIR / "ID_convnextD3_photo_test_b.parquet")
    m_true = tb_df["mass_mg"].to_numpy(dtype=np.float64)
    m_pred = tb_df["pred_mg"].to_numpy(dtype=np.float64)
    ens_m = d["stageC2_5fold"]["ID_convnextD3_photo"]["test_b"]["ensemble"]
    ks_res = stats.ks_2samp(np.log10(m_true), np.log10(m_pred))

    bins = np.logspace(np.log10(0.45), np.log10(62.0), 18)
    c_true, _, _ = ax_d.hist(
        m_true, bins=bins, color=C["real"], alpha=0.42, edgecolor=C["real"], lw=0.90,
        label=f"Ground truth (n={len(m_true)})", zorder=2,
    )
    c_pred, _, _ = ax_d.hist(
        m_pred, bins=bins, histtype="step", color=C["ood"], lw=1.80,
        label="WOLO (ConvNeXt-D3 photo)", zorder=4,
    )
    ymax_d = int(np.ceil(max(c_true.max(), c_pred.max()) * 1.18 / 5.0) * 5)
    ax_d.hist(
        m_pred, bins=bins, color=C["ood"], alpha=0.20, edgecolor="none", zorder=3,
    )

    med_t = float(np.median(m_true))
    med_p = float(np.median(m_pred))
    ax_d.axvline(med_t, color=C["real"], lw=1.0, ls="--", zorder=5)
    ax_d.axvline(med_p, color=C["accent"], lw=1.0, ls=":", zorder=5)

    stat_txt = (
        f"$W_1$ = {ens_m['wasserstein_log10']:.3f} dex\n"
        f"KS = {ens_m['ks_stat']:.3f} ($p$ = {ks_res.pvalue:.2f})\n"
        f"Total biomass err = {ens_m['total_biomass_err_pct']:+.1f}%\n"
        f"Median: {med_t:.1f} vs. {med_p:.1f} mg"
    )
    ax_d.text(
        0.03, 0.72, stat_txt, transform=ax_d.transAxes, fontsize=5.9,
        va="top", ha="left", zorder=10,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#CBD3DC", lw=0.55, alpha=0.98),
    )

    ax_d.set_xscale("log")
    ax_d.set_xlim(0.42, 65.0)
    ax_d.set_xticks([0.5, 1, 2, 5, 10, 20, 40, 60])
    ax_d.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "40", "60"], fontsize=6.9)
    ax_d.xaxis.set_minor_locator(plt.NullLocator())
    ax_d.set_ylim(0, ymax_d)
    ax_d.set_yticks(np.arange(0, ymax_d + 1, 10))
    ax_d.set_xlabel("Worker body mass [mg]")
    ax_d.set_ylabel("Forager count [n]")
    ax_d.set_title("OOD Test-B colony mass distribution recovery", pad=6)
    leg_d = ax_d.legend(loc="upper left", fontsize=5.8, borderpad=0.30, handletextpad=0.35)
    style_legend(leg_d)
    leg_d.set_zorder(10)

    for ext in ("png", "pdf"):
        outp = OUT_DIR / f"Fig4_Diagnostics_Ablations.{ext}"
        fig.savefig(outp, dpi=350, facecolor="white")
        print("Saved:", outp)
    plt.close(fig)


if __name__ == "__main__":
    make_fig4()
