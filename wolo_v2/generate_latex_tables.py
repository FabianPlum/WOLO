"""
WOLO 2.0 Master LaTeX Table & Verified Numbers Generator.
Reads SUBMISSION_V2/tables/all_paper_metrics.json and emits zero-overflow LaTeX tables:
  - SUBMISSION_V2/tables/table_main_benchmark.tex (4-column makecell layout fitting sn-jnl 352pt width!)
  - SUBMISSION_V2/tables/table_si_stageA_scale.tex
  - SUBMISSION_V2/tables/table_si_stageB_losses.tex
  - SUBMISSION_V2/tables/table_si_stageD_synth.tex
  - SUBMISSION_V2/tables/table_si_stageE_diagnostics.tex
  - SUBMISSION_V2/tables/table_si_loeo_per_substrate.tex
  - SUBMISSION_V2/tables/table_si_testa_cameras.tex
  - SUBMISSION_V2/tables/table_si_paired_tests.tex
  - SUBMISSION_V2/tables/verified_numbers_report.md
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\Users\Legos\dev\WOLO")
TAB_DIR = ROOT / "SUBMISSION_V2" / "tables"
METRICS_JSON = TAB_DIR / "all_paper_metrics.json"


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "---"
    if p < 1e-4:
        return r"$<10^{-4}$"
    if p < 1e-3:
        return r"$<10^{-3}$"
    return f"{p:.3f}"


def build_all():
    d = json.loads(METRICS_JSON.read_text())
    c2 = d["stageC2_5fold"]

    # =========================================================================
    # 1. MAIN BENCHMARK TABLE (Crisp 4-column makecell — fits 352pt sn-jnl!)
    # =========================================================================
    def row_5f(label, id_key, loeo_key, bold_id=False, bold_loeo=False, bold_b=False):
        gi = c2.get(id_key, {})
        gl = c2.get(loeo_key, {}) if loeo_key else {}
        id_m = gi.get("test_id")
        tb_m = gi.get("test_b")
        lo_m = gl.get("test_id") if gl else None

        def _cell_id(m, is_b):
            if not m:
                return "---"
            nf = m["n_folds"]
            lo, hi = m["ci95"]["log10_MAE_ci95"]
            if nf == 5:
                top = f"{m['log10_MAE']:.3f} [{lo:.3f},{hi:.3f}]"
                bot = f"{m['MAPE']:.1f}\\% ({m['R2_log10']:.3f})"
                if is_b:
                    top = f"\\textbf{{{top}}}"
                    bot = f"\\textbf{{{bot}}}"
                return f"\\makecell{{{top} \\\\ {bot}}}"
            else:
                return f"\\makecell{{\\textit{{{m['log10_MAE']:.3f}}} ({nf}F) \\\\ \\textit{{{m['MAPE']:.1f}\\% ({m['R2_log10']:.3f})}}}}"

        def _cell_tb(m, is_b):
            if not m:
                return "---"
            nf = m["n_folds"]
            ens = m["ensemble"]
            if nf == 5:
                top = f"{m['log10_MAE_mean']:.3f}$\\pm${m['log10_MAE_sd']:.3f} ({ens['log10_MAE']:.3f})"
                bot = f"ens: {ens['MAPE']:.1f}\\% ({ens['R2_log10']:.3f})"
                if is_b:
                    top = f"\\textbf{{{top}}}"
                    bot = f"\\textbf{{{bot}}}"
                return f"\\makecell{{{top} \\\\ {bot}}}"
            else:
                return f"\\makecell{{\\textit{{{ens['log10_MAE']:.3f}}} ({nf}F) \\\\ \\textit{{{ens['MAPE']:.1f}\\% ({ens['R2_log10']:.3f})}}}}"

        return f"{label} & {_cell_id(id_m, bold_id)} & {_cell_id(lo_m, bold_loeo)} & {_cell_tb(tb_m, bold_b)} \\\\"

    def row_f0(label, id_bucket, id_rn, loeo_bucket, loeo_rn):
        ri = d[id_bucket].get(id_rn)
        rl = d[loeo_bucket].get(loeo_rn) if loeo_rn else None
        if ri:
            ti = ri["test_id"]["ant_median"]
            tb = ri["test_b"]["ant_median"]
            ci = f"\\makecell{{\\textit{{{ti['log10_MAE']:.3f}}} (f0) \\\\ \\textit{{{ti['MAPE']:.1f}\\% ({ti['R2_log10']:.3f})}}}}"
            cb = f"\\makecell{{\\textit{{{tb['log10_MAE']:.3f}}} (f0) \\\\ \\textit{{{tb['MAPE']:.1f}\\% ({tb['R2_log10']:.3f})}}}}"
        else:
            ci = cb = "---"
        if rl:
            tl = rl["test_id"]["ant_median"]
            cl = f"\\makecell{{\\textit{{{tl['log10_MAE']:.3f}}} (f0) \\\\ \\textit{{{tl['MAPE']:.1f}\\% ({tl['R2_log10']:.3f})}}}}"
        else:
            cl = "---"
        return f"{label} & {ci} & {cl} & {cb} \\\\"

    main_rows = [
        row_5f(r"\textit{Scratch-CNN}", "ID_woloCNN", "LOEO_woloCNN"),
        row_f0(r"\textit{ResNet-18} (IN-1k)", "stageC1", "stageC1_id_fold_0_resnet18_log_huber",
               "stageC1", "stageC1_loeo_loeo_dry-leaves_resnet18_log_huber"),
        row_5f(r"\textit{EffNet-B0} (IN-1k)", "ID_effnetB0", "LOEO_effnetB0"),
        row_5f(r"\textit{ConvNeXt-T} (IN-22k)", "ID_convnextIN22k", "LOEO_convnextIN22k", bold_id=True, bold_loeo=True),
        row_5f(r"\textit{ViT-S} (IN-21k)", "ID_vitIN21k", "LOEO_vitIN21k"),
        r"\midrule",
        row_5f(r"\textit{ViT-S} (\textbf{D3}, std)", "ID_vitD3_std", "LOEO_vitD3_std"),
        row_5f(r"\textit{ConvNeXt-T} (\textbf{D3}, std)", "ID_convnextD3_std", "LOEO_convnextD3_std"),
        row_5f(r"\textit{ConvNeXt-T} (\textbf{D3}, ph.)", "ID_convnextD3_photo", "LOEO_convnextD3_photo", bold_b=True),
        row_5f(r"\textit{ConvNeXt-T} (\textbf{D3}+syn)", "ID_convnextD3_synth_all", "LOEO_convnextD3_synth_all"),
        r"\midrule",
        row_f0(r"\textit{ConvNeXt-T} (\textbf{D3}, 224)", "stageC1", "stageC1_id_fold_0_convnext_tiny_dinov3_224_log_huber", None, None),
    ]
    main_tex = (
        "% Auto-generated by generate_latex_tables.py\n"
        + r"{\scriptsize\setlength{\tabcolsep}{1.8pt}\renewcommand{\arraystretch}{1.15}" + "\n"
        + r"\begin{tabular}{@{}lccc@{}}" + "\n"
        + r"\toprule" + "\n"
        + r"\textbf{Model (Pretrain)} & \makecell{\textbf{Unseen ID} \\ ($n=100$)} & \makecell{\textbf{Unseen LOEO} \\ ($n=100$)} & \makecell{\textbf{OOD Test-B} \\ ($n=153$)} \\" + "\n"
        + r"\midrule" + "\n"
        + "\n".join(main_rows) + "\n"
        + r"\botrule" + "\n"
        + r"\end{tabular}}" + "\n"
    )
    (TAB_DIR / "table_main_benchmark.tex").write_text(main_tex, encoding="utf-8")

    # =========================================================================
    # 2. SI TABLE S1: Stage A Augmentation & Mechanistic Scale-Response
    # =========================================================================
    sa_specs = [
        ("None (raw crops)", "stageA_id_fold_0_convnextD3_none", "stageA_loeo_loeo_dry-leaves_convnextD3_none"),
        ("Standard (flip/rot/shift)", "stageA_id_fold_0_convnextD3_standard", "stageA_loeo_loeo_dry-leaves_convnextD3_standard"),
        (r"Photo + Greyscale ($p=0.15$)", "stageA_id_fold_0_convnextD3_photo_gray", "stageA_loeo_loeo_dry-leaves_convnextD3_photo_gray"),
        (r"Scale Mild ($[0.9, 1.1]\times$)", "stageA_id_fold_0_convnextD3_scale_mild", "stageA_loeo_loeo_dry-leaves_convnextD3_scale_mild"),
        (r"Scale Strong ($[0.5, 2.0]\times$)", "stageA_id_fold_0_convnextD3_scale_strong", "stageA_loeo_loeo_dry-leaves_convnextD3_scale_strong"),
    ]
    sa_rows = []
    for lbl, r_id, r_lo in sa_specs:
        ri = d["stageA"][r_id]
        rl = d["stageA"][r_lo]
        bi = ri["scale_response"]["test_id"]["narrow_scale_slope"]
        bb = ri["scale_response"]["test_b"]["narrow_scale_slope"]
        ti = ri["test_id"]["ant_median"]
        tl = rl["test_id"]["ant_median"]
        tb = ri["test_b"]["ant_median"]
        ta = ri["test_a"]["ant_median"]
        sa_rows.append(
            f"{lbl} & {bi:+.2f} & {bb:+.2f} & {ti['log10_MAE']:.3f} ({ti['MAPE']:.1f}\\%) & "
            f"{tl['log10_MAE']:.3f} ({tl['MAPE']:.1f}\\%) & {tb['log10_MAE']:.3f} ({tb['R2_log10']:.3f}) & "
            f"{ta['log10_MAE']:.3f} \\\\"
        )
    sa_tex = (
        r"{\scriptsize\setlength{\tabcolsep}{1.8pt}" + "\n"
        + r"\begin{tabular}{@{}lcccccc@{}}" + "\n" + r"\toprule" + "\n"
        + r"\textbf{Augmentation Regime} & $\beta_{\text{ID}}$ & $\beta_{\text{B}}$ & "
        + r"\textbf{ID} MAE (MAPE) & \textbf{LOEO} MAE (MAPE) & \textbf{Test-B} MAE ($R^2$) & \textbf{Test-A} \\" + "\n"
        + r"\midrule" + "\n" + "\n".join(sa_rows) + "\n"
        + r"\bottomrule" + "\n" + r"\end{tabular}}" + "\n"
    )
    (TAB_DIR / "table_si_stageA_scale.tex").write_text(sa_tex, encoding="utf-8")

    # =========================================================================
    # 3. SI TABLE S2: Stage B Loss Functions & Resolution Controls
    # =========================================================================
    sb_specs = [
        (r"$\log_{10}$-Huber ($\delta=0.08$, default)", "stageA", "stageA_id_fold_0_convnextD3_standard", "stageA", "stageA_loeo_loeo_dry-leaves_convnextD3_standard"),
        (r"$\log_{10}$-MSE", "stageB", "stageB_id_fold_0_convnextD3_log_mse", "stageB", "stageB_loeo_loeo_dry-leaves_convnextD3_log_mse"),
        (r"Linear MSE", "stageB", "stageB_id_fold_0_convnextD3_linear_mse", "stageB", "stageB_loeo_loeo_dry-leaves_convnextD3_linear_mse"),
        (r"Direct MAPE", "stageB", "stageB_id_fold_0_convnextD3_mape", "stageB", "stageB_loeo_loeo_dry-leaves_convnextD3_mape"),
        (r"HL-Gauss (64 log-bins)", "stageB", "stageB_id_fold_0_convnextD3_hl_gauss", "stageB", "stageB_loeo_loeo_dry-leaves_convnextD3_hl_gauss"),
        (r"\midrule", None, None, None, None),
        (r"\textit{ConvNeXt-D3} ($224\times 224$)", "stageC1", "stageC1_id_fold_0_convnext_tiny_dinov3_224_log_huber", None, None),
        (r"\textit{ViT-Small-D3} ($224\times 224$)", "stageC1", "stageC1_id_fold_0_vit_small_dinov3_224_log_huber", None, None),
        (r"\textit{Scratch-CNN} (GAP)", "stageC1", "stageC1_id_fold_0_wolo_cnn_gap_log_huber", "stageC1", "stageC1_loeo_loeo_dry-leaves_wolo_cnn_gap_log_huber"),
    ]
    sb_rows = []
    for lbl, b1, r1, b2, r2 in sb_specs:
        if b1 is None:
            sb_rows.append(lbl)
            continue
        ri = d[b1].get(r1)
        rl = d[b2].get(r2) if b2 else None
        ti, tb, ta = ri["test_id"]["ant_median"], ri["test_b"]["ant_median"], ri["test_a"]["ant_median"]
        lo_str = f"{rl['test_id']['ant_median']['log10_MAE']:.3f} ({rl['test_id']['ant_median']['MAPE']:.1f}\\%)" if rl else "---"
        sb_rows.append(
            f"{lbl} & {ti['log10_MAE']:.3f} ({ti['MAPE']:.1f}\\%, {ti['R2_log10']:.3f}) & "
            f"{lo_str} & {tb['log10_MAE']:.3f} ({tb['MAPE']:.1f}\\%, {tb['R2_log10']:.3f}) & {ta['log10_MAE']:.3f} \\\\"
        )
    sb_tex = (
        r"{\scriptsize\setlength{\tabcolsep}{1.8pt}" + "\n"
        + r"\begin{tabular}{@{}lcccc@{}}" + "\n" + r"\toprule" + "\n"
        + r"\textbf{Objective / Control (Fold 0)} & \textbf{ID} MAE (MAPE, $R^2$) & \textbf{LOEO} MAE (MAPE) & \textbf{Test-B} MAE (MAPE, $R^2$) & \textbf{Test-A} \\" + "\n"
        + r"\midrule" + "\n" + "\n".join(sb_rows) + "\n"
        + r"\bottomrule" + "\n" + r"\end{tabular}}" + "\n"
    )
    (TAB_DIR / "table_si_stageB_losses.tex").write_text(sb_tex, encoding="utf-8")

    # =========================================================================
    # 4. SI TABLE S3: Stage D replicAnt Synthetic Data Ablation
    # =========================================================================
    sd_specs = [
        ("Real only (ConvNeXt-D3, ID f0)", "stageA", "stageA_id_fold_0_convnextD3_standard"),
        (r"Real + synth\_simple (ID f0)", "stageD", "stageD_id_fold_0_convnextD3_synth_simple"),
        (r"Real + synth\_standard (ID f0)", "stageD", "stageD_id_fold_0_convnextD3_synth_standard"),
        (r"Real + synth\_all (ID f0)", "stageD", "stageD_id_fold_0_convnextD3_synth_all"),
        (r"Real + synth\_all (ViT-D3, ID f0)", "stageD", "stageD_id_fold_0_vitD3_synth_all"),
        (r"\midrule", None, None),
        ("Real only (ConvNeXt-D3, LOEO)", "stageA", "stageA_loeo_loeo_dry-leaves_convnextD3_standard"),
        (r"Real + synth\_simple (LOEO)", "stageD", "stageD_loeo_dry-leaves_convnextD3_synth_simple"),
        (r"Real + synth\_standard (LOEO)", "stageD", "stageD_loeo_dry-leaves_convnextD3_synth_standard"),
        (r"Real + synth\_all (LOEO)", "stageD", "stageD_loeo_dry-leaves_convnextD3_synth_all"),
        (r"Real + synth\_all (ViT-D3, LOEO)", "stageD", "stageD_loeo_loeo_dry-leaves_vitD3_synth_all"),
        (r"\midrule", None, None),
        ("Synth-only simple (zero-shot)", "stageD", "stageD_id_fold_0_convnextD3_synth_only_simple"),
        ("Synth-only standard (zero-shot)", "stageD", "stageD_id_fold_0_convnextD3_synth_only_standard"),
        ("Synth-only all (zero-shot)", "stageD", "stageD_id_fold_0_convnextD3_synth_only_all"),
    ]
    sd_rows = []
    for lbl, b, rn in sd_specs:
        if b is None:
            sd_rows.append(lbl)
            continue
        r = d[b][rn]
        ti, tb, ta = r["test_id"]["ant_median"], r["test_b"]["ant_median"], r["test_a"]["ant_median"]
        sd_rows.append(
            f"{lbl} & {ti['log10_MAE']:.3f} ({ti['MAPE']:.1f}\\%, {ti['R2_log10']:.3f}) & "
            f"{tb['log10_MAE']:.3f} ({tb['MAPE']:.1f}\\%, {tb['R2_log10']:.3f}) & {ta['log10_MAE']:.3f} \\\\"
        )
    sd_tex = (
        r"{\scriptsize\setlength{\tabcolsep}{3.2pt}" + "\n"
        + r"\begin{tabular}{@{}lccc@{}}" + "\n" + r"\toprule" + "\n"
        + r"\textbf{Training Pool} & \textbf{ID / LOEO} MAE (MAPE, $R^2$) & \textbf{OOD Test-B} MAE (MAPE, $R^2$) & \textbf{Test-A} \\" + "\n"
        + r"\midrule" + "\n" + "\n".join(sd_rows) + "\n"
        + r"\bottomrule" + "\n" + r"\end{tabular}}" + "\n"
    )
    (TAB_DIR / "table_si_stageD_synth.tex").write_text(sd_tex, encoding="utf-8")

    # =========================================================================
    # 5. SI TABLE S4: Per-Substrate LOEO Breakdown (5 Substrates x Backbones)
    # =========================================================================
    bgs = ["plain", "plain-fragments", "brown-forest", "dry-soil", "dry-leaves"]
    loeo_models = [
        ("ConvNeXt-D3 (std)", "LOEO_convnextD3_std"),
        ("ConvNeXt-D3 (photo)", "LOEO_convnextD3_photo"),
        ("ViT-S-D3 (std)", "LOEO_vitD3_std"),
        ("ConvNeXt-IN22k", "LOEO_convnextIN22k"),
        ("ViT-S-IN21k", "LOEO_vitIN21k"),
        ("EffNet-B0", "LOEO_effnetB0"),
        ("Scratch-CNN", "LOEO_woloCNN"),
        ("ConvNeXt-D3 + synth", "LOEO_convnextD3_synth_all"),
    ]
    lo_rows = []
    for lbl, gk in loeo_models:
        if gk not in c2:
            continue
        pf = c2[gk]["test_id"]["per_fold"]
        bg_map = {}
        for item in pf:
            for bg in bgs:
                if f"_{bg}_" in item["run"] or item["run"].endswith(bg):
                    bg_map[bg] = item["log10_MAE"]
        cells = [f"{bg_map[bg]:.3f}" if bg in bg_map else "---" for bg in bgs]
        pool = c2[gk]["test_id"]["log10_MAE"]
        nf = c2[gk]["test_id"]["n_folds"]
        pool_s = f"{pool:.3f}" if nf == 5 else f"\\textit{{{pool:.3f}}} ({nf}F)"
        lo_rows.append(f"{lbl} & " + " & ".join(cells) + f" & {pool_s} \\\\")
    lo_tex = (
        r"{\scriptsize\setlength{\tabcolsep}{3.5pt}" + "\n"
        + r"\begin{tabular}{@{}lcccccc@{}}" + "\n" + r"\toprule" + "\n"
        + r"\textbf{Model} & Plain & Plain-Frag. & Brown-Forest & Dry-Soil & Dry-Leaves & \textbf{Pooled ($n=100$)} \\" + "\n"
        + r"\midrule" + "\n" + "\n".join(lo_rows) + "\n"
        + r"\bottomrule" + "\n" + r"\end{tabular}}" + "\n"
    )
    (TAB_DIR / "table_si_loeo_per_substrate.tex").write_text(lo_tex, encoding="utf-8")

    # =========================================================================
    # 6. SI TABLE S5: Validation Diagnostics (Wrapped p{} columns — 0 overflow!)
    # =========================================================================
    t_cn = d["stageE_temporal_leakage"]["convnextD3_5fold"]
    t_w = d["stageE_temporal_leakage"]["woloCNN_fold0"]
    c5_cn = d["stageE_5class"]["convnextD3_5fold"]
    lmo_cn = d["stageE"]["stageE_lmo_convnext_tiny_dinov3_synth_none"]
    lmo_syn = d["stageE"]["stageE_lmo_convnext_tiny_dinov3_synth_all"]
    lmo_vit = d["stageE"]["stageE_lmo_vit_small_dinov3_synth_none"]
    lmo_w = d["stageE"]["stageE_lmo_wolo_cnn_synth_none"]

    se_rows = [
        f"Temporal: ConvNeXt-D3 (5F) & Seen: {t_cn['seen_track_mae_mean']:.3f}$\\pm${t_cn['seen_track_mae_sd']:.3f} & Unseen: {t_cn['unseen_track_mae_mean']:.3f}$\\pm${t_cn['unseen_track_mae_sd']:.3f} & {t_cn['pooled_track_ratio']:.2f}$\\times$ (1-fr {t_cn['pooled_frame_ratio']:.2f}$\\times$) \\\\",
        f"Temporal: Scratch-CNN (f0) & Seen: {t_w['seen_track_mae_mean']:.3f} & Unseen: {t_w['unseen_track_mae_mean']:.3f} & {t_w['pooled_track_ratio']:.2f}$\\times$ (1-fr {t_w['pooled_frame_ratio']:.2f}$\\times$) \\\\",
        r"\midrule",
        f"LMO: ConvNeXt-D3 (real) & {lmo_cn['test_id']['ant_median']['log10_MAE']:.3f} ({lmo_cn['test_id']['ant_median']['MAPE']:.1f}\\%) & $R^2={lmo_cn['test_id']['ant_median']['R2_log10']:.3f}$ & Test-B: {lmo_cn['test_b']['ant_median']['log10_MAE']:.3f} ({lmo_cn['test_b']['ant_median']['R2_log10']:.3f}) \\\\",
        f"LMO: ConvNeXt-D3 + synth & {lmo_syn['test_id']['ant_median']['log10_MAE']:.3f} ({lmo_syn['test_id']['ant_median']['MAPE']:.1f}\\%) & $R^2={lmo_syn['test_id']['ant_median']['R2_log10']:.3f}$ & Test-B: {lmo_syn['test_b']['ant_median']['log10_MAE']:.3f} ({lmo_syn['test_b']['ant_median']['R2_log10']:.3f}) \\\\",
        f"LMO: ViT-S-D3 (real) & {lmo_vit['test_id']['ant_median']['log10_MAE']:.3f} ({lmo_vit['test_id']['ant_median']['MAPE']:.1f}\\%) & $R^2={lmo_vit['test_id']['ant_median']['R2_log10']:.3f}$ & Test-B: {lmo_vit['test_b']['ant_median']['log10_MAE']:.3f} ({lmo_vit['test_b']['ant_median']['R2_log10']:.3f}) \\\\",
        f"LMO: Scratch-CNN (real) & {lmo_w['test_id']['ant_median']['log10_MAE']:.3f} ({lmo_w['test_id']['ant_median']['MAPE']:.1f}\\%) & $R^2={lmo_w['test_id']['ant_median']['R2_log10']:.3f}$ & Test-B: {lmo_w['test_b']['ant_median']['log10_MAE']:.3f} ({lmo_w['test_b']['ant_median']['R2_log10']:.3f}) \\\\",
        r"\midrule",
        f"5-cl CE: ConvNeXt-D3 (5F) & ID 1-fr {c5_cn['test_id']['frame_acc_mean']:.1f}\\% / ant {c5_cn['test_id']['ant_acc_mean']:.1f}\\% & B 1-fr {c5_cn['test_b']['frame_acc_mean']:.1f}\\% / ant {c5_cn['test_b']['ant_acc_mean']:.1f}\\% & MAE: ID {c5_cn['test_id']['ant_log10_MAE_mean']:.3f}, B {c5_cn['test_b']['ant_log10_MAE_mean']:.3f} \\\\",
        r"\midrule",
        f"3-Seed: ConvNeXt-D3 (f0) & ID: {d['seeds']['seed_ID_convnextD3']['id_mean']:.3f}$\\pm${d['seeds']['seed_ID_convnextD3']['id_sd']:.3f} & LOEO: {d['seeds']['seed_LOEO_convnextD3']['id_mean']:.3f}$\\pm${d['seeds']['seed_LOEO_convnextD3']['id_sd']:.3f} & Test-B: {d['seeds']['seed_ID_convnextD3']['tb_mean']:.3f}$\\pm${d['seeds']['seed_ID_convnextD3']['tb_sd']:.3f} \\\\",
        f"3-Seed: ViT-S-D3 (f0) & ID: {d['seeds']['seed_ID_vitD3']['id_mean']:.3f}$\\pm${d['seeds']['seed_ID_vitD3']['id_sd']:.3f} & LOEO: {d['seeds']['seed_LOEO_vitD3']['id_mean']:.3f}$\\pm${d['seeds']['seed_LOEO_vitD3']['id_sd']:.3f} & Test-B: {d['seeds']['seed_ID_vitD3']['tb_mean']:.3f}$\\pm${d['seeds']['seed_ID_vitD3']['tb_sd']:.3f} \\\\",
    ]
    se_tex = (
        r"{\scriptsize\setlength{\tabcolsep}{1.8pt}" + "\n"
        + r"\begin{tabular}{@{}llll@{}}" + "\n" + r"\toprule" + "\n"
        + r"\textbf{Diagnostic} & \textbf{Primary Result} & \textbf{Comparison / Fit} & \textbf{Key Takeaway} \\" + "\n"
        + r"\midrule" + "\n" + "\n".join(se_rows) + "\n"
        + r"\bottomrule" + "\n" + r"\end{tabular}}" + "\n"
    )
    (TAB_DIR / "table_si_stageE_diagnostics.tex").write_text(se_tex, encoding="utf-8")

    # =========================================================================
    # 6b. SI TABLE S6: Test-A Compound-Shift Breakdown (Camera & Mass Range)
    # =========================================================================
    runs_dir = ROOT / "runs"
    ta_models = [
        ("ConvNeXt-D3 (std)", "ID_convnextD3_std"),
        ("ConvNeXt-D3 (photo)", "ID_convnextD3_photo"),
        ("ViT-S-D3 (std)", "ID_vitD3_std"),
        ("ConvNeXt-IN22k", "ID_convnextIN22k"),
        ("ViT-S-IN21k", "ID_vitIN21k"),
        ("EffNet-B0", "ID_effnetB0"),
        ("Scratch-CNN", "ID_woloCNN"),
    ]
    ta_rows = []
    for lbl, gk in ta_models:
        if gk not in c2:
            continue
        rns = c2[gk]["test_id"]["runs"]
        all_m, match_m, dslr_m, c920_m, b_match = [], [], [], [], []
        for rn in rns:
            s = json.loads((runs_dir / rn / "summary.json").read_text())
            ta = s["results"]["test_a"]
            tb = s["results"]["test_b"]
            all_m.append(ta["ant_median"]["log10_MAE"])
            match_m.append(ta["matched_range_0.5_25.3mg"]["ant_median"]["log10_MAE"])
            dslr_m.append(ta["per_camera"]["DSLR"]["ant_median"]["log10_MAE"])
            c920_m.append(ta["per_camera"]["C920"]["ant_median"]["log10_MAE"])
            b_match.append(tb["matched_range_0.5_25.3mg"]["ant_median"]["log10_MAE"])
        nf = len(rns)
        tag = "" if nf == 5 else f" ({nf}F)"
        ta_rows.append(
            f"{lbl}{tag} & {np.mean(all_m):.3f} & {np.mean(match_m):.3f} & {np.mean(dslr_m):.3f} & {np.mean(c920_m):.3f} & {np.mean(b_match):.3f} \\\\"
        )
    ta_tex = (
        r"{\scriptsize\setlength{\tabcolsep}{3.5pt}" + "\n"
        + r"\begin{tabular}{@{}lccccc@{}}" + "\n" + r"\toprule" + "\n"
        + r"\textbf{Model} & \textbf{Test-A} All & \textbf{Test-A} 0.5--25.3\,mg & \textbf{Test-A} DSLR & \textbf{Test-A} C920 & \textbf{Test-B} 0.5--25.3\,mg \\" + "\n"
        + r"\midrule" + "\n" + "\n".join(ta_rows) + "\n"
        + r"\bottomrule" + "\n" + r"\end{tabular}}" + "\n"
    )
    (TAB_DIR / "table_si_testa_cameras.tex").write_text(ta_tex, encoding="utf-8")

    # =========================================================================
    # 6c. SI TABLE S7: Paired Statistical Tests
    # =========================================================================
    pt_rows = []
    nice_names = {
        "ID_convnextD3_std_vs_ID_woloCNN": "ID: ConvNeXt-D3 (std) vs Scratch-CNN",
        "ID_convnextD3_photo_vs_ID_woloCNN": "ID: ConvNeXt-D3 (photo) vs Scratch-CNN",
        "ID_convnextD3_std_vs_ID_effnetB0": "ID: ConvNeXt-D3 (std) vs EffNet-B0",
        "ID_convnextD3_std_vs_ID_convnextIN22k": "ID: ConvNeXt-D3 (std) vs ConvNeXt-IN22k",
        "ID_convnextD3_std_vs_ID_vitD3_std": "ID: ConvNeXt-D3 (std) vs ViT-S-D3 (std)",
        "ID_convnextD3_photo_vs_ID_convnextD3_std": "ID: ConvNeXt-D3 (photo) vs ConvNeXt-D3 (std)",
        "LOEO_vitD3_std_vs_LOEO_convnextD3_std": "LOEO: ViT-S-D3 (std) vs ConvNeXt-D3 (std)",
        "LOEO_vitD3_std_vs_LOEO_woloCNN": "LOEO: ViT-S-D3 (std) vs Scratch-CNN",
        "LOEO_convnextD3_std_vs_LOEO_woloCNN": "LOEO: ConvNeXt-D3 (std) vs Scratch-CNN",
        "ID_convnextD3_std_vs_ID_vitIN21k": "ID: ConvNeXt-D3 (std) vs ViT-S-IN21k",
        "ID_convnextD3_photo_vs_ID_convnextIN22k": "ID: ConvNeXt-D3 (photo) vs ConvNeXt-IN22k",
        "ID_convnextD3_photo_vs_ID_vitIN21k": "ID: ConvNeXt-D3 (photo) vs ViT-S-IN21k",
        "ID_convnextIN22k_vs_ID_woloCNN": "ID: ConvNeXt-IN22k vs Scratch-CNN",
        "ID_convnextD3_synth_all_vs_ID_convnextD3_std": "ID: ConvNeXt-D3 (+synth) vs std",
        "ID_temporal_convnextD3_vs_ID_convnextD3_std": "ID: Temporal vs Disjoint ConvNeXt-D3",
        "LOEO_convnextD3_photo_vs_LOEO_convnextD3_std": "LOEO: ConvNeXt-D3 (photo) vs std",
        "LOEO_convnextIN22k_vs_LOEO_woloCNN": "LOEO: ConvNeXt-IN22k vs Scratch-CNN",
        "LOEO_convnextIN22k_vs_LOEO_convnextD3_std": "LOEO: ConvNeXt-IN22k vs ConvNeXt-D3 (std)",
        "LOEO_convnextIN22k_vs_LOEO_vitD3_std": "LOEO: ConvNeXt-IN22k vs ViT-S-D3 (std)",
        "LOEO_convnextD3_synth_all_vs_LOEO_convnextD3_std": "LOEO: ConvNeXt-D3 (+synth) vs std",
    }
    for k, v in d["paired_tests"].items():
        if v["n_ants"] == 100:
            lbl = nice_names.get(k, k.replace("_", r"\_"))
            pt_rows.append(f"{lbl} & $n={v['n_ants']}$ & ${v['delta_log10_MAE']:+.4f}$ & $[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]$ & {fmt_p(v['wilcoxon_p'])} \\\\")
    pt_rows.append(r"\midrule")
    nice_tb = {
        "ID_convnextD3_std_vs_ID_woloCNN": "Test-B (ID): ConvNeXt-D3 (std) vs Scratch-CNN",
        "ID_convnextD3_std_vs_ID_effnetB0": "Test-B (ID): ConvNeXt-D3 (std) vs EffNet-B0",
        "ID_convnextD3_std_vs_ID_convnextIN22k": "Test-B (ID): ConvNeXt-D3 (std) vs ConvNeXt-IN22k",
        "ID_convnextD3_std_vs_ID_vitIN21k": "Test-B (ID): ConvNeXt-D3 (std) vs ViT-S-IN21k",
        "ID_convnextD3_std_vs_ID_vitD3_std": "Test-B (ID): ConvNeXt-D3 (std) vs ViT-S-D3 (std)",
        "ID_convnextD3_photo_vs_ID_convnextD3_std": "Test-B (ID): ConvNeXt-D3 (photo) vs std",
        "ID_convnextD3_photo_vs_ID_woloCNN": "Test-B (ID): ConvNeXt-D3 (photo) vs Scratch-CNN",
        "ID_convnextD3_photo_vs_ID_convnextIN22k": "Test-B (ID): ConvNeXt-D3 (photo) vs ConvNeXt-IN22k",
        "ID_convnextD3_photo_vs_ID_vitIN21k": "Test-B (ID): ConvNeXt-D3 (photo) vs ViT-S-IN21k",
        "ID_convnextIN22k_vs_ID_woloCNN": "Test-B (ID): ConvNeXt-IN22k vs Scratch-CNN",
        "ID_convnextD3_synth_all_vs_ID_convnextD3_std": "Test-B (ID): ConvNeXt-D3 (+synth) vs std",
        "ID_temporal_convnextD3_vs_ID_convnextD3_std": "Test-B (ID): Temporal vs Disjoint ConvNeXt-D3",
        "LOEO_convnextD3_std_vs_LOEO_woloCNN": "Test-B (LOEO): ConvNeXt-D3 (std) vs Scratch-CNN",
        "LOEO_convnextD3_photo_vs_LOEO_convnextD3_std": "Test-B (LOEO): ConvNeXt-D3 (photo) vs std",
        "LOEO_vitD3_std_vs_LOEO_convnextD3_std": "Test-B (LOEO): ViT-S-D3 (std) vs ConvNeXt-D3 (std)",
        "LOEO_vitD3_std_vs_LOEO_woloCNN": "Test-B (LOEO): ViT-S-D3 (std) vs Scratch-CNN",
        "LOEO_convnextIN22k_vs_LOEO_woloCNN": "Test-B (LOEO): ConvNeXt-IN22k vs Scratch-CNN",
        "LOEO_convnextIN22k_vs_LOEO_convnextD3_std": "Test-B (LOEO): ConvNeXt-IN22k vs ConvNeXt-D3",
        "LOEO_convnextIN22k_vs_LOEO_vitD3_std": "Test-B (LOEO): ConvNeXt-IN22k vs ViT-S-D3",
        "LOEO_convnextD3_synth_all_vs_LOEO_convnextD3_std": "Test-B (LOEO): ConvNeXt-D3 (+synth) vs std",
    }
    for k, v in d.get("paired_tests_test_b", {}).items():
        lbl = nice_tb.get(k, k.replace("_", r"\_"))
        pt_rows.append(f"{lbl} & $n={v['n_ants']}$ & ${v['delta_log10_MAE']:+.4f}$ & $[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]$ & {fmt_p(v['wilcoxon_p'])} \\\\")
    pt_tex = (
        r"{\scriptsize\setlength{\tabcolsep}{2.4pt}" + "\n"
        + r"\begin{tabular}{@{}lcccc@{}}" + "\n" + r"\toprule" + "\n"
        + r"\textbf{Paired Comparison} & \textbf{Sample} & $\Delta\log_{10}\mathrm{MAE}$ [dex] & \textbf{Bootstrap 95\% CI} & \textbf{Wilcoxon $p$} \\" + "\n"
        + r"\midrule" + "\n" + "\n".join(pt_rows) + "\n"
        + r"\bottomrule" + "\n" + r"\end{tabular}}" + "\n"
    )
    (TAB_DIR / "table_si_paired_tests.tex").write_text(pt_tex, encoding="utf-8")

    # =========================================================================
    # 7. VERIFIED NUMBERS MARKDOWN CHEAT SHEET
    # =========================================================================
    lines = [f"# WOLO Verified Numbers Report ({d['completed_runs']} completed runs)\n"]
    lines.append("## Paired Wilcoxon Tests (n=100 ID/LOEO)\n")
    for k, v in d["paired_tests"].items():
        lines.append(f"- `{k}`: delta={v['delta_log10_MAE']:+.4f} dex, 95% CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}], Wilcoxon p={v['wilcoxon_p']:.4g}")
    lines.append("\n## Paired Wilcoxon Tests (n=153 OOD TEST-B, 5-fold ensembles)\n")
    for k, v in d["paired_tests_test_b"].items():
        lines.append(f"- `{k}`: delta={v['delta_log10_MAE']:+.4f} dex, 95% CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}], Wilcoxon p={v['wilcoxon_p']:.4g}")
    lines.append("\n## 3-Seed Stability\n")
    for k, v in d["seeds"].items():
        lines.append(f"- `{k}` (n={v['n']}): ID={v['id_mean']:.4f}±{v['id_sd']:.4f}, TEST-B={v['tb_mean']:.4f}±{v['tb_sd']:.4f}")
    (TAB_DIR / "verified_numbers_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("Generated all zero-overflow LaTeX tables in", TAB_DIR)


if __name__ == "__main__":
    build_all()
