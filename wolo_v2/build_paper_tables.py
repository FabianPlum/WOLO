"""
WOLO 2.0 Master Paper Metrics & Statistical Aggregator.
Reads all completed runs under C:\\Users\\Legos\\dev\\WOLO\\runs\\ and outputs:
  - SUBMISSION_V2/tables/all_paper_metrics.json
  - SUBMISSION_V2/tables/pooled_ant_preds/<group>_{test_id,test_b,test_a}.parquet
Works cleanly on partial OR complete Stage D/E/C2 runs!
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\Users\Legos\dev\WOLO")
RUNS = ROOT / "runs"
OUT = ROOT / "SUBMISSION_V2" / "tables"
POOLED_DIR = OUT / "pooled_ant_preds"
OUT.mkdir(parents=True, exist_ok=True)
POOLED_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
from wolo_v2.aggregate import ant_level_table, bootstrap_ant_ci, compute_ant_metrics_from_arrays

EDGES_5 = np.array([0.0, 2.15, 4.70, 10.25, 24.40, 1000.0])


def mass_to_c5(m):
    return np.clip(np.digitize(m, EDGES_5) - 1, 0, 4)


def load_summary(run_name: str):
    p = RUNS / run_name / "summary.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def pool_folds(run_names, split="test_id", n_boot=10000):
    """Pool out-of-fold ant-level predictions across folds (or fold-mean + ensemble on OOD)."""
    dfs, present = [], []
    for rn in run_names:
        p = RUNS / rn / f"preds_{split}.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            df["fold_run"] = rn
            dfs.append(df)
            present.append(rn)
    if not dfs:
        return None

    if split == "test_id":
        cat = pd.concat(dfs, ignore_index=True)
        g = ant_level_table(cat)
        zt, zp = g["z_true"].to_numpy(), g["z_pred"].to_numpy()
        m = compute_ant_metrics_from_arrays(zt, zp)
        ci = bootstrap_ant_ci(zt, zp, n_boot=n_boot)
        c_t = mass_to_c5(g["mass_mg"].to_numpy())
        c_p = mass_to_c5(g["pred_mg"].to_numpy())
        m["acc5_ant"] = float(np.mean(c_t == c_p) * 100.0)
        mt_f = cat["mass_mg"].to_numpy(dtype=np.float64)
        mp_f = np.clip(cat["pred_mg"].to_numpy(dtype=np.float64), 1e-4, None)
        m["acc5_1frame"] = float(np.mean(mass_to_c5(mt_f) == mass_to_c5(mp_f)) * 100.0)
        m["log10_MAE_1frame"] = float(np.mean(np.abs(np.log10(mp_f) - np.log10(mt_f))))
        m["mape_1frame"] = float(np.mean(np.abs(mp_f - mt_f) / mt_f) * 100.0)
        m["medape_1frame"] = float(np.median(np.abs(mp_f - mt_f) / mt_f) * 100.0)
        m["n_folds"] = len(present)
        m["runs"] = present
        m["ci95"] = ci

        iccs, per_fold_lmae, per_fold_detail = [], [], []
        error_vs_k = {k: [] for k in ("1", "5", "20", "50", "all")}
        sync_pairs = {}
        for rn, df in zip(present, dfs):
            gf = ant_level_table(df)
            fm = compute_ant_metrics_from_arrays(gf["z_true"].to_numpy(), gf["z_pred"].to_numpy())
            per_fold_lmae.append(fm["log10_MAE"])
            s = load_summary(rn)
            rec_f = {"run": rn, "log10_MAE": fm["log10_MAE"], "MAPE": fm["MAPE"], "R2_log10": fm["R2_log10"], "log10_bias": float(np.mean(gf["z_pred"].to_numpy() - gf["z_true"].to_numpy()))}
            if s and "results" in s and split in s["results"]:
                sr = s["results"][split]
                icc_val = sr.get("precision", {}).get("ICC_log10", np.nan)
                if np.isfinite(icc_val):
                    iccs.append(float(icc_val))
                    rec_f["ICC_log10"] = float(icc_val)
                evk = sr.get("error_vs_k_frames", {})
                for k in error_vs_k:
                    if k in evk and isinstance(evk[k], dict) and "log10_MAE" in evk[k]:
                        error_vs_k[k].append(float(evk[k]["log10_MAE"]))
                    elif k in evk and isinstance(evk[k], (int, float)):
                        error_vs_k[k].append(float(evk[k]))
                ccs = sr.get("cross_camera_sync", {})
                for pk, pv in ccs.items():
                    if isinstance(pv, dict):
                        norm_k = "_vs_".join(sorted(pk.split("_vs_")))
                        sync_pairs.setdefault(norm_k, []).append(pv)
            per_fold_detail.append(rec_f)
        m["fold_log10_MAE_mean"] = float(np.mean(per_fold_lmae))
        m["fold_log10_MAE_sd"] = float(np.std(per_fold_lmae, ddof=1)) if len(per_fold_lmae) > 1 else 0.0
        m["icc_mean"] = float(np.mean(iccs)) if iccs else float("nan")
        m["icc_sd"] = float(np.std(iccs, ddof=1)) if len(iccs) > 1 else 0.0
        m["per_fold"] = per_fold_detail
        m["error_vs_k_frames"] = {
            k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
            for k, v in error_vs_k.items() if v
        }
        if sync_pairs:
            m["cross_camera_sync"] = {}
            for pk, pvs in sync_pairs.items():
                keys = [kk for kk in pvs[0].keys() if isinstance(pvs[0][kk], (int, float))]
                m["cross_camera_sync"][pk] = {
                    kk: float(np.mean([pv[kk] for pv in pvs if kk in pv])) for kk in keys
                }
        return m, g
    else:
        per_fold, ant_tables, per_fold_detail = [], [], []
        error_vs_k = {k: [] for k in ("1", "5", "20", "50", "all")}
        for rn, df in zip(present, dfs):
            g = ant_level_table(df)
            zt, zp = g["z_true"].to_numpy(), g["z_pred"].to_numpy()
            fm = compute_ant_metrics_from_arrays(zt, zp)
            fm["acc5_ant"] = float(np.mean(mass_to_c5(g["mass_mg"].to_numpy()) == mass_to_c5(g["pred_mg"].to_numpy())) * 100.0)
            mt_f = df["mass_mg"].to_numpy(dtype=np.float64)
            mp_f = np.clip(df["pred_mg"].to_numpy(dtype=np.float64), 1e-4, None)
            fm["acc5_1frame"] = float(np.mean(mass_to_c5(mt_f) == mass_to_c5(mp_f)) * 100.0)
            fm["log10_MAE_1frame"] = float(np.mean(np.abs(np.log10(mp_f) - np.log10(mt_f))))
            fm["mape_1frame"] = float(np.mean(np.abs(mp_f - mt_f) / mt_f) * 100.0)
            fm["medape_1frame"] = float(np.median(np.abs(mp_f - mt_f) / mt_f) * 100.0)
            per_fold.append(fm)
            per_fold_detail.append({
                "run": rn, "log10_MAE": fm["log10_MAE"], "MAPE": fm["MAPE"],
                "R2_log10": fm["R2_log10"], "log10_bias": float(np.mean(zp - zt)),
                "acc5_1frame": fm["acc5_1frame"], "acc5_ant": fm["acc5_ant"],
            })
            ant_tables.append(g[["ant_id", "mass_mg", "z_true", "z_pred"]].rename(columns={"z_pred": rn}))
            s = load_summary(rn)
            if s and "results" in s and split in s["results"]:
                evk = s["results"][split].get("error_vs_k_frames", {})
                for k in error_vs_k:
                    if k in evk and isinstance(evk[k], dict) and "log10_MAE" in evk[k]:
                        error_vs_k[k].append(float(evk[k]["log10_MAE"]))
                    elif k in evk and isinstance(evk[k], (int, float)):
                        error_vs_k[k].append(float(evk[k]))

        agg = {"n_folds": len(present), "runs": present, "per_fold": per_fold_detail}
        for k in ["log10_MAE", "GMFE", "MAPE", "MedAPE", "R2_log10", "SRCC", "acc5_ant",
                  "acc5_1frame", "log10_MAE_1frame", "mape_1frame", "medape_1frame",
                  "wasserstein_log10", "ks_stat", "total_biomass_err_pct"]:
            vals = [x[k] for x in per_fold]
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        agg["error_vs_k_frames"] = {
            k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
            for k, v in error_vs_k.items() if v
        }

        merged = ant_tables[0]
        for t in ant_tables[1:]:
            merged = merged.merge(t[["ant_id", t.columns[-1]]], on="ant_id", how="inner")
        z_ens = merged[present].mean(axis=1).to_numpy()
        merged["z_pred"] = z_ens
        merged["pred_mg"] = 10.0 ** z_ens
        zt = merged["z_true"].to_numpy()
        agg["ensemble"] = compute_ant_metrics_from_arrays(zt, z_ens)
        agg["ensemble"]["acc5_ant"] = float(np.mean(mass_to_c5(10**zt) == mass_to_c5(10**z_ens)) * 100.0)
        agg["ensemble"]["ci95"] = bootstrap_ant_ci(zt, z_ens, n_boot=n_boot)
        return agg, merged


def eval_5class_group(run_names):
    """Evaluate dedicated 5-class CE runs from summary.json."""
    out = {}
    present = []
    for sp in ("test_id", "test_b", "test_a"):
        vals_f, vals_a, vals_f1, vals_mae, vals_mape1f = [], [], [], [], []
        for rn in run_names:
            s = load_summary(rn)
            if not s:
                continue
            if sp == "test_id":
                present.append(rn)
            r = s.get("results", {}).get(sp, {})
            c5 = r.get("classification_5class", {})
            if "frame_acc" in c5:
                vals_f.append(float(c5["frame_acc"]) * (100.0 if c5["frame_acc"] <= 1.0 else 1.0))
            if "ant_mode_acc" in c5:
                vals_a.append(float(c5["ant_mode_acc"]) * (100.0 if c5["ant_mode_acc"] <= 1.0 else 1.0))
            if "frame_macro_f1" in c5:
                vals_f1.append(float(c5["frame_macro_f1"]) * (100.0 if c5["frame_macro_f1"] <= 1.0 else 1.0))
            if "ant_median" in r and "log10_MAE" in r["ant_median"]:
                vals_mae.append(float(r["ant_median"]["log10_MAE"]))
            if "frame_all" in r and "MAPE" in r["frame_all"]:
                vals_mape1f.append(float(r["frame_all"]["MAPE"]))
        out[sp] = {
            "n": len(vals_f),
            "frame_acc_mean": float(np.mean(vals_f)) if vals_f else None,
            "frame_acc_sd": float(np.std(vals_f, ddof=1)) if len(vals_f) > 1 else 0.0,
            "ant_acc_mean": float(np.mean(vals_a)) if vals_a else None,
            "ant_acc_sd": float(np.std(vals_a, ddof=1)) if len(vals_a) > 1 else 0.0,
            "frame_macro_f1_mean": float(np.mean(vals_f1)) if vals_f1 else None,
            "ant_log10_MAE_mean": float(np.mean(vals_mae)) if vals_mae else None,
            "ant_log10_MAE_sd": float(np.std(vals_mae, ddof=1)) if len(vals_mae) > 1 else 0.0,
            "frame_MAPE_mean": float(np.mean(vals_mape1f)) if vals_mape1f else None,
        }
    out["runs"] = present
    return out


def eval_temporal_group(run_names):
    """Quantify legacy temporal-split leakage (seen_ants_temporal vs unseen test_id)."""
    rows = []
    for rn in run_names:
        s = load_summary(rn)
        if not s:
            continue
        r = s.get("results", {})
        if "seen_ants_temporal" not in r or "test_id" not in r:
            continue
        st = r["seen_ants_temporal"]["ant_median"]
        sf = r["seen_ants_temporal"]["frame_all"]
        ut = r["test_id"]["ant_median"]
        uf = r["test_id"]["frame_all"]
        rows.append({
            "run": rn,
            "seen_track_mae": float(st["log10_MAE"]),
            "unseen_track_mae": float(ut["log10_MAE"]),
            "track_ratio": float(ut["log10_MAE"] / st["log10_MAE"]),
            "seen_track_mape": float(st["MAPE"]),
            "unseen_track_mape": float(ut["MAPE"]),
            "seen_track_r2": float(st["R2_log10"]),
            "unseen_track_r2": float(ut["R2_log10"]),
            "seen_frame_mae": float(sf["log10_MAE"]),
            "unseen_frame_mae": float(uf["log10_MAE"]),
            "frame_ratio": float(uf["log10_MAE"] / sf["log10_MAE"]),
            "seen_frame_mape": float(sf["MAPE"]),
            "unseen_frame_mape": float(uf["MAPE"]),
            "seen_frame_r2": float(sf["R2_log10"]),
            "unseen_frame_r2": float(uf["R2_log10"]),
        })
    if not rows:
        return None
    df = pd.DataFrame(rows)
    summary = {"n_folds": len(rows), "per_fold": rows}
    for col in df.columns:
        if col != "run":
            summary[f"{col}_mean"] = float(df[col].mean())
            summary[f"{col}_sd"] = float(df[col].std(ddof=1)) if len(rows) > 1 else 0.0
    summary["pooled_track_ratio"] = float(df["unseen_track_mae"].mean() / df["seen_track_mae"].mean())
    summary["pooled_frame_ratio"] = float(df["unseen_frame_mae"].mean() / df["seen_frame_mae"].mean())
    return summary


def paired_test(g_a: pd.DataFrame, g_b: pd.DataFrame, n_boot=10000, seed=42):
    m = g_a[["ant_id", "z_true", "z_pred"]].merge(
        g_b[["ant_id", "z_pred"]], on="ant_id", suffixes=("_a", "_b")
    )
    ea = np.abs(m["z_pred_a"].to_numpy() - m["z_true"].to_numpy())
    eb = np.abs(m["z_pred_b"].to_numpy() - m["z_true"].to_numpy())
    diff = ea - eb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_d = np.mean(diff[idx], axis=1)
    _, w_p = stats.wilcoxon(ea, eb) if np.any(diff != 0) else (0.0, 1.0)
    return {
        "n_ants": int(len(diff)),
        "delta_log10_MAE": float(np.mean(diff)),
        "ci95": [float(np.percentile(boot_d, 2.5)), float(np.percentile(boot_d, 97.5))],
        "wilcoxon_p": float(w_p),
    }


def main():
    report = {
        "completed_runs": 0,
        "stageA": {}, "stageB": {}, "stageC1": {}, "stageD": {}, "stageE": {},
        "stageC2_5fold": {}, "stageE_5class": {}, "stageE_temporal_leakage": {},
        "seeds": {}, "paired_tests": {}, "paired_tests_test_b": {},
    }
    all_summaries = sorted(RUNS.glob("*/summary.json"))
    report["completed_runs"] = len(all_summaries)
    print(f"Found {len(all_summaries)} completed runs with summary.json")

    for p in all_summaries:
        rn = p.parent.name
        s = json.loads(p.read_text())
        r = s.get("results", {})
        rec = {
            "args": s.get("args", {}),
            "n_params": s.get("n_params", 0),
            "best_epoch": s.get("best_epoch", 0),
            "latency": s.get("latency", {}),
        }
        for sp in ("test_id", "test_b", "test_a", "seen_ants_temporal"):
            if sp in r:
                rec[sp] = r[sp]
        if "scale_response" in s and s["scale_response"]:
            rec["scale_response"] = {
                k: {
                    "narrow_scale_slope": v.get("narrow_scale_slope"),
                    "overall_scale_slope": v.get("overall_scale_slope"),
                    "cal_slope_at_1x": v.get("cal_slope_at_1x"),
                }
                for k, v in s["scale_response"].items() if isinstance(v, dict)
            }
        if rn.startswith("stageA_"):
            report["stageA"][rn] = rec
        elif rn.startswith("stageB_") or rn.startswith("stageBC_"):
            report["stageB"][rn] = rec
        elif rn.startswith("stageC1_"):
            report["stageC1"][rn] = rec
        elif rn.startswith("stageD_"):
            report["stageD"][rn] = rec
        elif rn.startswith("stageE_"):
            report["stageE"][rn] = rec

    loeo_bgs = ["plain", "plain-fragments", "brown-forest", "dry-soil", "dry-leaves"]
    fold_groups = {
        "ID_convnextD3_std": [
            "stageA_id_fold_0_convnextD3_standard",
            *[f"stageC2_id_fold_{i}_convnextD3_std" for i in range(1, 5)],
        ],
        "ID_convnextD3_photo": [
            "stageA_id_fold_0_convnextD3_photo_gray",
            *[f"stageC2_id_fold_{i}_convnextD3_photo" for i in range(1, 5)],
        ],
        "ID_vitD3_std": [
            "stageBC_id_fold_0_vitD3_log_huber",
            *[f"stageC2_id_fold_{i}_vitD3_std" for i in range(1, 5)],
        ],
        "ID_convnextIN22k": [
            "stageC1_id_fold_0_convnext_tiny_in22k_log_huber",
            *[f"stageC2_id_fold_{i}_convnextIN22k_std" for i in range(1, 5)],
        ],
        "ID_vitIN21k": [
            "stageC1_id_fold_0_vit_small_in21k_log_huber",
            *[f"stageC2_id_fold_{i}_vitIN21k_std" for i in range(1, 5)],
        ],
        "ID_effnetB0": [
            "stageC1_id_fold_0_efficientnet_b0_log_huber",
            *[f"stageC2_id_fold_{i}_effnetB0_std" for i in range(1, 5)],
        ],
        "ID_woloCNN": [
            "stageC1_id_fold_0_wolo_cnn_log_huber",
            *[f"stageC2_id_fold_{i}_woloCNN_std" for i in range(1, 5)],
        ],
        "ID_convnextD3_synth_all": [
            "stageD_id_fold_0_convnextD3_synth_all",
            *[f"stageD_id_fold_{i}_convnextD3_synth_all" for i in range(1, 5)],
        ],
        "ID_temporal_convnextD3": [
            f"stageE_temporal_id_fold_{i}_convnextD3" for i in range(5)
        ],
        "LOEO_convnextD3_std": [
            "stageA_loeo_loeo_dry-leaves_convnextD3_standard" if bg == "dry-leaves"
            else f"stageC2_loeo_loeo_{bg}_convnextD3_std" for bg in loeo_bgs
        ],
        "LOEO_convnextD3_photo": [
            "stageA_loeo_loeo_dry-leaves_convnextD3_photo_gray" if bg == "dry-leaves"
            else f"stageC2_loeo_loeo_{bg}_convnextD3_photo" for bg in loeo_bgs
        ],
        "LOEO_vitD3_std": [
            "stageBC_loeo_loeo_dry-leaves_vitD3_log_huber" if bg == "dry-leaves"
            else f"stageC2_loeo_loeo_{bg}_vitD3_std" for bg in loeo_bgs
        ],
        "LOEO_convnextIN22k": [
            "stageC1_loeo_loeo_dry-leaves_convnext_tiny_in22k_log_huber" if bg == "dry-leaves"
            else f"stageC2_loeo_loeo_{bg}_convnextIN22k_std" for bg in loeo_bgs
        ],
        "LOEO_vitIN21k": [
            "stageC1_loeo_loeo_dry-leaves_vit_small_in21k_log_huber" if bg == "dry-leaves"
            else f"stageC2_loeo_loeo_{bg}_vitIN21k_std" for bg in loeo_bgs
        ],
        "LOEO_effnetB0": [
            "stageC1_loeo_loeo_dry-leaves_efficientnet_b0_log_huber" if bg == "dry-leaves"
            else f"stageC2_loeo_loeo_{bg}_effnetB0_std" for bg in loeo_bgs
        ],
        "LOEO_woloCNN": [
            "stageC1_loeo_loeo_dry-leaves_wolo_cnn_log_huber" if bg == "dry-leaves"
            else f"stageC2_loeo_loeo_{bg}_woloCNN_std" for bg in loeo_bgs
        ],
        "LOEO_convnextD3_synth_all": [
            "stageD_loeo_dry-leaves_convnextD3_synth_all" if bg == "dry-leaves"
            else f"stageD_loeo_loeo_{bg}_convnextD3_synth_all" for bg in loeo_bgs
        ],
    }

    print("\n=== POOLED 5-FOLD RESULTS ===")
    ant_tables_id, ant_tables_b = {}, {}
    for gname, rlist in fold_groups.items():
        res_id = pool_folds(rlist, "test_id")
        if res_id is None:
            continue
        m_id, g_id = res_id
        res_b = pool_folds(rlist, "test_b")
        res_a = pool_folds(rlist, "test_a")
        report["stageC2_5fold"][gname] = {
            "test_id": m_id,
            "test_b": res_b[0] if res_b else None,
            "test_a": res_a[0] if res_a else None,
        }
        ant_tables_id[gname] = g_id
        g_id.to_parquet(POOLED_DIR / f"{gname}_test_id.parquet", index=False)
        if res_b is not None:
            ant_tables_b[gname] = res_b[1]
            res_b[1].to_parquet(POOLED_DIR / f"{gname}_test_b.parquet", index=False)
        if res_a is not None:
            res_a[1].to_parquet(POOLED_DIR / f"{gname}_test_a.parquet", index=False)
        tb_str = (f"B={res_b[0]['log10_MAE_mean']:.4f}±{res_b[0]['log10_MAE_sd']:.4f}"
                  f"(ens={res_b[0]['ensemble']['log10_MAE']:.4f},MAPE={res_b[0]['ensemble']['MAPE']:.1f}%)") if res_b else ""
        print(f"  {gname:26s} ({m_id['n_folds']}/5, n={m_id['n_ants']:3d}): "
              f"ID={m_id['log10_MAE']:.4f} [{m_id['ci95']['log10_MAE_ci95'][0]:.4f},{m_id['ci95']['log10_MAE_ci95'][1]:.4f}] "
              f"MAPE={m_id['MAPE']:4.1f}% R2={m_id['R2_log10']:.3f} | {tb_str}")

    # 3-seed stability groups
    seed_groups = {
        "seed_ID_convnextD3": [
            "stageA_id_fold_0_convnextD3_standard",
            "stageC2_seed123_id_fold_0_convnextD3",
            "stageC2_seed2026_id_fold_0_convnextD3",
        ],
        "seed_LOEO_convnextD3": [
            "stageA_loeo_loeo_dry-leaves_convnextD3_standard",
            "stageC2_seed123_loeo_loeo_dry-leaves_convnextD3",
            "stageC2_seed2026_loeo_loeo_dry-leaves_convnextD3",
        ],
        "seed_ID_vitD3": [
            "stageBC_id_fold_0_vitD3_log_huber",
            "stageC2_seed123_id_fold_0_vitD3",
            "stageC2_seed2026_id_fold_0_vitD3",
        ],
        "seed_LOEO_vitD3": [
            "stageBC_loeo_loeo_dry-leaves_vitD3_log_huber",
            "stageC2_seed123_loeo_loeo_dry-leaves_vitD3",
            "stageC2_seed2026_loeo_loeo_dry-leaves_vitD3",
        ],
    }
    for sname, rlist in seed_groups.items():
        vals_id, vals_b = [], []
        for rn in rlist:
            s = load_summary(rn)
            if s and "results" in s:
                vals_id.append(s["results"]["test_id"]["ant_median"]["log10_MAE"])
                vals_b.append(s["results"]["test_b"]["ant_median"]["log10_MAE"])
        if vals_id:
            report["seeds"][sname] = {
                "n": len(vals_id),
                "id_mean": float(np.mean(vals_id)),
                "id_sd": float(np.std(vals_id, ddof=1)) if len(vals_id) > 1 else 0.0,
                "tb_mean": float(np.mean(vals_b)),
                "tb_sd": float(np.std(vals_b, ddof=1)) if len(vals_b) > 1 else 0.0,
                "vals_id": vals_id, "vals_tb": vals_b,
            }

    # 5-class CE runs
    report["stageE_5class"]["convnextD3_5fold"] = eval_5class_group(
        [f"stageE_5class_id_fold_{i}_convnextD3" for i in range(5)]
    )
    report["stageE_5class"]["vitD3_fold0"] = eval_5class_group(["stageE_5class_id_fold_0_vit_small_dinov3"])
    report["stageE_5class"]["woloCNN_fold0"] = eval_5class_group(["stageE_5class_id_fold_0_wolo_cnn"])

    # Temporal-leakage diagnostic summary
    report["stageE_temporal_leakage"]["convnextD3_5fold"] = eval_temporal_group(
        [f"stageE_temporal_id_fold_{i}_convnextD3" for i in range(5)]
    )
    report["stageE_temporal_leakage"]["woloCNN_fold0"] = eval_temporal_group(
        ["stageE_temporal_id_fold_0_wolo_cnn"]
    )

    # Paired statistical tests (ID / LOEO)
    pairs = [
        ("ID_convnextD3_std", "ID_woloCNN"),
        ("ID_convnextD3_std", "ID_effnetB0"),
        ("ID_convnextD3_std", "ID_convnextIN22k"),
        ("ID_convnextD3_std", "ID_vitIN21k"),
        ("ID_convnextD3_std", "ID_vitD3_std"),
        ("ID_convnextD3_photo", "ID_convnextD3_std"),
        ("ID_convnextD3_photo", "ID_woloCNN"),
        ("ID_convnextD3_photo", "ID_convnextIN22k"),
        ("ID_convnextD3_photo", "ID_vitIN21k"),
        ("ID_convnextIN22k", "ID_woloCNN"),
        ("ID_convnextD3_synth_all", "ID_convnextD3_std"),
        ("ID_temporal_convnextD3", "ID_convnextD3_std"),
        ("LOEO_convnextD3_std", "LOEO_woloCNN"),
        ("LOEO_convnextD3_photo", "LOEO_convnextD3_std"),
        ("LOEO_vitD3_std", "LOEO_convnextD3_std"),
        ("LOEO_vitD3_std", "LOEO_woloCNN"),
        ("LOEO_convnextIN22k", "LOEO_woloCNN"),
        ("LOEO_convnextIN22k", "LOEO_convnextD3_std"),
        ("LOEO_convnextIN22k", "LOEO_vitD3_std"),
        ("LOEO_convnextD3_synth_all", "LOEO_convnextD3_std"),
    ]
    for a, b in pairs:
        if a in ant_tables_id and b in ant_tables_id:
            if len(ant_tables_id[a]) == len(ant_tables_id[b]):
                report["paired_tests"][f"{a}_vs_{b}"] = paired_test(ant_tables_id[a], ant_tables_id[b])
        if a in ant_tables_b and b in ant_tables_b:
            n_a = report["stageC2_5fold"][a]["test_b"]["n_folds"]
            n_b = report["stageC2_5fold"][b]["test_b"]["n_folds"]
            if n_a == n_b and n_a >= 5:
                report["paired_tests_test_b"][f"{a}_vs_{b}"] = paired_test(ant_tables_b[a], ant_tables_b[b])

    # Embed pixel-area baselines & audited human benchmark so 100% of paper numbers live in one JSON
    bs_path = RUNS / "baselines" / "baselines_summary.json"
    bg_path = RUNS / "baselines" / "pixel_area_by_background.json"
    if bs_path.exists():
        bs_data = json.loads(bs_path.read_text())
        report["pixel_area_baselines"] = {
            "by_background": json.loads(bg_path.read_text()) if bg_path.exists() else {},
            "area_diagnostic": bs_data.get("area_diagnostic", {}),
            "pooled_loeo_cam_aware": bs_data.get("baselines", {}).get("LOEO_5fold", {}).get("pixel_area_cam_aware", {}).get("ant_median", {}),
            "test_b_blind": bs_data.get("baselines", {}).get("test_b", {}).get("pixel_area_blind", {}).get("ant_median", {}),
            "test_a_blind": bs_data.get("baselines", {}).get("test_a", {}).get("pixel_area_blind", {}).get("ant_median", {}),
        }
    report["human_benchmark"] = {
        "n_participants": 14,
        "n_experts": 5,
        "n_non_experts": 9,
        "n_train_images": 20,
        "n_test_images": 30,
        "mean_seconds_per_image": 6.0,
        "all": {"acc5_pct": 39.8, "acc5_sd": 10.2, "MAPE_pct": 114.8, "MAPE_sd": 52.8, "R2_log10": 0.563, "R2_sd": 0.20},
        "experts": {"acc5_pct": 45.3, "MAPE_pct": 93.4, "R2_log10": 0.697},
        "non_experts": {"acc5_pct": 37.6, "MAPE_pct": 126.6, "R2_log10": 0.497},
    }

    out_json = OUT / "all_paper_metrics.json"
    out_json.write_text(json.dumps(report, indent=2))
    print("\nWrote:", out_json)


if __name__ == "__main__":
    main()
