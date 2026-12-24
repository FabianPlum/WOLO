"""
WOLO 2.0 Master Statistical Aggregator & Scientific Diagnostics.
Computes:
  - Out-of-fold pooled (n=100) ID-5Fold & LOEO-5Fold metrics with per-fold ICC mean +/- SD
  - Ant-level paired cluster bootstrap 95% CIs (B=10,000) and paired difference p-values
  - Cross-camera instantaneous viewpoint consistency on exact synchronized (ant_id, frame_id) triplets
  - Error vs. number of aggregated frames k in {1, 2, 5, 10, 20, 50, 100, all}
  - Test-B colony mass-frequency distribution recovery (Wasserstein-1, KS, total biomass error)
"""
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\Users\Legos\dev\WOLO")
RUNS_DIR = ROOT / "runs"


def ant_level_table(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate frame-level predictions to per-ant medians."""
    g = df.groupby("ant_id", observed=True).agg(
        mass_mg=("mass_mg", "first"),
        pred_mg=("pred_mg", "median"),
        pred_mean_mg=("pred_mg", "mean"),
        n_frames=("pred_mg", "size"),
    ).reset_index()
    g["z_true"] = np.log10(np.clip(g["mass_mg"].to_numpy(dtype=np.float64), 1e-4, None))
    g["z_pred"] = np.log10(np.clip(g["pred_mg"].to_numpy(dtype=np.float64), 1e-4, None))
    return g


def compute_ant_metrics_from_arrays(z_true: np.ndarray, z_pred: np.ndarray) -> Dict[str, float]:
    err = np.abs(z_pred - z_true)
    log_mae = float(np.mean(err))
    m_true = 10.0 ** z_true
    m_pred = 10.0 ** z_pred
    ape = np.abs(m_pred - m_true) / m_true * 100.0
    ss_res = float(np.sum((z_pred - z_true) ** 2))
    ss_tot = float(np.sum((z_true - np.mean(z_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")
    srcc = float(stats.spearmanr(z_true, z_pred).statistic)
    slope, intercept = np.polyfit(z_true, z_pred, 1) if np.std(z_true) > 1e-9 else (float("nan"), float("nan"))
    # Colony distribution recovery metrics
    w1 = float(stats.wasserstein_distance(z_true, z_pred))
    ks_res = stats.ks_2samp(z_true, z_pred)
    tot_bio_err = float((np.sum(m_pred) - np.sum(m_true)) / np.sum(m_true) * 100.0)
    return {
        "n_ants": int(len(z_true)),
        "log10_MAE": log_mae,
        "GMFE": float(10.0 ** log_mae),
        "MAPE": float(np.mean(ape)),
        "MedAPE": float(np.median(ape)),
        "R2_log10": r2,
        "SRCC": srcc,
        "cal_slope": float(slope),
        "cal_intercept": float(intercept),
        "wasserstein_log10": w1,
        "ks_stat": float(ks_res.statistic),
        "ks_p": float(ks_res.pvalue),
        "total_biomass_err_pct": tot_bio_err,
    }


def bootstrap_ant_ci(z_true: np.ndarray, z_pred: np.ndarray, n_boot: int = 10000, seed: int = 42) -> Dict[str, Tuple[float, float]]:
    rng = np.random.default_rng(seed)
    n = len(z_true)
    idx = rng.integers(0, n, size=(n_boot, n))
    zt = z_true[idx]
    zp = z_pred[idx]

    log_maes = np.mean(np.abs(zp - zt), axis=1)
    gmfes = 10.0 ** log_maes
    mt = 10.0 ** zt
    mp = 10.0 ** zp
    apes = np.abs(mp - mt) / mt * 100.0
    mapes = np.mean(apes, axis=1)
    medapes = np.median(apes, axis=1)
    ss_res = np.sum((zp - zt) ** 2, axis=1)
    ss_tot = np.sum((zt - np.mean(zt, axis=1, keepdims=True)) ** 2, axis=1)
    r2s = 1.0 - ss_res / np.clip(ss_tot, 1e-12, None)

    def ci(arr):
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    return {
        "log10_MAE_ci95": ci(log_maes),
        "GMFE_ci95": ci(gmfes),
        "MAPE_ci95": ci(mapes),
        "MedAPE_ci95": ci(medapes),
        "R2_log10_ci95": ci(r2s),
    }


def paired_bootstrap_diff(
    ant_a: pd.DataFrame,
    ant_b: pd.DataFrame,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired ant-level bootstrap of (model_a - model_b) on log10_MAE and MAPE. Negative delta = model_a better."""
    m = ant_a[["ant_id", "z_true", "z_pred"]].merge(
        ant_b[["ant_id", "z_pred"]], on="ant_id", suffixes=("_a", "_b")
    )
    zt = m["z_true"].to_numpy()
    ea = np.abs(m["z_pred_a"].to_numpy() - zt)
    eb = np.abs(m["z_pred_b"].to_numpy() - zt)
    diff = ea - eb  # negative means A has lower error than B

    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diff[idx], axis=1)
    obs = float(np.mean(diff))
    p_two = float(2.0 * min(np.mean(boot_means <= 0.0), np.mean(boot_means >= 0.0)))
    return {
        "n_paired_ants": int(n),
        "delta_log10_MAE": obs,
        "ci95": [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))],
        "p_value": min(1.0, p_two),
    }


def cross_camera_agreement(df: pd.DataFrame) -> Dict[str, float]:
    """Compute instantaneous cross-camera consistency across synchronized (ant_id, frame_id) triplets."""
    if "camera" not in df.columns or "frame_id" not in df.columns:
        return {}
    sub = df[["ant_id", "frame_id", "camera", "pred_mg"]].dropna().copy()
    sub["z_pred"] = np.log10(np.clip(sub["pred_mg"].to_numpy(dtype=np.float64), 1e-4, None))
    piv = sub.pivot_table(index=["ant_id", "frame_id"], columns="camera", values="z_pred", aggfunc="first").dropna()
    if len(piv) < 100:
        return {}
    cams = list(piv.columns)
    res = {"n_sync_triplets": int(len(piv)), "cameras": [str(c) for c in cams]}
    pair_mads, pair_rs = [], []
    for i in range(len(cams)):
        for j in range(i + 1, len(cams)):
            a = piv[cams[i]].to_numpy()
            b = piv[cams[j]].to_numpy()
            mad = float(np.mean(np.abs(a - b)))
            r = float(np.corrcoef(a, b)[0, 1])
            key = f"{cams[i]}_vs_{cams[j]}"
            res[f"{key}_log10_MAD"] = mad
            res[f"{key}_ratio_factor"] = float(10.0 ** mad)
            res[f"{key}_r"] = r
            pair_mads.append(mad)
            pair_rs.append(r)
    res["mean_pairwise_log10_MAD"] = float(np.mean(pair_mads))
    res["mean_pairwise_r"] = float(np.mean(pair_rs))
    # Instantaneous 3-camera spread (within-triplet SD averaged across all synchronized frames)
    mat = piv.to_numpy()
    res["within_triplet_log10_SD"] = float(np.mean(np.std(mat, axis=1, ddof=1)))
    return res


def error_vs_k_frames(
    df: pd.DataFrame,
    ks: List[int] = [1, 2, 5, 10, 20, 50, 100],
    n_trials: int = 50,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Repeated random subsampling of k frames per ant -> median prediction -> ant-level log10_MAE, MAPE, R2."""
    rng = np.random.default_rng(seed)
    groups = []
    for aid, g in df.groupby("ant_id", observed=True):
        groups.append((
            float(np.log10(max(float(g["mass_mg"].iloc[0]), 1e-4))),
            np.log10(np.clip(g["pred_mg"].to_numpy(dtype=np.float64), 1e-4, None)),
        ))
    z_true = np.array([x[0] for x in groups], dtype=np.float64)
    m_true = 10.0 ** z_true
    ss_tot = float(np.sum((z_true - z_true.mean()) ** 2))

    out = {}
    for k in ks:
        maes, mapes, r2s = [], [], []
        for _ in range(n_trials):
            zp = np.empty(len(groups), dtype=np.float64)
            for i, (_, arr) in enumerate(groups):
                if len(arr) >= k:
                    idx = rng.choice(len(arr), size=k, replace=False)
                else:
                    idx = rng.choice(len(arr), size=k, replace=True)
                zp[i] = float(np.median(arr[idx]))
            maes.append(float(np.mean(np.abs(zp - z_true))))
            mp = 10.0 ** zp
            mapes.append(float(np.mean(np.abs(mp - m_true) / m_true) * 100.0))
            r2s.append(float(1.0 - np.sum((zp - z_true) ** 2) / ss_tot))
        out[str(k)] = {
            "log10_MAE_mean": float(np.mean(maes)),
            "log10_MAE_sd": float(np.std(maes)),
            "GMFE_mean": float(10.0 ** np.mean(maes)),
            "MAPE_mean": float(np.mean(mapes)),
            "MAPE_sd": float(np.std(mapes)),
            "R2_log10_mean": float(np.mean(r2s)),
        }
    # All frames
    zp_all = np.array([float(np.median(arr)) for _, arr in groups], dtype=np.float64)
    mp_all = 10.0 ** zp_all
    out["all"] = {
        "log10_MAE_mean": float(np.mean(np.abs(zp_all - z_true))),
        "log10_MAE_sd": 0.0,
        "GMFE_mean": float(10.0 ** np.mean(np.abs(zp_all - z_true))),
        "MAPE_mean": float(np.mean(np.abs(mp_all - m_true) / m_true) * 100.0),
        "MAPE_sd": 0.0,
        "R2_log10_mean": float(1.0 - np.sum((zp_all - z_true) ** 2) / ss_tot),
    }
    return out


def pool_5fold_runs(run_names: List[str], eval_split: str = "test_id") -> Dict:
    """Pool out-of-fold predictions across 5 folds (for ID-5Fold or LOEO-5Fold, n=100 unique ants)
    OR ensemble/average metrics across 5 folds for OOD Test-B / Test-A."""
    dfs = []
    fold_iccs = []
    fold_logmaes = []
    fold_mapes = []
    fold_frame_mapes = []
    fold_frame_logmaes = []
    fold_r2s = []
    for rn in run_names:
        rdir = RUNS_DIR / rn
        with open(rdir / "summary.json", "r", encoding="utf-8") as f:
            s = json.load(f)
        m = s["results"][eval_split]
        fold_iccs.append(float(m["precision"]["ICC_log10"]))
        fold_logmaes.append(float(m["ant_median"]["log10_MAE"]))
        fold_mapes.append(float(m["ant_median"]["MAPE"]))
        fold_r2s.append(float(m["ant_median"]["R2_log10"]))
        fold_frame_mapes.append(float(m["frame_all"]["MAPE"]))
        fold_frame_logmaes.append(float(m["frame_all"]["log10_MAE"]))
        pfile = rdir / f"preds_{eval_split}.parquet"
        if pfile.exists():
            dfs.append(pd.read_parquet(pfile))

    out = {
        "n_folds": len(run_names),
        "fold_ant_log10_MAE_mean": float(np.mean(fold_logmaes)),
        "fold_ant_log10_MAE_sd": float(np.std(fold_logmaes, ddof=1)) if len(fold_logmaes) > 1 else 0.0,
        "fold_ant_MAPE_mean": float(np.mean(fold_mapes)),
        "fold_ant_MAPE_sd": float(np.std(fold_mapes, ddof=1)) if len(fold_mapes) > 1 else 0.0,
        "fold_ant_R2_mean": float(np.mean(fold_r2s)),
        "fold_ant_R2_sd": float(np.std(fold_r2s, ddof=1)) if len(fold_r2s) > 1 else 0.0,
        "fold_frame_log10_MAE_mean": float(np.mean(fold_frame_logmaes)),
        "fold_frame_MAPE_mean": float(np.mean(fold_frame_mapes)),
        "fold_ICC_mean": float(np.mean(fold_iccs)),
        "fold_ICC_sd": float(np.std(fold_iccs, ddof=1)) if len(fold_iccs) > 1 else 0.0,
    }

    if dfs and eval_split == "test_id":
        # Out-of-fold pooling across all 100 distinct MultiCamAnts individuals!
        pooled = pd.concat(dfs, ignore_index=True)
        ant_df = ant_level_table(pooled)
        m_pool = compute_ant_metrics_from_arrays(ant_df["z_true"].to_numpy(), ant_df["z_pred"].to_numpy())
        ci_pool = bootstrap_ant_ci(ant_df["z_true"].to_numpy(), ant_df["z_pred"].to_numpy())
        out["pooled_n100"] = {**m_pool, **ci_pool}
        out["cross_camera"] = cross_camera_agreement(pooled)
        out["error_vs_k"] = error_vs_k_frames(pooled)
    elif dfs and eval_split in ("test_b", "test_a"):
        # For Test-B / Test-A, compute BOTH per-fold mean +/- SD AND 5-fold geometric-mean ensemble!
        base = dfs[0][["ant_id", "mass_mg"]].copy()
        log_preds = np.stack([np.log10(np.clip(d["pred_mg"].to_numpy(dtype=np.float64), 1e-4, None)) for d in dfs], axis=0)
        # Single-model average over folds (already above), PLUS 5-fold ensemble (mean in log10 space)
        base["pred_mg"] = 10.0 ** np.mean(log_preds, axis=0)
        ant_ens = ant_level_table(base)
        out["ensemble_5fold"] = {
            **compute_ant_metrics_from_arrays(ant_ens["z_true"].to_numpy(), ant_ens["z_pred"].to_numpy()),
            **bootstrap_ant_ci(ant_ens["z_true"].to_numpy(), ant_ens["z_pred"].to_numpy()),
        }
        # Single-fold representative error_vs_k averaged across folds
        ant_f0 = ant_level_table(dfs[0])
        out["fold0_ci"] = bootstrap_ant_ci(ant_f0["z_true"].to_numpy(), ant_f0["z_pred"].to_numpy())
        out["fold0_error_vs_k"] = error_vs_k_frames(dfs[0])
    return out


def list_all_runs():
    rows = []
    for p in sorted(RUNS_DIR.glob("*/summary.json")):
        with open(p, "r", encoding="utf-8") as f:
            s = json.load(f)
        a = s["args"]
        r = s["results"]
        if a["loss"] == "ce_5class":
            rows.append({
                "run": s["run_name"],
                "split": f"{a['split_type']}/{a['fold']}",
                "backbone": a["backbone"],
                "loss": a["loss"],
                "aug": a["aug"],
                "synth": a["synth"],
                "val_logMAE": r["val_full"]["classification_5class"]["frame_acc"] * 100,
                "id_logMAE": r["test_id"]["classification_5class"]["frame_acc"] * 100,
                "tb_logMAE": r["test_b"]["classification_5class"]["frame_acc"] * 100,
                "ta_logMAE": r["test_a"]["classification_5class"]["frame_acc"] * 100,
            })
        else:
            sr = s.get("scale_response") or {}
            rows.append({
                "run": s["run_name"],
                "split": f"{a['split_type']}/{a['fold']}",
                "backbone": a["backbone"],
                "loss": a["loss"],
                "aug": a["aug"],
                "synth": a["synth"],
                "val_logMAE": r["val_full"]["ant_median"]["log10_MAE"],
                "id_logMAE": r["test_id"]["ant_median"]["log10_MAE"],
                "id_MAPE": r["test_id"]["ant_median"]["MAPE"],
                "id_R2": r["test_id"]["ant_median"]["R2_log10"],
                "tb_logMAE": r["test_b"]["ant_median"]["log10_MAE"],
                "tb_MAPE": r["test_b"]["ant_median"]["MAPE"],
                "tb_R2": r["test_b"]["ant_median"]["R2_log10"],
                "ta_logMAE": r["test_a"]["ant_median"]["log10_MAE"],
                "ta_R2": r["test_a"]["ant_median"]["R2_log10"],
                "slope_id": sr.get("test_id", {}).get("narrow_scale_slope", np.nan),
                "slope_tb": sr.get("test_b", {}).get("narrow_scale_slope", np.nan),
                "min": s["total_wall_sec"] / 60.0,
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df_all = list_all_runs()
    if len(df_all):
        print(df_all.to_string(index=False))
    else:
        print("No completed runs yet.")
