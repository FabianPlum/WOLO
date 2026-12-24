"""
Comprehensive, leak-free evaluation metrics for WOLO 2.0.
Computes BOTH frame-level (all frames & ant-macro) and ant-level (median over frames) metrics,
non-gameable precision (within-ant log10-SD + CoV + ICC + calibration slope),
ant-level cluster bootstrap 95% CIs, error vs frame count k, cross-camera agreement,
and Test-B colony mass-frequency distribution recovery (Wasserstein & KS distance).
"""
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot <= 1e-12:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def _compute_icc_log10(df: pd.DataFrame) -> float:
    """One-way random-effects ICC(1) on log10(pred_mg) grouped by ant_id.
    Constant predictor -> MSB=0, MSW=0 -> returns 0.0 (non-gameable)."""
    z = np.log10(np.clip(df["pred_mg"].to_numpy(dtype=np.float64), 1e-4, None))
    groups = df["ant_id"].astype(str).to_numpy()
    uniq, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    # Keep groups with >= 2 observations
    valid = counts >= 2
    if valid.sum() < 2:
        return float("nan")
    k = int(valid.sum())
    N = int(counts[valid].sum())
    # Group means and variances
    grand_mean = 0.0
    g_means = []
    g_counts = []
    ssw = 0.0
    for idx_u in np.where(valid)[0]:
        vals = z[inv == idx_u]
        m = vals.mean()
        g_means.append(m)
        g_counts.append(len(vals))
        ssw += np.sum((vals - m) ** 2)
    g_means = np.array(g_means)
    g_counts = np.array(g_counts, dtype=np.float64)
    grand_mean = np.sum(g_means * g_counts) / N
    ssb = np.sum(g_counts * (g_means - grand_mean) ** 2)
    msb = ssb / (k - 1)
    msw = ssw / (N - k)
    if msb + msw <= 1e-15:
        return 0.0
    # Unbalanced effective group size k0
    k0 = (N - np.sum(g_counts ** 2) / N) / (k - 1)
    denom = msb + (k0 - 1.0) * msw
    if denom <= 1e-15:
        return 0.0
    return float((msb - msw) / denom)


def _core_continuous_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    yt = np.clip(y_true.astype(np.float64), 1e-4, None)
    yp = np.clip(y_pred.astype(np.float64), 1e-4, None)
    zt = np.log10(yt)
    zp = np.log10(yp)

    abs_log_err = np.abs(zp - zt)
    ape = 100.0 * np.abs(yp - yt) / yt
    signed_log_err = zp - zt

    log10_mae = float(np.mean(abs_log_err))
    log10_medae = float(np.median(abs_log_err))
    log10_rmse = float(np.sqrt(np.mean((zp - zt) ** 2)))
    gmfe = float(10.0 ** log10_mae)  # Geometric mean fold error

    # Calibration slope & intercept on log10 scale
    if np.std(zt) > 1e-10 and np.std(zp) > 1e-10:
        slope, intercept = np.polyfit(zt, zp, 1)
        rho = float(stats.spearmanr(yt, yp).statistic)
    else:
        slope, intercept, rho = 0.0, float(np.mean(zp)), 0.0

    return {
        "n": int(len(yt)),
        "log10_MAE": log10_mae,
        "log10_MedAE": log10_medae,
        "log10_RMSE": log10_rmse,
        "GMFE": gmfe,
        "GMFE_pct": float(100.0 * (gmfe - 1.0)),
        "log10_bias": float(np.mean(signed_log_err)),
        "MAPE": float(np.mean(ape)),
        "MedAPE": float(np.median(ape)),
        "MAE_mg": float(np.mean(np.abs(yp - yt))),
        "RMSE_mg": float(np.sqrt(np.mean((yp - yt) ** 2))),
        "R2_log10": _safe_r2(zt, zp),
        "R2_linear": _safe_r2(yt, yp),
        "Spearman_rho": rho,
        "cal_slope": float(slope),
        "cal_intercept": float(intercept),
    }


def evaluate_predictions(
    pred_df: pd.DataFrame,
    is_5class: bool = False,
    compute_extra: bool = True,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict:
    """
    pred_df required columns: ['ant_id', 'mass_mg', 'pred_mg']
    optional columns: ['camera', 'background', 'frame_id', 'class5', 'pred_class5']
    """
    df = pred_df.copy()
    yt_all = df["mass_mg"].to_numpy(dtype=np.float64)
    yp_all = df["pred_mg"].to_numpy(dtype=np.float64)

    # 1. Frame-level (all frames unweighted)
    frame_all = _core_continuous_metrics(yt_all, yp_all)

    # 2. Per-ant aggregation (median predicted mass across all frames of that ant)
    df["log10_pred"] = np.log10(np.clip(yp_all, 1e-4, None))
    df["log10_true"] = np.log10(np.clip(yt_all, 1e-4, None))
    df["abs_log10_err"] = np.abs(df["log10_pred"] - df["log10_true"])
    df["ape"] = 100.0 * np.abs(yp_all - yt_all) / np.clip(yt_all, 1e-4, None)

    ant_grp = df.groupby("ant_id", observed=True).agg(
        mass_mg=("mass_mg", "first"),
        pred_median_mg=("pred_mg", "median"),
        pred_mean_mg=("pred_mg", "mean"),
        pred_std_mg=("pred_mg", "std"),
        log10_pred_sd=("log10_pred", "std"),
        frame_log10_mae=("abs_log10_err", "mean"),
        frame_mape=("ape", "mean"),
        n_frames=("pred_mg", "size"),
    ).reset_index()

    # Ant-macro frame-level (every ant weighted equally regardless of frame count)
    frame_ant_macro = {
        "n_ants": int(len(ant_grp)),
        "log10_MAE": float(ant_grp["frame_log10_mae"].mean()),
        "GMFE": float(10.0 ** ant_grp["frame_log10_mae"].mean()),
        "MAPE": float(ant_grp["frame_mape"].mean()),
    }

    # Ant-level aggregated (track median)
    ant_median = _core_continuous_metrics(
        ant_grp["mass_mg"].to_numpy(), ant_grp["pred_median_mg"].to_numpy()
    )

    # Within-individual precision (paired with ICC and calibration slope!)
    multi = ant_grp[ant_grp["n_frames"] >= 2]
    within_log10_sd = float(multi["log10_pred_sd"].mean()) if len(multi) else float("nan")
    within_cov = float((multi["pred_std_mg"] / multi["pred_mean_mg"].clip(lower=1e-4)).mean()) if len(multi) else float("nan")
    icc = _compute_icc_log10(df)

    # Colony mass-frequency distribution recovery (ant-level log10 distributions)
    zt_ant = np.log10(np.clip(ant_grp["mass_mg"].to_numpy(dtype=np.float64), 1e-4, None))
    zp_ant = np.log10(np.clip(ant_grp["pred_median_mg"].to_numpy(dtype=np.float64), 1e-4, None))
    w1_log10 = float(stats.wasserstein_distance(zt_ant, zp_ant))
    ks_stat = float(stats.ks_2samp(zt_ant, zp_ant).statistic)

    out = {
        "frame_all": frame_all,
        "frame_ant_macro": frame_ant_macro,
        "ant_median": ant_median,
        "precision": {
            "within_ant_log10_SD": within_log10_sd,
            "within_ant_CoV": within_cov,
            "ICC_log10": icc,
            "ant_cal_slope": ant_median["cal_slope"],
        },
        "distribution_recovery": {
            "wasserstein_log10": w1_log10,
            "ks_log10": ks_stat,
            "true_log10_sd": float(np.std(zt_ant)),
            "pred_log10_sd": float(np.std(zp_ant)),
            "tail_compression_ratio": float(np.std(zp_ant) / max(np.std(zt_ant), 1e-9)),
        },
    }

    # Ant-level cluster bootstrap 95% CIs
    if compute_extra and len(ant_grp) >= 5:
        rng = np.random.default_rng(seed)
        n_ants = len(ant_grp)
        yt_a = ant_grp["mass_mg"].to_numpy(dtype=np.float64)
        yp_a = ant_grp["pred_median_mg"].to_numpy(dtype=np.float64)
        flm_a = ant_grp["frame_log10_mae"].to_numpy(dtype=np.float64)
        fm_a = ant_grp["frame_mape"].to_numpy(dtype=np.float64)
        zt_a = np.log10(np.clip(yt_a, 1e-4, None))
        zp_a = np.log10(np.clip(yp_a, 1e-4, None))
        err_a = np.abs(zp_a - zt_a)
        ape_a = 100.0 * np.abs(yp_a - yt_a) / np.clip(yt_a, 1e-4, None)

        idx = rng.integers(0, n_ants, size=(n_boot, n_ants))
        out["bootstrap_95ci"] = {
            "ant_log10_MAE": [float(x) for x in np.percentile(err_a[idx].mean(axis=1), [2.5, 97.5])],
            "ant_MAPE": [float(x) for x in np.percentile(ape_a[idx].mean(axis=1), [2.5, 97.5])],
            "frame_macro_log10_MAE": [float(x) for x in np.percentile(flm_a[idx].mean(axis=1), [2.5, 97.5])],
            "frame_macro_MAPE": [float(x) for x in np.percentile(fm_a[idx].mean(axis=1), [2.5, 97.5])],
        }

        # Error vs frame count k in {1, 5, 20, 50, all}
        k_curve = {}
        grouped_preds = [
            (float(g["mass_mg"].iloc[0]), g["pred_mg"].to_numpy(dtype=np.float64))
            for _, g in df.groupby("ant_id", observed=True)
        ]
        for k in [1, 5, 20, 50]:
            k_log_maes, k_mapes = [], []
            for rep in range(25):
                errs_l, errs_m = [], []
                for gt_m, arr in grouped_preds:
                    take = min(k, len(arr))
                    samp = rng.choice(arr, size=take, replace=False)
                    med = float(np.median(samp))
                    errs_l.append(abs(np.log10(max(med, 1e-4)) - np.log10(max(gt_m, 1e-4))))
                    errs_m.append(100.0 * abs(med - gt_m) / max(gt_m, 1e-4))
                k_log_maes.append(np.mean(errs_l))
                k_mapes.append(np.mean(errs_m))
            k_curve[str(k)] = {
                "log10_MAE": float(np.mean(k_log_maes)),
                "MAPE": float(np.mean(k_mapes)),
            }
        k_curve["all"] = {
            "log10_MAE": ant_median["log10_MAE"],
            "MAPE": ant_median["MAPE"],
        }
        out["error_vs_k_frames"] = k_curve

    # Per-camera breakdown if camera column exists
    if "camera" in df.columns and df["camera"].nunique() > 1:
        per_cam = {}
        for cam, g in df.groupby("camera", observed=True):
            per_cam[str(cam)] = {
                "frame_all": _core_continuous_metrics(g["mass_mg"].to_numpy(), g["pred_mg"].to_numpy()),
            }
            ag = g.groupby("ant_id", observed=True).agg(mass_mg=("mass_mg", "first"), pred_mg=("pred_mg", "median"))
            per_cam[str(cam)]["ant_median"] = _core_continuous_metrics(ag["mass_mg"].to_numpy(), ag["pred_mg"].to_numpy())
        out["per_camera"] = per_cam

        # Cross-camera instantaneous agreement if frame_id exists (MultiCamAnts synchronized views!)
        if "frame_id" in df.columns and compute_extra:
            # Pivot on (ant_id, frame_id) -> cameras
            sub = df[["ant_id", "frame_id", "camera", "log10_pred"]].drop_duplicates(["ant_id", "frame_id", "camera"])
            piv = sub.pivot(index=["ant_id", "frame_id"], columns="camera", values="log10_pred").dropna()
            if len(piv) >= 100:
                cams = list(piv.columns)
                pairs = {}
                for i in range(len(cams)):
                    for j in range(i + 1, len(cams)):
                        c1, c2 = cams[i], cams[j]
                        diff = np.abs(piv[c1].to_numpy() - piv[c2].to_numpy())
                        r = float(np.corrcoef(piv[c1].to_numpy(), piv[c2].to_numpy())[0, 1])
                        pairs[f"{c1}_vs_{c2}"] = {
                            "n_sync_frames": int(len(piv)),
                            "mean_abs_log10_diff": float(np.mean(diff)),
                            "GMFD": float(10.0 ** np.mean(diff)),
                            "pearson_r_log10": r,
                        }
                out["cross_camera_sync"] = pairs

    # Dedicated 5-class classification metrics ONLY when model is a 5-class classifier
    if is_5class and "class5" in df.columns and "pred_class5" in df.columns:
        y_c = df["class5"].to_numpy(dtype=np.int64)
        p_c = df["pred_class5"].to_numpy(dtype=np.int64)
        acc_all = float(np.mean(y_c == p_c))
        # Per-class recall & macro-F1
        f1s = []
        cm = np.zeros((5, 5), dtype=np.int64)
        for yt_i, yp_i in zip(y_c, p_c):
            if 0 <= yt_i < 5 and 0 <= yp_i < 5:
                cm[yt_i, yp_i] += 1
        for c in range(5):
            tp = cm[c, c]
            fp = cm[:, c].sum() - tp
            fn = cm[c, :].sum() - tp
            denom = 2 * tp + fp + fn
            f1s.append(float(2 * tp / denom) if denom > 0 else 0.0)
        # Ant-level mode accuracy
        ant_c = df.groupby("ant_id", observed=True).agg(
            class5=("class5", "first"),
            pred_mode=("pred_class5", lambda s: int(stats.mode(s, keepdims=False).mode)),
        )
        out["classification_5class"] = {
            "frame_acc": acc_all,
            "frame_macro_f1": float(np.mean(f1s)),
            "ant_mode_acc": float(np.mean(ant_c["class5"] == ant_c["pred_mode"])),
            "confusion_matrix": cm.tolist(),
        }

    return out
