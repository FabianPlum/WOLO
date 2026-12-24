"""
Step 1 Immediate Diagnostic Baselines (per Claude Opus 5.5 adversarial review):
  1. Trivial baselines:
     - Constant geometric mean (optimal for log10-MSE)
     - Constant log-median (optimal for log10-MAE)
     - Constant MAPE-optimal predictor (minimizes mean(|c - y|/y) on train set)
  2. 2-Parameter Morphometric Pixel-Area Ruler Baselines:
     - Segment the central ant foreground in each 128x128 crop (background-contrast thresholding
       anchored to crop center), compute apparent pixel area A_px, and fit:
         (a) Camera-blind ruler:  log10(mass) = a + b * log10(A_px)
         (b) Camera-aware ruler:  log10(mass) = a_cam + b * log10(A_px)
     - Evaluate across all 5 ID folds (n=100 ants), all 5 LOEO folds (n=100 ants), Test-B (153 ants), Test-A (140 bouts)!
     - Tells us IMMEDIATELY how much raw apparent pixel size explains vs what requires allometric deep learning!
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\Users\Legos\dev\WOLO")
sys.path.insert(0, str(ROOT))

from wolo_v2.dataset import ARCHIVE_NAMES, ARCHIVE_PATHS, ARCHIVE_TO_ID
from wolo_v2.metrics import evaluate_predictions

INDEX_PATH = ROOT / "data_cache" / "master_index.parquet"
SPLITS_PATH = ROOT / "data_cache" / "splits_v2.json"
OUT_DIR = ROOT / "runs" / "baselines"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def estimate_ant_pixel_area(img_bgr: np.ndarray) -> float:
    """Robust foreground segmentation of the centered ant relative to border background statistics.
    Works across dark-on-light (plain, Test-A Petri dish) and textured backgrounds (soil, leaves, trail)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    # Border ring (outer 12 px) estimates local background distribution
    border = np.concatenate([
        gray[:12, :].ravel(), gray[-12:, :].ravel(),
        gray[12:-12, :12].ravel(), gray[12:-12, -12:].ravel(),
    ])
    bg_med = np.median(border)
    bg_mad = max(np.median(np.abs(border - bg_med)) * 1.4826, 6.0)

    # Ants are typically darker than background, or high contrast against background
    diff = np.abs(gray - bg_med)
    # Otsu on clipped diff map combined with MAD threshold
    diff_u8 = np.clip(diff, 0, 255).astype(np.uint8)
    otsu_t, _ = cv2.threshold(diff_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = max(float(otsu_t), 2.5 * bg_mad, 15.0)
    mask = (diff > thresh).astype(np.uint8)

    # Morphological cleanup
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k3)

    # Connected components: keep component overlapping/closest to the central 32x32 box
    num_labels, labels, stats_cc, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return 10.0  # fallback minimum area

    cx, cy = w * 0.5, h * 0.5
    # Prefer components touching central 24x24 region; else nearest component with area >= 8
    center_labels = set(np.unique(labels[52:76, 52:76])) - {0}
    if center_labels:
        # Take largest component touching the center box
        best = max(center_labels, key=lambda l: stats_cc[l, cv2.CC_STAT_AREA])
        area = float(stats_cc[best, cv2.CC_STAT_AREA])
    else:
        best_dist = 1e9
        area = 10.0
        for l in range(1, num_labels):
            a = stats_cc[l, cv2.CC_STAT_AREA]
            if a < 8:
                continue
            d = (centroids[l, 0] - cx) ** 2 + (centroids[l, 1] - cy) ** 2
            if d < best_dist:
                best_dist = d
                area = float(a)
    return max(area, 4.0)


def extract_areas(df: pd.DataFrame, label: str) -> np.ndarray:
    t0 = time.perf_counter()
    aids = df["archive"].astype(str).map(ARCHIVE_TO_ID).to_numpy(dtype=np.int8)
    offs = df["offset"].to_numpy(dtype=np.int64)
    szs = df["size"].to_numpy(dtype=np.int32)
    areas = np.empty(len(df), dtype=np.float32)

    handles = [open(ARCHIVE_PATHS[k], "rb") for k in ARCHIVE_NAMES]
    try:
        for i in range(len(df)):
            fh = handles[int(aids[i])]
            fh.seek(int(offs[i]))
            buf = fh.read(int(szs[i]))
            img = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
            areas[i] = estimate_ant_pixel_area(img)
    finally:
        for fh in handles:
            fh.close()
    print(f"  Extracted {len(df):,d} pixel areas for {label} in {time.perf_counter()-t0:.1f}s (median={np.median(areas):.0f} px)", flush=True)
    return areas


def mape_optimal_constant(y_train: np.ndarray) -> float:
    """Exact minimizer of mean(|c - y| / y) = weighted median with weights w_i = 1 / y_i."""
    order = np.argsort(y_train)
    ys = y_train[order].astype(np.float64)
    ws = 1.0 / np.clip(ys, 1e-4, None)
    cdf = np.cumsum(ws) / np.sum(ws)
    idx = int(np.searchsorted(cdf, 0.5))
    return float(ys[min(idx, len(ys) - 1)])


def main():
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)

    df = pd.read_parquet(INDEX_PATH)
    # Sample 300 evenly spaced frames per (ant, cam) from MultiCamAnts (~90k frames across all 100 ants & 3 cams)
    # and ALL 30,506 frames of Test-B and ALL 4,944 frames of Test-A!
    mca = df[df["dataset"] == "multicamants"]
    take_idx = []
    for _, grp_idx in mca.groupby(["ant_id", "camera"], observed=True).groups.items():
        pos = np.linspace(0, len(grp_idx) - 1, min(300, len(grp_idx)), dtype=int)
        take_idx.append(np.asarray(grp_idx)[pos])
    mca_sub = mca.loc[np.concatenate(take_idx)].reset_index(drop=True)
    test_b = df[df["dataset"] == "test_b"].reset_index(drop=True)
    test_a = df[df["dataset"] == "test_a"].reset_index(drop=True)

    print("Extracting foreground segmented pixel areas...", flush=True)
    mca_sub["area_px"] = extract_areas(mca_sub, "MultiCamAnts (300/ant/cam)")
    test_b["area_px"] = extract_areas(test_b, "Test-B (100% frames)")
    test_a["area_px"] = extract_areas(test_a, "Test-A (100% frames)")

    # Report raw correlation between log10(area_px) and log10(mass_mg) by dataset & camera!
    print("\n=== RAW PIXEL-AREA vs MASS DIAGNOSTIC (r, slope of log10(area) vs log10(mass)) ===")
    area_diag = {}
    for label, dsub in [("MultiCamAnts_ALL", mca_sub), ("Test-B_OAK-D", test_b), ("Test-A_ALL", test_a)]:
        for cam in ["ALL"] + sorted(dsub["camera"].astype(str).unique().tolist()):
            g = dsub if cam == "ALL" else dsub[dsub["camera"].astype(str) == cam]
            if len(g) < 50:
                continue
            ga = g.groupby("ant_id", observed=True).agg(mass=("mass_mg", "first"), area=("area_px", "median"))
            xm = np.log10(ga["mass"].to_numpy())
            xa = np.log10(ga["area"].to_numpy())
            r = float(np.corrcoef(xm, xa)[0, 1])
            sl, ic = np.polyfit(xm, xa, 1)
            key = f"{label}__{cam}"
            area_diag[key] = {"n_ants": int(len(ga)), "pearson_r": r, "log_area_vs_log_mass_slope": float(sl), "median_area_px": float(np.median(ga["area"]))}
            print(f"  {key:28s} | ants={len(ga):3d} | r={r:.3f} | slope(logA/logM)={sl:.3f} (isometry=0.667) | med_area={np.median(ga['area']):6.0f} px")

    # Evaluate Trivial + Pixel-Area Ruler baselines across ID-5Fold (pooled n=100) and LOEO-5Fold (pooled n=100) + Test-B + Test-A
    summary = {"area_diagnostic": area_diag, "baselines": {}}

    for split_name, fold_dict in [("ID_5fold", splits["id_5fold"]), ("LOEO_5fold", splits["loeo_5fold"])]:
        pooled_preds = {k: [] for k in ["const_geomean", "const_mape_opt", "pixel_area_blind", "pixel_area_cam_aware"]}
        tb_preds = {k: [] for k in ["const_geomean", "const_mape_opt", "pixel_area_blind"]}
        ta_preds = {k: [] for k in ["const_geomean", "const_mape_opt", "pixel_area_blind"]}

        for fold_name, s in fold_dict.items():
            tr = mca_sub[mca_sub["ant_id"].isin(s["train"])]
            te = mca_sub[mca_sub["ant_id"].isin(s["test"])].copy()

            # Ant-balanced training masses
            tr_ant = tr.groupby("ant_id", observed=True)["mass_mg"].first().to_numpy()
            c_geo = float(10.0 ** np.mean(np.log10(tr_ant)))
            c_mape = mape_optimal_constant(tr_ant)

            # Fit blind pixel-area ruler: log10(mass) = a + b * log10(area)
            x_tr = np.log10(tr["area_px"].to_numpy(dtype=np.float64))
            y_tr = np.log10(tr["mass_mg"].to_numpy(dtype=np.float64))
            b_blind, a_blind = np.polyfit(x_tr, y_tr, 1)

            # Fit camera-aware pixel-area ruler: per-camera intercept + shared or per-camera slope
            cam_models = {}
            for cam, gc_tr in tr.groupby("camera", observed=True):
                bc, ac = np.polyfit(np.log10(gc_tr["area_px"].to_numpy(dtype=np.float64)), np.log10(gc_tr["mass_mg"].to_numpy(dtype=np.float64)), 1)
                cam_models[str(cam)] = (float(bc), float(ac))

            for key, pred_arr in [
                ("const_geomean", np.full(len(te), c_geo, dtype=np.float32)),
                ("const_mape_opt", np.full(len(te), c_mape, dtype=np.float32)),
                ("pixel_area_blind", (10.0 ** (a_blind + b_blind * np.log10(te["area_px"].to_numpy(dtype=np.float64)))).astype(np.float32)),
            ]:
                p = te[["ant_id", "background", "camera", "frame_id", "mass_mg"]].copy()
                p["pred_mg"] = np.clip(pred_arr, 0.05, 200.0)
                pooled_preds[key].append(p)

            # Camera-aware on test
            p_cam = te[["ant_id", "background", "camera", "frame_id", "mass_mg"]].copy()
            pred_c = np.empty(len(te), dtype=np.float32)
            for cam, idx in te.groupby("camera", observed=True).groups.items():
                bc, ac = cam_models[str(cam)]
                pos = te.index.get_indexer(idx)
                pred_c[pos] = np.clip(10.0 ** (ac + bc * np.log10(te.loc[idx, "area_px"].to_numpy(dtype=np.float64))), 0.05, 200.0)
            p_cam["pred_mg"] = pred_c
            pooled_preds["pixel_area_cam_aware"].append(p_cam)

            # Also evaluate blind ruler + constants on Test-B and Test-A (fold 0 / average across folds)
            if fold_name == list(fold_dict.keys())[0]:
                for tname, tdf, store in [("test_b", test_b, tb_preds), ("test_a", test_a, ta_preds)]:
                    for key, pred_arr in [
                        ("const_geomean", np.full(len(tdf), c_geo, dtype=np.float32)),
                        ("const_mape_opt", np.full(len(tdf), c_mape, dtype=np.float32)),
                        ("pixel_area_blind", np.clip(10.0 ** (a_blind + b_blind * np.log10(tdf["area_px"].to_numpy(dtype=np.float64))), 0.05, 200.0).astype(np.float32)),
                    ]:
                        pt = tdf[["ant_id", "background", "camera", "frame_id", "mass_mg"]].copy()
                        pt["pred_mg"] = pred_arr
                        store[key] = evaluate_predictions(pt, compute_extra=True)

                # Also OAK-D-calibrated pixel-area ruler evaluated on Test-B (which uses OAK-D!)
                bc_oak, ac_oak = cam_models["OAK-D"]
                pt_oak = test_b[["ant_id", "background", "camera", "frame_id", "mass_mg"]].copy()
                pt_oak["pred_mg"] = np.clip(10.0 ** (ac_oak + bc_oak * np.log10(test_b["area_px"].to_numpy(dtype=np.float64))), 0.05, 200.0).astype(np.float32)
                tb_preds["pixel_area_oakd_calibrated"] = evaluate_predictions(pt_oak, compute_extra=True)

        summary["baselines"][split_name] = {}
        print(f"\n=== BASELINES ON {split_name} (POOLED n=100 ANTS) ===")
        for key, dfs in pooled_preds.items():
            full_p = pd.concat(dfs, ignore_index=True)
            m = evaluate_predictions(full_p, compute_extra=True)
            summary["baselines"][split_name][key] = m
            am = m["ant_median"]
            fa = m["frame_all"]
            pr = m["precision"]
            print(f"  {key:24s} | ant_logMAE={am['log10_MAE']:.4f} (GMFE={am['GMFE']:.3f}x, MAPE={am['MAPE']:6.1f}%, R2={am['R2_log10']:+.3f}) | frame_logMAE={fa['log10_MAE']:.4f} | ICC={pr['ICC_log10']:.3f} slope={am['cal_slope']:.2f}")

        if split_name == "ID_5fold":
            summary["baselines"]["test_b"] = tb_preds
            summary["baselines"]["test_a"] = ta_preds
            print("\n=== BASELINES ON TEST-B (CORVIN9000, 153 ANTS) & TEST-A (140 BOUTS) ===")
            for tname, store in [("TEST-B", tb_preds), ("TEST-A", ta_preds)]:
                for key, m in store.items():
                    am = m["ant_median"]
                    fa = m["frame_all"]
                    pr = m["precision"]
                    print(f"  {tname} | {key:26s} | ant_logMAE={am['log10_MAE']:.4f} (GMFE={am['GMFE']:.3f}x, MAPE={am['MAPE']:6.1f}%, R2={am['R2_log10']:+.3f}) | frame_MAPE={fa['MAPE']:6.1f}% | ICC={pr['ICC_log10']:.3f}")

    with open(OUT_DIR / "baselines_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved baseline diagnostics to {OUT_DIR / 'baselines_summary.json'}")


if __name__ == "__main__":
    main()

