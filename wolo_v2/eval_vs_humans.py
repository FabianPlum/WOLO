import json, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(r"C:\Users\Legos\dev\WOLO")
RUNS = ROOT / "runs"

EDGES5 = np.array([0.0, 2.15, 4.70, 10.25, 24.40, 1000.0])
print("5-class edges (mg):", np.round(EDGES5, 2))

def mass_to_c5(m):
    return np.clip(np.searchsorted(EDGES5[1:-1], m, side="right"), 0, 4)

def eval_single_and_ant(pfile):
    df = pd.read_parquet(pfile)
    m_t = df["mass_mg"].to_numpy(dtype=np.float64)
    m_p = np.clip(df["pred_mg"].to_numpy(dtype=np.float64), 1e-4, None)
    c_t = df["class5"].to_numpy(dtype=np.int64)
    c_p = mass_to_c5(m_p)

    # Single-frame metrics
    f_acc5 = float(np.mean(c_t == c_p) * 100.0)
    f_mape = float(np.mean(np.abs(m_p - m_t) / m_t) * 100.0)
    f_medape = float(np.median(np.abs(m_p - m_t) / m_t) * 100.0)
    zt, zp = np.log10(m_t), np.log10(m_p)
    f_r2_log = float(1.0 - np.sum((zp - zt)**2) / np.sum((zt - zt.mean())**2))
    f_r2_lin = float(1.0 - np.sum((m_p - m_t)**2) / np.sum((m_t - m_t.mean())**2))
    f_srcc = float(pd.Series(m_t).corr(pd.Series(m_p), method="spearman"))

    # Ant-median metrics
    g = df.groupby("ant_id", observed=True).agg(mass_mg=("mass_mg","first"), pred_mg=("pred_mg","median"), class5=("class5","first"))
    am_t = g["mass_mg"].to_numpy(dtype=np.float64)
    am_p = np.clip(g["pred_mg"].to_numpy(dtype=np.float64), 1e-4, None)
    ac_t = g["class5"].to_numpy(dtype=np.int64)
    ac_p = mass_to_c5(am_p)
    a_acc5 = float(np.mean(ac_t == ac_p) * 100.0)
    a_mape = float(np.mean(np.abs(am_p - am_t) / am_t) * 100.0)
    a_medape = float(np.median(np.abs(am_p - am_t) / am_t) * 100.0)
    azt, azp = np.log10(am_t), np.log10(am_p)
    a_r2_log = float(1.0 - np.sum((azp - azt)**2) / np.sum((azt - azt.mean())**2))
    a_r2_lin = float(1.0 - np.sum((am_p - am_t)**2) / np.sum((am_t - am_t.mean())**2))
    return dict(f_acc5=f_acc5, f_mape=f_mape, f_medape=f_medape, f_r2_log=f_r2_log, f_r2_lin=f_r2_lin, f_srcc=f_srcc,
                a_acc5=a_acc5, a_mape=a_mape, a_medape=a_medape, a_r2_log=a_r2_log, a_r2_lin=a_r2_lin)

models = [
    ("ConvNeXt-D3 (std)",       "stageA_id_fold_0_convnextD3_standard"),
    ("ConvNeXt-D3 (photo)",     "stageA_id_fold_0_convnextD3_photo_gray"),
    ("ConvNeXt-D3 (224)",       "stageC1_id_fold_0_convnext_tiny_dinov3_224_log_huber"),
    ("ViT-S-D3 (std)",          "stageBC_id_fold_0_vitD3_log_huber"),
    ("ViT-S-D3 (224)",          "stageC1_id_fold_0_vit_small_dinov3_224_log_huber"),
    ("ConvNeXt-D3 (LOEO std)",  "stageA_loeo_loeo_dry-leaves_convnextD3_standard"),
    ("ViT-S-D3 (LOEO std)",     "stageBC_loeo_loeo_dry-leaves_vitD3_log_huber"),
    ("WoloCNN (legacy)",        "stageC1_id_fold_0_wolo_cnn_log_huber"),
]

print("\n=== HUMAN BENCHMARK (Single-frame 5-class survey: 10 Val + 10 Test-A + 10 Test-B, ~6 s/image) ===")
print("  All Humans (n=14):  acc5 = 39.8% +/- 10.2% | MAPE = 114.8% +/- 52.8% | R2 = 0.563 +/- 0.20")
print("  Experts:            acc5 = 45.3%           | MAPE =  93.4%           | R2 = 0.697")
print("  Non-Experts:        acc5 = 37.6%           | MAPE = 126.6%           | R2 = 0.497\n")

for label, rn in models:
    res = {sp: eval_single_and_ant(RUNS / rn / f"preds_{sp}.parquet") for sp in ["test_id", "test_b", "test_a"]}
    eq_f_acc = np.mean([res[s]["f_acc5"] for s in ["test_id", "test_b", "test_a"]])
    eq_f_mape = np.mean([res[s]["f_mape"] for s in ["test_id", "test_b", "test_a"]])
    eq_f_r2log = np.mean([res[s]["f_r2_log"] for s in ["test_id", "test_b", "test_a"]])
    eq_f_r2lin = np.mean([res[s]["f_r2_lin"] for s in ["test_id", "test_b", "test_a"]])
    eq_a_acc = np.mean([res[s]["a_acc5"] for s in ["test_id", "test_b", "test_a"]])
    eq_a_mape = np.mean([res[s]["a_mape"] for s in ["test_id", "test_b", "test_a"]])
    eq_a_r2log = np.mean([res[s]["a_r2_log"] for s in ["test_id", "test_b", "test_a"]])
    tid, tb, ta = res["test_id"], res["test_b"], res["test_a"]
    print(f"{label:22s} | 1-FRAME Mix: acc5={eq_f_acc:5.1f}% MAPE={eq_f_mape:5.1f}% R2log={eq_f_r2log:.3f} R2lin={eq_f_r2lin:.3f} "
          f"|| ID({tid['f_acc5']:4.1f}%, {tid['f_mape']:4.1f}%) B({tb['f_acc5']:4.1f}%, {tb['f_mape']:4.1f}%) A({ta['f_acc5']:4.1f}%, {ta['f_mape']:4.1f}%)")
    print(f"{'':22s} | ANT-MED Mix: acc5={eq_a_acc:5.1f}% MAPE={eq_a_mape:5.1f}% R2log={eq_a_r2log:.3f}             "
          f"|| ID({tid['a_acc5']:4.1f}%, {tid['a_mape']:4.1f}%) B({tb['a_acc5']:4.1f}%, {tb['a_mape']:4.1f}%) A({ta['a_acc5']:4.1f}%, {ta['a_mape']:4.1f}%)")

