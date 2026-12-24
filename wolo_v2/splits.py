"""
Frozen, deterministic, zero-leakage split generator for WOLO 2.0.
Produces data_cache/splits_v2.json containing:
  1. id_5fold:   5 rotated 60/20/20 Latin-square identity splits (each of 100 ants tested once)
  2. loeo_5fold: 5 matched-size 60/20/20 Leave-One-Environment-Out splits (val strictly from seen bgs)
  3. lmo:        Leave-Mass-Classes-Out interpolation split (classes 3, 7, 11, 15 held out = 20 ants)
  4. All splits strictly enforce 0% ant_id overlap across train / val / test.
"""
import json
import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\Users\Legos\dev\WOLO")
INDEX_PATH = ROOT / "data_cache" / "master_index.parquet"
SPLITS_PATH = ROOT / "data_cache" / "splits_v2.json"

BACKGROUNDS = ["plain", "plain-fragments", "brown-forest", "dry-soil", "dry-leaves"]


def build_splits():
    df = pd.read_parquet(INDEX_PATH, columns=["dataset", "ant_id", "background", "class20", "mass_mg", "camera"])
    mca = df[df["dataset"] == "multicamants"]

    # Unique 100 ants table: (ant_id, background, class20, mass_mg, n_frames, n_cams)
    ant_meta = (
        mca.groupby("ant_id", observed=True)
        .agg(
            background=("background", "first"),
            class20=("class20", "first"),
            mass_mg=("mass_mg", "first"),
            n_frames=("camera", "size"),
            n_cams=("camera", "nunique"),
        )
        .reset_index()
    )
    assert len(ant_meta) == 100, f"Expected 100 MultiCamAnts individuals, got {len(ant_meta)}"

    # Map (bg, class20) -> ant_id
    grid = {}
    for _, row in ant_meta.iterrows():
        grid[(str(row["background"]), int(row["class20"]))] = str(row["ant_id"])
    assert len(grid) == 100, "Expected exact 5 backgrounds x 20 classes grid"

    # 1. ID-5Fold: Latin-square partitioning into 5 disjoint 20-ant groups
    # Group g in {0..4}: for each class c in 0..19, pick bg_idx = (c + g) % 5
    # Each group has exactly 20 ants: 1 per class20, 4 per background!
    groups = {g: [] for g in range(5)}
    for c in range(20):
        for g in range(5):
            bg = BACKGROUNDS[(c + g) % 5]
            groups[g].append(grid[(bg, c)])

    id_5fold = {}
    for k in range(5):
        test_ants = sorted(groups[k])
        val_ants = sorted(groups[(k + 1) % 5])
        train_ants = sorted(
            a for g in range(5) if g not in (k, (k + 1) % 5) for a in groups[g]
        )
        assert len(train_ants) == 60 and len(val_ants) == 20 and len(test_ants) == 20
        assert set(train_ants).isdisjoint(val_ants)
        assert set(train_ants).isdisjoint(test_ants)
        assert set(val_ants).isdisjoint(test_ants)
        id_5fold[f"fold_{k}"] = {
            "train": train_ants,
            "val": val_ants,
            "test": test_ants,
        }

    # Verify union of test ants across all 5 ID folds is all 100 unique ants
    all_id_test = [a for f in id_5fold.values() for a in f["test"]]
    assert len(all_id_test) == 100 and len(set(all_id_test)) == 100

    # 2. LOEO-5Fold: Matched-size 60/20/20 Leave-One-Environment-Out
    # Hold out 1 background (20 ants = test).
    # From remaining 4 seen backgrounds (80 ants, 4 per class):
    # Pick 1 val ant per class (5 per seen background, strictly avoiding MCA_plain-fragments_00015 for Val).
    # Remaining 60 ants (3 per class, 15 per seen background) = Train!
    loeo_5fold = {}
    incomplete_ant = "MCA_plain-fragments_00015"
    for b_idx, test_bg in enumerate(BACKGROUNDS):
        seen_bgs = [b for b in BACKGROUNDS if b != test_bg]
        test_ants = sorted(grid[(test_bg, c)] for c in range(20))
        val_ants = []
        train_ants = []
        # Deterministic stratified selection of 1 val ant per class across the 4 seen_bgs (5 ants per seen bg)
        # Ensure incomplete_ant is never selected for val
        val_bg_for_class = [seen_bgs[(c + b_idx) % 4] for c in range(20)]
        # If class 2 picked plain-fragments (incomplete_ant), swap its bg assignment with another class in same bg cycle
        if test_bg != "plain-fragments" and grid[(val_bg_for_class[2], 2)] == incomplete_ant:
            # Find a class c_swap != 2 whose val bg != plain-fragments, and swap to preserve exact 5-per-bg balance
            for c_swap in range(20):
                if c_swap != 2 and val_bg_for_class[c_swap] != "plain-fragments":
                    val_bg_for_class[2], val_bg_for_class[c_swap] = val_bg_for_class[c_swap], val_bg_for_class[2]
                    break
        for c in range(20):
            v_bg = val_bg_for_class[c]
            for bg in seen_bgs:
                aid = grid[(bg, c)]
                if bg == v_bg:
                    val_ants.append(aid)
                else:
                    train_ants.append(aid)
        train_ants.sort()
        val_ants.sort()
        assert len(train_ants) == 60 and len(val_ants) == 20 and len(test_ants) == 20
        assert set(train_ants).isdisjoint(val_ants)
        assert set(train_ants).isdisjoint(test_ants)
        assert set(val_ants).isdisjoint(test_ants)
        if test_bg != "plain-fragments":
            assert incomplete_ant not in val_ants
        # Check exact 5 val ants per seen bg
        val_bg_counts = pd.Series([a.split("_")[1] for a in val_ants]).value_counts().to_dict()
        assert all(v == 5 for v in val_bg_counts.values()), f"Unbalanced LOEO val bgs: {val_bg_counts}"
        loeo_5fold[f"loeo_{test_bg}"] = {
            "held_out_bg": test_bg,
            "train": train_ants,
            "val": val_ants,
            "test": test_ants,
        }

    # 3. Leave-Mass-Classes-Out (LMO) interpolation split:
    # Hold out 4 interior mass classes [3, 7, 11, 15] (= 20 ants: 1.9-2.0, 4.0-4.6, 9.2-9.8, 21.0-24.0 mg)
    # From remaining 16 classes (80 ants): hold out 1 ant per class (16 ants, Latin-balanced across bgs) for Val, 64 for Train
    held_classes = [3, 7, 11, 15]
    lmo_test = sorted(grid[(bg, c)] for c in held_classes for bg in BACKGROUNDS)
    lmo_val = []
    lmo_train = []
    rem_classes = [c for c in range(20) if c not in held_classes]
    for idx_c, c in enumerate(rem_classes):
        v_bg = BACKGROUNDS[idx_c % 5]
        if grid[(v_bg, c)] == incomplete_ant:
            v_bg = BACKGROUNDS[(idx_c + 1) % 5]
        for bg in BACKGROUNDS:
            aid = grid[(bg, c)]
            if bg == v_bg:
                lmo_val.append(aid)
            else:
                lmo_train.append(aid)
    lmo_train.sort()
    lmo_val.sort()
    assert len(lmo_test) == 20 and len(lmo_val) == 16 and len(lmo_train) == 64
    assert set(lmo_train).isdisjoint(lmo_val) and set(lmo_train).isdisjoint(lmo_test) and set(lmo_val).isdisjoint(lmo_test)

    payload = {
        "protocol_version": "WOLO_v2_frozen_2026_12_23",
        "primary_metric": "log10_MAE",
        "secondary_metrics": ["MAPE", "MedAPE", "MAE_mg", "R2_log10", "Spearman_rho", "ICC", "within_ant_log10_SD"],
        "selection_rule": "early_stopping_on_val_log10_MAE",
        "test_a_policy": "main_table_compound_shift_stress_test_plus_SI_breakdown",
        "id_5fold": id_5fold,
        "loeo_5fold": loeo_5fold,
        "lmo_interpolation": {
            "held_out_classes": held_classes,
            "train": lmo_train,
            "val": lmo_val,
            "test": lmo_test,
        },
        "ant_metadata": ant_meta.to_dict(orient="records"),
    }

    with open(SPLITS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved frozen zero-leakage splits to {SPLITS_PATH}")
    print(f"  ID-5Fold:   5 folds x (60 train / 20 val / 20 test) = 100 unique test ants")
    print(f"  LOEO-5Fold: 5 folds x (60 train / 20 val / 20 test) = 100 unique test ants")
    print(f"  LMO:        64 train / 16 val / 20 unseen-mass-class test ants (classes {held_classes})")


if __name__ == "__main__":
    build_splits()

