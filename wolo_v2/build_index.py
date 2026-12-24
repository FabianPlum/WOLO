"""
Build a single verified, zero-copy Master Dataset Index (Parquet) for all 6 WOLO ZIP archives.
Every archive is ZIP_STORED (compress_type == 0), so we record exact verified byte offsets
(data_offset, data_size) into each archive for blazing-fast O(1) seek+read without extraction.
"""
import os
import re
import sys
import json
import mmap
import struct
import zipfile
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\Users\Legos\dev\WOLO")
OUT_DIR = ROOT / "data_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ARCHIVES = {
    "mca_train": ROOT / "DATASETS" / "MultiCamAnts" / "train.zip",
    "mca_test":  ROOT / "DATASETS" / "MultiCamAnts" / "test.zip",
    "synth_simple":   ROOT / "DATASETS" / "synth-simple.zip",
    "synth_standard": ROOT / "DATASETS" / "synth-standard.zip",
    "test_a": ROOT / "DATASETS" / "Benchmarks" / "TEST_A.zip",
    "test_b": ROOT / "DATASETS" / "Benchmarks" / "TEST_B.zip",
}

CLASS20_FOLDERS = [
    "00010", "00012", "00015", "00019", "00023",
    "00028", "00034", "00042", "00052", "00064",
    "00078", "00096", "00118", "00145", "00179",
    "00219", "00270", "00331", "00407", "00500",
]
CLASS20_CENTERS_MG = [
    1.0, 1.2, 1.5, 1.9, 2.3,
    2.8, 3.4, 4.2, 5.2, 6.4,
    7.8, 9.6, 11.8, 14.5, 17.9,
    21.9, 27.0, 33.1, 40.7, 50.0,
]
CLASS5_CENTERS_MG = [1.3, 3.0, 6.8, 15.4, 35.1]
FOLDER_TO_CLS20 = {f: i for i, f in enumerate(CLASS20_FOLDERS)}

# Background + camera parser for MultiCamAnts
def parse_mca_filename(fname: str):
    stem = Path(fname).stem
    parts = stem.split("_")
    mass_tok = parts[-1]
    frame_id = int(parts[-2])
    prefix = "_".join(parts[:-2])
    up = prefix.upper()

    if up.startswith("PLAIN_LEAF_FRAGMENTS") or up.startswith("PLAIN_FRAGMENTS"):
        bg = "plain-fragments"
    elif up.startswith("PLAIN"):
        bg = "plain"
    elif up.startswith("BROWN_FOREST"):
        bg = "brown-forest"
    elif up.startswith("DRY_SOIL"):
        bg = "dry-soil"
    elif up.startswith("DRY_LEAVES"):
        bg = "dry-leaves"
    else:
        raise ValueError(f"Unknown MultiCamAnts background prefix: {prefix}")

    if "C920" in up:
        cam = "C920"
    elif "DSLR" in up:
        cam = "DSLR"
    else:
        cam = "OAK-D"

    mass_mg = int(mass_tok) / 10.0
    ant_id = f"MCA_{bg}_{mass_tok}"
    return bg, cam, frame_id, mass_mg, ant_id


def parse_synth_filename(fname: str, archive_key: str):
    stem = Path(fname).stem
    # e.g. Atta-vollenweideri-synth-equilised-histograms-simple-high-contrast-2_00002_id_82_synth_class_Atta_vollenweideri_00011
    m = re.search(r"_(\d+)_id_(\d+)_synth_class_Atta_vollenweideri_(\d+)$", stem)
    if not m:
        raise ValueError(f"Unexpected synth filename: {fname}")
    frame_id = int(m.group(1))
    subj_id = int(m.group(2))
    mass_tok = m.group(3)
    mass_mg = int(mass_tok) / 10.0
    sub_batch = stem[:m.start()]
    bg = "synth-plants" if "PLANTS" in sub_batch else ("synth-simple-hc" if "high-contrast" in sub_batch else ("synth-simple" if "simple" in sub_batch else "synth-standard"))
    ant_id = f"{archive_key}_id{subj_id}_{mass_tok}"
    return bg, "UE5", frame_id, mass_mg, ant_id


def parse_test_a_filename(fname: str):
    # e.g. 2019-06-26-11_3A52_3A22 Ants_weightsDSLR_CROPPED 0.0008.JPG
    stem = Path(fname).stem
    m = re.match(r"^(\d{4}-\d{2}-\d{2})-(\d{2})_3A(\d{2})_3A(\d{2})\s+Ants_weights(DSLR|C920)_CROPPED\s+([0-9.]+)$", stem)
    if not m:
        raise ValueError(f"Unexpected Test-A filename: {fname}")
    date_s, hh, mm, ss, cam, mass_g_s = m.groups()
    # Convert date + time to seconds since 2019-06-26 00:00:00
    day = int(date_s.split("-")[2])
    ts_sec = (day - 26) * 86400 + int(hh) * 3600 + int(mm) * 60 + int(ss)
    mass_mg = round(float(mass_g_s) * 1000.0, 2)
    return "petri-mono", cam, ts_sec, mass_mg


def parse_test_b_filename(fname: str, cls_folder: str):
    # e.g. 2022-10-27_10-54-13-54S_200_5-2-21-00005.png
    # Known data hygiene issues from audit:
    # 1) 00012 contains 19 exact duplicate frames of 00010/5-2-21-00005
    # 2) 00019 contains 1 corrupted filename missing mass token: 2022-10-28_14-51-59-51S_40_2-3-21.png
    stem = Path(fname).stem
    parts = stem.split("_")
    # parts: [date, time, frame, track-mass]
    if len(parts) < 4:
        return None
    session_ts = f"{parts[0]}_{parts[1]}"
    frame_id = int(parts[2])
    tail = parts[3]
    tparts = tail.split("-")
    # Valid tokens end with 4 or 5 digit mass token (e.g. 00005, 0188, 0340, 00588)
    # Corrupted stray: 2-3-21 (3 parts, last part '21' has len 2)
    if len(tparts[-1]) < 4:
        return None  # corrupted filename stray (2022-10-28_14-51-59-51S_40_2-3-21.png)
    mass_tok = tparts[-1]
    track_id = "-".join(tparts[:-1])
    mass_mg = int(mass_tok) / 10.0
    ant_id = f"TESTB_{session_ts}_{track_id}_{mass_tok}"
    return "foraging-trail", "OAK-D", frame_id, mass_mg, ant_id


def compute_exact_data_offsets(zip_path: Path, infos: list):
    """Verify exact uncompressed data_offset for every ZIP_STORED entry using mmap."""
    offsets = np.empty(len(infos), dtype=np.int64)
    sizes = np.empty(len(infos), dtype=np.int32)
    with open(zip_path, "rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            for i, info in enumerate(infos):
                if info.compress_type != 0:
                    raise RuntimeError(f"Non-stored entry in {zip_path}: {info.filename} (type={info.compress_type})")
                ho = info.header_offset
                # Local file header signature check
                if mm[ho:ho+4] != b"PK\x03\x04":
                    raise RuntimeError(f"Bad local header at {ho} in {zip_path}")
                fn_len, ex_len = struct.unpack_from("<HH", mm, ho + 26)
                offsets[i] = ho + 30 + fn_len + ex_len
                sizes[i] = info.file_size
            # Spot-check magic bytes on 50 evenly spaced samples
            step = max(1, len(infos) // 50)
            for idx in range(0, len(infos), step):
                o = int(offsets[idx])
                magic = mm[o:o+4]
                if not (magic[:2] == b"\xff\xd8" or magic == b"\x89PNG"):
                    raise RuntimeError(f"Invalid image magic {magic!r} at {zip_path} idx={idx} {infos[idx].filename}")
    return offsets, sizes


def index_archive(archive_key: str, zip_path: Path):
    print(f"Indexing {archive_key} ({zip_path.name})...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = [
            info for info in zf.infolist()
            if not info.is_dir() and info.filename.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
    offsets, sizes = compute_exact_data_offsets(zip_path, infos)

    rows = []
    seen_test_b_names = set()
    skipped_corrupt = 0
    skipped_dup = 0

    # For Test-A, we first parse all rows, then assign chronological bout IDs cleanly
    if archive_key == "test_a":
        temp = []
        for i, info in enumerate(infos):
            parts = info.filename.replace("\\", "/").split("/")
            cls_folder = parts[-2]
            fname = parts[-1]
            cls20 = FOLDER_TO_CLS20[cls_folder]
            bg, cam, ts_sec, mass_mg = parse_test_a_filename(fname)
            temp.append((i, cls20, bg, cam, ts_sec, mass_mg, fname))
        # Sort by (timestamp, mass) to group into chronological bouts (gap > 300s or mass change)
        temp.sort(key=lambda x: (x[4], x[5], x[6]))
        bout_id = 0
        prev_ts = None
        prev_mass = None
        for i, cls20, bg, cam, ts_sec, mass_mg, fname in temp:
            if prev_ts is None or (ts_sec - prev_ts) > 300 or abs(mass_mg - prev_mass) > 1e-6:
                bout_id += 1
            ant_id = f"TESTA_B{bout_id:03d}_{mass_mg:.1f}mg"
            rows.append((
                archive_key, int(offsets[i]), int(sizes[i]),
                "test_a", ant_id, bg, cam, ts_sec,
                float(mass_mg), int(cls20), int(cls20 // 4), "test_a"
            ))
            prev_ts = ts_sec
            prev_mass = mass_mg
        print(f"  -> {len(rows):,d} rows, {bout_id} chronological bouts")
        return rows

    for i, info in enumerate(infos):
        parts = info.filename.replace("\\", "/").split("/")
        cls_folder = parts[-2]
        fname = parts[-1]
        cls20 = FOLDER_TO_CLS20[cls_folder]

        if archive_key in ("mca_train", "mca_test"):
            bg, cam, frame_id, mass_mg, ant_id = parse_mca_filename(fname)
            orig_split = "orig_train" if archive_key == "mca_train" else "orig_val"
            ds = "multicamants"
        elif archive_key in ("synth_simple", "synth_standard"):
            bg, cam, frame_id, mass_mg, ant_id = parse_synth_filename(fname, archive_key)
            orig_split = archive_key
            ds = archive_key
        elif archive_key == "test_b":
            parsed = parse_test_b_filename(fname, cls_folder)
            if parsed is None:
                skipped_corrupt += 1
                continue
            bg, cam, frame_id, mass_mg, ant_id = parsed
            # Deduplicate the 19 literal duplicate frames of 00010/5-2-21-00005 copied into 00012/
            if fname in seen_test_b_names:
                skipped_dup += 1
                continue
            seen_test_b_names.add(fname)
            orig_split = "test_b"
            ds = "test_b"
        else:
            raise ValueError(archive_key)

        rows.append((
            archive_key, int(offsets[i]), int(sizes[i]),
            ds, ant_id, bg, cam, int(frame_id),
            float(mass_mg), int(cls20), int(cls20 // 4), orig_split
        ))

    extra = f" (skipped {skipped_dup} exact dups, {skipped_corrupt} corrupt strays)" if (skipped_dup or skipped_corrupt) else ""
    print(f"  -> {len(rows):,d} rows{extra}")
    return rows


def main():
    all_rows = []
    for key, zpath in ARCHIVES.items():
        all_rows.extend(index_archive(key, zpath))

    cols = [
        "archive", "offset", "size",
        "dataset", "ant_id", "background", "camera", "frame_id",
        "mass_mg", "class20", "class5", "orig_split"
    ]
    df = pd.DataFrame(all_rows, columns=cols)
    # Optimize dtypes for tiny RAM footprint
    for c in ["archive", "dataset", "ant_id", "background", "camera", "orig_split"]:
        df[c] = df[c].astype("category")
    df["offset"] = df["offset"].astype(np.int64)
    df["size"] = df["size"].astype(np.int32)
    df["frame_id"] = df["frame_id"].astype(np.int32)
    df["mass_mg"] = df["mass_mg"].astype(np.float32)
    df["class20"] = df["class20"].astype(np.int8)
    df["class5"] = df["class5"].astype(np.int8)

    out_parquet = OUT_DIR / "master_index.parquet"
    df.to_parquet(out_parquet, index=False, compression="snappy")
    print(f"\nSaved {out_parquet} ({out_parquet.stat().st_size / 1e6:.1f} MB) with {len(df):,d} rows!")

    # Print crisp verification summary
    print("\n=== DATASET SUMMARY ===")
    for ds, g in df.groupby("dataset", observed=True):
        print(f"  {ds:16s} | rows={len(g):9,d} | ants={g['ant_id'].nunique():4d} | mass=[{g['mass_mg'].min():.1f}, {g['mass_mg'].max():.1f}] mg | bgs={g['background'].nunique()} | cams={g['camera'].nunique()}")


if __name__ == "__main__":
    main()
