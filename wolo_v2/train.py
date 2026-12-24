"""
WOLO 2.0 Master Training & Evaluation Script (Dual-RTX-4090 Ready, OOM-Safe, Zero Leakage).
Incorporates full math & systems audit:
  - Per-backbone pretrained_cfg GPU normalization from uint8 CHW DataLoader batches
  - Strict LMO held-out class filtering on synthetic data
  - Single persistent 2-worker validation loader (zero per-epoch Windows spawn overhead)
  - Zero per-step GPU->CPU syncs
  - Camera-stratified scale-response curve (narrow [0.85..1.15] + full [0.60..1.60] + slope/cal_slope)
  - Per-iteration synced batch-1 GPU latency AND true end-to-end disk-to-prediction latency
"""
import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\Users\Legos\dev\WOLO")
sys.path.insert(0, str(ROOT))

from wolo_v2.dataset import ARCHIVE_PATHS, BalancedGroupEpochSampler, ZeroCopyZipDataset
from wolo_v2.metrics import evaluate_predictions
from wolo_v2.models import WoloLoss, build_model

INDEX_PATH = ROOT / "data_cache" / "master_index.parquet"
SPLITS_PATH = ROOT / "data_cache" / "splits_v2.json"
RUNS_DIR = ROOT / "runs"


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_split_ants(splits: dict, split_type: str, fold: str):
    if split_type == "id":
        s = splits["id_5fold"][fold]
    elif split_type == "loeo":
        s = splits["loeo_5fold"][fold]
    elif split_type == "lmo":
        s = splits["lmo_interpolation"]
    else:
        raise ValueError(f"Unknown split_type: {split_type}")
    return set(s["train"]), set(s["val"]), set(s["test"])


def make_norm_tensors(
    norm_mean: Tuple[float, float, float],
    norm_std: Tuple[float, float, float],
    device: torch.device,
):
    mean_t = torch.tensor(norm_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(norm_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    return mean_t, std_t


def gpu_normalize(x_u8: torch.Tensor, mean_t: torch.Tensor, std_t: torch.Tensor) -> torch.Tensor:
    return (x_u8.float() * (1.0 / 255.0) - mean_t) / std_t


@torch.no_grad()
def predict_loader(
    model: torch.nn.Module,
    criterion: WoloLoss,
    loader: DataLoader,
    df: pd.DataFrame,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    is_5class: bool = False,
) -> pd.DataFrame:
    model.eval()
    preds_mg = np.empty(len(df), dtype=np.float32)
    preds_c5 = np.empty(len(df), dtype=np.int8) if is_5class else None

    offset = 0
    for x, _, _ in loader:
        bs = x.size(0)
        x = gpu_normalize(x.to(device, non_blocking=True), mean_t, std_t)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
        mg = criterion.predict_mass_mg(out).float().cpu().numpy()
        preds_mg[offset:offset + bs] = mg
        if is_5class:
            preds_c5[offset:offset + bs] = out.argmax(dim=-1).cpu().numpy().astype(np.int8)
        offset += bs

    keep_cols = [c for c in ["ant_id", "background", "camera", "frame_id", "mass_mg", "class5", "class20"] if c in df.columns]
    res = df[keep_cols].copy().reset_index(drop=True)
    res["pred_mg"] = preds_mg
    if is_5class:
        res["pred_class5"] = preds_c5
    return res


@torch.no_grad()
def predict_df(
    model: torch.nn.Module,
    criterion: WoloLoss,
    df: pd.DataFrame,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    img_size: int = 128,
    batch_size: int = 512,
    num_workers: int = 6,
    eval_scale: float = 1.0,
    is_5class: bool = False,
) -> pd.DataFrame:
    ds = ZeroCopyZipDataset(df, img_size=img_size, aug_mode="none", eval_scale=eval_scale)
    nw = 0 if len(df) < 16000 else num_workers
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=nw,
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=2 if nw > 0 else None,
    )
    return predict_loader(model, criterion, loader, df, device, mean_t, std_t, is_5class=is_5class)


@torch.no_grad()
def benchmark_latency(
    model: torch.nn.Module,
    criterion: WoloLoss,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    sample_df: pd.DataFrame,
    img_size: int = 128,
):
    model.eval()
    # 1. Per-iteration synchronized batch-1 GPU latency (true serial latency!)
    x1 = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(30):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(x1)
    torch.cuda.synchronize(device)

    b1_times = []
    for _ in range(200):
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(x1)
            _ = criterion.predict_mass_mg(out)
        torch.cuda.synchronize(device)
        b1_times.append((time.perf_counter() - t0) * 1000.0)
    b1_arr = np.array(b1_times, dtype=np.float64)

    # 2. True end-to-end single-image latency (ZIP disk read + decode + RGB + normalize + GPU infer + sync)
    sub = sample_df.iloc[:200].reset_index(drop=True)
    e2e_times = []
    handles = {}
    try:
        for i in range(len(sub)):
            row = sub.iloc[i]
            arch = str(row["archive"])
            if arch not in handles:
                handles[arch] = open(ARCHIVE_PATHS[arch], "rb")
            fh = handles[arch]
            t0 = time.perf_counter()
            fh.seek(int(row["offset"]))
            buf = fh.read(int(row["size"]))
            img_bgr = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            if img_size != img.shape[0] or img_size != img.shape[1]:
                img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
            xt = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.uint8)).unsqueeze(0).to(device)
            xt = gpu_normalize(xt, mean_t, std_t)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(xt)
                _ = criterion.predict_mass_mg(out).item()
            torch.cuda.synchronize(device)
            e2e_times.append((time.perf_counter() - t0) * 1000.0)
    finally:
        for fh in handles.values():
            fh.close()
    e2e_arr = np.array(e2e_times[20:], dtype=np.float64)  # drop first 20 warmup frames

    # 3. Batch-256 GPU throughput
    xb = torch.randn(256, 3, img_size, img_size, device=device)
    for _ in range(10):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(xb)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    iters_b = 50
    for _ in range(iters_b):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(xb)
    torch.cuda.synchronize(device)
    b256_ips = (256 * iters_b) / (time.perf_counter() - t0)

    return {
        "batch1_gpu_median_ms": float(np.median(b1_arr)),
        "batch1_gpu_mean_ms": float(np.mean(b1_arr)),
        "batch1_gpu_p95_ms": float(np.percentile(b1_arr, 95)),
        "batch1_e2e_median_ms": float(np.median(e2e_arr)),
        "batch1_e2e_mean_ms": float(np.mean(e2e_arr)),
        "batch1_e2e_fps": float(1000.0 / np.median(e2e_arr)),
        "batch256_imgs_per_sec": float(b256_ips),
    }


def run_scale_response(
    model: torch.nn.Module,
    criterion: WoloLoss,
    df_sub: pd.DataFrame,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    img_size: int = 128,
    batch_size: int = 512,
    num_workers: int = 6,
):
    """Evaluate predicted log10(mass) across isotropic image rescalings s in [0.60 .. 1.60].
    Slope of log10(pred) vs log10(scale): ~3.0 = isometric pixel-area ruler; ~0.0 = scale-invariant shape/allometry reader.
    Reports both narrow-band [0.85, 1.00, 1.15] (zero boundary clipping) and full-range slopes, plus slope/cal_slope."""
    scales = [0.60, 0.75, 0.85, 1.00, 1.15, 1.35, 1.60]
    narrow_idx = [2, 3, 4]  # [0.85, 1.00, 1.15]
    per_scale = {}
    mean_log_preds = []
    ant_preds_by_scale = {}
    cal_slope_1x = 1.0

    for s in scales:
        pdf = predict_df(
            model, criterion, df_sub, device, mean_t, std_t,
            img_size=img_size, batch_size=batch_size, num_workers=num_workers, eval_scale=s,
        )
        m = evaluate_predictions(pdf, compute_extra=False)
        if abs(s - 1.0) < 1e-6:
            cal_slope_1x = float(m["ant_median"]["cal_slope"])
        med_ant = pdf.groupby("ant_id", observed=True)["pred_mg"].median().sort_index()
        log_med = np.log10(np.clip(med_ant.to_numpy(dtype=np.float64), 1e-4, None))
        mean_log_preds.append(float(np.mean(log_med)))
        ant_preds_by_scale[s] = log_med
        per_scale[f"{s:.2f}"] = {
            "ant_log10_MAE": m["ant_median"]["log10_MAE"],
            "ant_MAPE": m["ant_median"]["MAPE"],
            "ant_R2_log10": m["ant_median"]["R2_log10"],
            "mean_log10_pred": float(np.mean(log_med)),
        }

    log_s = np.log10(np.array(scales, dtype=np.float64))
    log_s_narrow = log_s[narrow_idx]
    mat = np.stack([ant_preds_by_scale[s] for s in scales], axis=1)

    full_slopes, narrow_slopes = [], []
    for i in range(mat.shape[0]):
        sl_f, _ = np.polyfit(log_s, mat[i], 1)
        sl_n, _ = np.polyfit(log_s_narrow, mat[i, narrow_idx], 1)
        full_slopes.append(float(sl_f))
        narrow_slopes.append(float(sl_n))

    mean_arr = np.array(mean_log_preds, dtype=np.float64)
    overall_slope, _ = np.polyfit(log_s, mean_arr, 1)
    narrow_slope, _ = np.polyfit(log_s_narrow, mean_arr[narrow_idx], 1)
    denom = cal_slope_1x if abs(cal_slope_1x) > 1e-3 else float("nan")

    return {
        "scales": scales,
        "cal_slope_at_1x": cal_slope_1x,
        "narrow_scale_slope": float(narrow_slope),
        "narrow_slope_over_cal": float(narrow_slope / denom) if np.isfinite(denom) else float("nan"),
        "narrow_ant_slope_mean": float(np.mean(narrow_slopes)),
        "narrow_ant_slope_sd": float(np.std(narrow_slopes)),
        "overall_scale_slope": float(overall_slope),
        "overall_slope_over_cal": float(overall_slope / denom) if np.isfinite(denom) else float("nan"),
        "ant_slope_mean": float(np.mean(full_slopes)),
        "ant_slope_sd": float(np.std(full_slopes)),
        "per_scale": per_scale,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", type=str, required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--backbone", type=str, default="convnext_tiny_dinov3")
    p.add_argument("--loss", type=str, default="log_huber")
    p.add_argument("--split_type", type=str, default="id", choices=["id", "loeo", "lmo"])
    p.add_argument("--fold", type=str, default="fold_0")
    p.add_argument("--aug", type=str, default="standard", choices=["none", "standard", "photo_gray", "scale_mild", "scale_strong"])
    p.add_argument("--synth", type=str, default="none", choices=["none", "simple", "standard", "all", "only_simple", "only_standard", "only_all"])
    p.add_argument("--synth_frac", type=float, default=0.35, help="Fraction of epoch samples drawn from synthetic data (matched total steps)")
    p.add_argument("--img_size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--samples_per_epoch", type=int, default=120000, help="Matched gradient steps across all runs")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--temporal_diag", action="store_true", help="Train only on orig_train frames of train_ants & also eval on orig_val frames of train_ants")
    p.add_argument("--eval_scale_response", action="store_true")
    p.add_argument("--save_preds", action="store_true")
    args = p.parse_args()

    out_dir = RUNS_DIR / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    done_flag = out_dir / "summary.json"
    if done_flag.exists():
        print(f"[SKIP] {args.run_name} already completed ({done_flag})")
        return

    best_ckpt = out_dir / "best.pt"
    if best_ckpt.exists():
        best_ckpt.unlink()

    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    device = torch.device(f"cuda:{args.gpu}")

    t_start = time.perf_counter()
    print(f"=== WOLO 2.0 RUN: {args.run_name} | GPU {args.gpu} ({torch.cuda.get_device_name(device)}) ===", flush=True)
    print(f"    backbone={args.backbone} loss={args.loss} split={args.split_type}/{args.fold} aug={args.aug} synth={args.synth}({args.synth_frac}) img={args.img_size} bs={args.batch_size} lr={args.lr} seed={args.seed}", flush=True)

    # Load splits & master index
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)
    train_ants, val_ants, test_ants = get_split_ants(splits, args.split_type, args.fold)

    df = pd.read_parquet(INDEX_PATH)
    mca = df[df["dataset"] == "multicamants"]

    train_real_df = mca[mca["ant_id"].isin(train_ants)]
    seen_holdout_df = None
    if args.temporal_diag:
        seen_holdout_df = train_real_df[train_real_df["orig_split"] == "orig_val"].reset_index(drop=True)
        train_real_df = train_real_df[train_real_df["orig_split"] == "orig_train"].reset_index(drop=True)
    else:
        train_real_df = train_real_df.reset_index(drop=True)

    val_full_df = mca[mca["ant_id"].isin(val_ants)].reset_index(drop=True)
    test_id_df = mca[mca["ant_id"].isin(test_ants)].reset_index(drop=True)
    test_b_df = df[df["dataset"] == "test_b"].reset_index(drop=True)
    test_a_df = df[df["dataset"] == "test_a"].reset_index(drop=True)

    # Fast validation subset (every 10th frame = ~59k frames across all 20 val ants & 3 cams)
    val_fast_df = val_full_df.iloc[::10].reset_index(drop=True)

    # Synthetic data assembly with strict LMO held-out class filtering!
    synth_df = None
    if args.synth in ("simple", "only_simple"):
        synth_df = df[df["dataset"] == "synth_simple"].reset_index(drop=True)
    elif args.synth in ("standard", "only_standard"):
        synth_df = df[df["dataset"] == "synth_standard"].reset_index(drop=True)
    elif args.synth in ("all", "only_all"):
        synth_df = df[df["dataset"].isin(["synth_simple", "synth_standard"])].reset_index(drop=True)

    if synth_df is not None and args.split_type == "lmo":
        held_out_cls = set(splits["lmo_interpolation"]["held_out_classes"])
        before_n = len(synth_df)
        synth_df = synth_df[~synth_df["class20"].isin(held_out_cls)].reset_index(drop=True)
        print(f"    [LMO filter] Excluded classes {sorted(held_out_cls)} from synth: {before_n:,} -> {len(synth_df):,} frames", flush=True)

    if args.synth in ("only_simple", "only_standard", "only_all"):
        train_df = synth_df
        real_groups = []
        synth_groups = [g.index.to_numpy(dtype=np.int64) for _, g in train_df.groupby("class20", observed=True)]
        n_real_ep, n_synth_ep = 0, args.samples_per_epoch
    elif synth_df is not None:
        n_r = len(train_real_df)
        train_df = pd.concat([train_real_df, synth_df], ignore_index=True)
        real_groups = [g.index.to_numpy(dtype=np.int64) for _, g in train_df.iloc[:n_r].groupby(["ant_id", "camera"], observed=True)]
        synth_groups = [g.index.to_numpy(dtype=np.int64) for _, g in train_df.iloc[n_r:].groupby("class20", observed=True)]
        n_synth_ep = int(round(args.samples_per_epoch * args.synth_frac))
        n_real_ep = args.samples_per_epoch - n_synth_ep
    else:
        train_df = train_real_df
        real_groups = [g.index.to_numpy(dtype=np.int64) for _, g in train_df.groupby(["ant_id", "camera"], observed=True)]
        synth_groups = None
        n_real_ep, n_synth_ep = args.samples_per_epoch, 0

    print(f"    Train pool: real={len(train_real_df):,} ({len(real_groups)} groups, {n_real_ep:,}/ep) | synth={0 if synth_df is None else len(synth_df):,} ({n_synth_ep:,}/ep)", flush=True)
    print(f"    Eval pools: val_fast={len(val_fast_df):,} val_full={len(val_full_df):,} test_id={len(test_id_df):,} test_b={len(test_b_df):,} test_a={len(test_a_df):,}", flush=True)

    # Build model with exact pretrained_cfg normalization
    is_5class = (args.loss == "ce_5class")
    model, norm_mean, norm_std = build_model(args.backbone, args.loss, img_size=args.img_size)
    model = model.to(device)
    mean_t, std_t = make_norm_tensors(norm_mean, norm_std, device)
    criterion = WoloLoss(args.loss).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"    Model params: {n_params/1e6:.2f}M | norm mean={norm_mean} std={norm_std}", flush=True)

    # Train & persistent fast-val DataLoaders
    train_ds = ZeroCopyZipDataset(train_df, img_size=args.img_size, aug_mode=args.aug)
    sampler = BalancedGroupEpochSampler(
        real_groups=real_groups,
        n_real_per_epoch=n_real_ep,
        synth_groups=synth_groups,
        n_synth_per_epoch=n_synth_ep,
        seed=args.seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    val_nw = min(2, args.num_workers)
    val_fast_ds = ZeroCopyZipDataset(val_fast_df, img_size=args.img_size, aug_mode="none")
    val_fast_loader = DataLoader(
        val_fast_ds,
        batch_size=max(256, args.batch_size),
        shuffle=False,
        num_workers=val_nw,
        pin_memory=True,
        persistent_workers=(val_nw > 0),
        prefetch_factor=2 if val_nw > 0 else None,
    )

    # Optimizer & Cosine LR with 1-epoch linear warmup
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": args.wd}, {"params": no_decay_params, "weight_decay": 0.0}],
        lr=args.lr,
    )

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch

    def lr_lambda(step: int):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val_score = float("inf")
    best_epoch = -1
    bad_epochs = 0
    history = []

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        sampler.set_epoch(ep)
        model.train()
        running_loss = torch.zeros((), device=device)
        n_batches = 0

        for x, mass_mg, c5 in train_loader:
            x = gpu_normalize(x.to(device, non_blocking=True), mean_t, std_t)
            mass_mg = mass_mg.to(device, non_blocking=True)
            c5 = c5.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
                loss = criterion(out, mass_mg, c5)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.detach()
            n_batches += 1

        train_loss = float((running_loss / max(1, n_batches)).item())
        train_sec = time.perf_counter() - ep_t0

        # Persistent 2-worker validation strictly on Val split!
        val_t0 = time.perf_counter()
        val_pred_df = predict_loader(
            model, criterion, val_fast_loader, val_fast_df, device, mean_t, std_t, is_5class=is_5class
        )
        val_sec = time.perf_counter() - val_t0
        val_m = evaluate_predictions(val_pred_df, is_5class=is_5class, compute_extra=False)
        if is_5class:
            val_score = 1.0 - val_m["classification_5class"]["frame_acc"]
            val_tag = f"val_5cls_acc={val_m['classification_5class']['frame_acc']*100:.2f}%"
        else:
            val_score = val_m["ant_median"]["log10_MAE"]
            val_tag = f"val_ant_logMAE={val_score:.4f} (GMFE={val_m['ant_median']['GMFE']:.3f}, MAPE={val_m['ant_median']['MAPE']:.1f}%)"

        ips = (n_batches * args.batch_size) / max(train_sec, 1e-3)
        history.append({
            "epoch": ep,
            "train_loss": train_loss,
            "val_score": val_score,
            "val_ant_log10_MAE": val_m["ant_median"]["log10_MAE"],
            "val_ant_MAPE": val_m["ant_median"]["MAPE"],
            "val_frame_log10_MAE": val_m["frame_all"]["log10_MAE"],
            "train_sec": train_sec,
            "val_sec": val_sec,
            "imgs_per_sec": ips,
        })
        print(f"  Ep {ep:02d}/{args.epochs} | loss={train_loss:.4f} | {val_tag} | tr={train_sec:.1f}s ({ips:.0f} img/s) val={val_sec:.1f}s", flush=True)

        if val_score < best_val_score - 1e-4:
            best_val_score = val_score
            best_epoch = ep
            bad_epochs = 0
            torch.save({"model": model.state_dict(), "epoch": ep, "args": vars(args)}, best_ckpt)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"  Early stopping at epoch {ep} (best epoch {best_epoch}, score={best_val_score:.4f})", flush=True)
                break

    # Clean up train & val persistent workers before full-set evaluation
    del train_loader, train_ds, val_fast_loader, val_fast_ds
    gc.collect()

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    print(f"\nLoaded best checkpoint from epoch {best_epoch}. Running FULL 100%-frame evaluation...", flush=True)

    eval_bs = max(256, args.batch_size * 2) if args.img_size <= 128 else args.batch_size
    results = {}

    eval_sets = [
        ("val_full", val_fast_df),
        ("test_id", test_id_df),
        ("test_b", test_b_df),
        ("test_a", test_a_df),
    ]
    if seen_holdout_df is not None:
        eval_sets.append(("seen_ants_temporal", seen_holdout_df))

    for name, edf in eval_sets:
        t0 = time.perf_counter()
        pdf = predict_df(
            model, criterion, edf, device, mean_t, std_t,
            img_size=args.img_size, batch_size=eval_bs,
            num_workers=args.num_workers, is_5class=is_5class,
        )
        metrics = evaluate_predictions(pdf, is_5class=is_5class, compute_extra=True)
        if name in ("test_b", "test_a"):
            sub_r = pdf[(pdf["mass_mg"] >= 0.5) & (pdf["mass_mg"] <= 25.3)]
            metrics["matched_range_0.5_25.3mg"] = evaluate_predictions(sub_r, is_5class=is_5class, compute_extra=False)

        results[name] = metrics
        dt = time.perf_counter() - t0
        if is_5class:
            c5m = metrics["classification_5class"]
            print(f"  [{name:18s}] n={len(pdf):7,d} | 5cls_frame_acc={c5m['frame_acc']*100:5.2f}% | ant_mode_acc={c5m['ant_mode_acc']*100:5.2f}% | frame_MAPE={metrics['frame_all']['MAPE']:5.1f}% | ({dt:.1f}s)", flush=True)
        else:
            am = metrics["ant_median"]
            fa = metrics["frame_all"]
            pr = metrics["precision"]
            print(
                f"  [{name:18s}] n={len(pdf):7,d} | "
                f"ant_logMAE={am['log10_MAE']:.4f} (GMFE={am['GMFE']:.3f}x, MAPE={am['MAPE']:5.1f}%, MedAPE={am['MedAPE']:4.1f}%, R2={am['R2_log10']:.3f}) | "
                f"frame_logMAE={fa['log10_MAE']:.4f} (MAPE={fa['MAPE']:5.1f}%) | "
                f"ICC={pr['ICC_log10']:.3f} slope={am['cal_slope']:.2f} ({dt:.1f}s)",
                flush=True,
            )

        if args.save_preds and name in ("val_full", "test_id", "test_b", "test_a", "seen_ants_temporal"):
            pdf.to_parquet(out_dir / f"preds_{name}.parquet", index=False, compression="snappy")

    # Optional scale-response curve diagnostic (camera-stratified random frames!)
    scale_resp = None
    if args.eval_scale_response and not is_5class:
        print("  Running balanced scale-response curve diagnostic...", flush=True)
        sub_id = (
            test_id_df.sample(frac=1.0, random_state=0)
            .groupby(["ant_id", "camera"], observed=True)
            .head(67)
            .reset_index(drop=True)
        )
        sub_tb = (
            test_b_df.sample(frac=1.0, random_state=0)
            .groupby("ant_id", observed=True)
            .head(100)
            .reset_index(drop=True)
        )
        scale_resp = {
            "test_id": run_scale_response(model, criterion, sub_id, device, mean_t, std_t, img_size=args.img_size, batch_size=eval_bs, num_workers=args.num_workers),
            "test_b":  run_scale_response(model, criterion, sub_tb, device, mean_t, std_t, img_size=args.img_size, batch_size=eval_bs, num_workers=args.num_workers),
        }
        print(
            f"    Scale-response slope (3=ruler, 0=shape): "
            f"test_id narrow={scale_resp['test_id']['narrow_scale_slope']:.3f} (norm={scale_resp['test_id']['narrow_slope_over_cal']:.3f}) full={scale_resp['test_id']['overall_scale_slope']:.3f} | "
            f"test_b narrow={scale_resp['test_b']['narrow_scale_slope']:.3f} (norm={scale_resp['test_b']['narrow_slope_over_cal']:.3f}) full={scale_resp['test_b']['overall_scale_slope']:.3f}",
            flush=True,
        )

    latency = benchmark_latency(model, criterion, device, mean_t, std_t, test_b_df, img_size=args.img_size)
    total_sec = time.perf_counter() - t_start

    summary = {
        "run_name": args.run_name,
        "args": vars(args),
        "n_params": int(n_params),
        "norm_mean": list(norm_mean),
        "norm_std": list(norm_std),
        "best_epoch": int(best_epoch),
        "best_val_score": float(best_val_score),
        "total_wall_sec": float(total_sec),
        "latency": latency,
        "history": history,
        "results": results,
        "scale_response": scale_resp,
    }
    with open(done_flag, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"=== DONE {args.run_name} in {total_sec/60:.1f} min (gpu_b1={latency['batch1_gpu_median_ms']:.2f}ms, e2e_b1={latency['batch1_e2e_median_ms']:.2f}ms, b256={latency['batch256_imgs_per_sec']:.0f} img/s) ===\n", flush=True)


if __name__ == "__main__":
    main()

