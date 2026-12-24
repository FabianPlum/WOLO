"""
WOLO 2.0 Dual-RTX-4090 Job Queue Runner (WMI Detached-Safe).
Runs at most 1 training job per GPU (GPU 0 and GPU 1) with clean per-run logs, automatic resume/skip,
and live line-buffered queue logging.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(r"C:\Users\Legos\dev\WOLO")
PYTHON = str(ROOT / ".venv" / "Scripts" / "python.exe")
TRAIN_SCRIPT = str(ROOT / "wolo_v2" / "train.py")
RUNS_DIR = ROOT / "runs"


def fmt_summary(summary_path: Path) -> str:
    try:
        with open(summary_path, "r", encoding="utf-8") as f:
            s = json.load(f)
        res = s["results"]
        if s["args"]["loss"] == "ce_5class":
            tid = res["test_id"]["classification_5class"]["frame_acc"] * 100
            tb = res["test_b"]["classification_5class"]["frame_acc"] * 100
            ta = res["test_a"]["classification_5class"]["frame_acc"] * 100
            return f"5cls_acc: ID={tid:.1f}% TestB={tb:.1f}% TestA={ta:.1f}% ({s['total_wall_sec']/60:.1f}m)"
        val = res["val_full"]["ant_median"]["log10_MAE"]
        tid = res["test_id"]["ant_median"]
        tb = res["test_b"]["ant_median"]
        ta = res["test_a"]["ant_median"]
        sr = ""
        if s.get("scale_response"):
            sl_id = s["scale_response"]["test_id"]["narrow_scale_slope"]
            sl_tb = s["scale_response"]["test_b"]["narrow_scale_slope"]
            sr = f" | scale_slope(ID={sl_id:.2f},B={sl_tb:.2f})"
        return (
            f"val={val:.4f} | ID={tid['log10_MAE']:.4f}(MAPE={tid['MAPE']:.1f}%,R2={tid['R2_log10']:.3f}) | "
            f"B={tb['log10_MAE']:.4f}(MAPE={tb['MAPE']:.1f}%,R2={tb['R2_log10']:.3f}) | "
            f"A={ta['log10_MAE']:.4f}(R2={ta['R2_log10']:.3f}){sr} ({s['total_wall_sec']/60:.1f}m)"
        )
    except Exception as e:
        return f"(summary parse err: {e})"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=str, required=True)
    p.add_argument("--gpus", type=str, default="0,1")
    p.add_argument("--log_file", type=str, default="")
    args = p.parse_args()

    qlog = open(args.log_file, "w", encoding="utf-8", buffering=1) if args.log_file else None

    def log(msg: str):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        if qlog is not None:
            qlog.write(line + "\n")
            qlog.flush()

    gpus = [int(g.strip()) for g in args.gpus.split(",") if g.strip() != ""]
    with open(args.manifest, "r", encoding="utf-8") as f:
        jobs = json.load(f)

    pending = []
    skipped = 0
    for j in jobs:
        rname = j["run_name"]
        if (RUNS_DIR / rname / "summary.json").exists():
            skipped += 1
        else:
            pending.append(j)

    log(f"=== QUEUE: {args.manifest} | total={len(jobs)} skipped={skipped} pending={len(pending)} gpus={gpus} ===")
    if not pending:
        log("All jobs already completed!")
        if qlog:
            qlog.close()
        return

    active = {}
    done_ok = 0
    done_fail = []
    t0_all = time.perf_counter()

    while pending or active:
        for gpu in gpus:
            if gpu not in active and pending:
                job = pending.pop(0)
                rname = job["run_name"]
                out_dir = RUNS_DIR / rname
                out_dir.mkdir(parents=True, exist_ok=True)
                log_path = out_dir / "train.log"
                cmd = [PYTHON, TRAIN_SCRIPT, "--run_name", rname, "--gpu", str(gpu)] + list(job["cli_args"])
                log_fh = open(log_path, "w", encoding="utf-8")
                proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, cwd=str(ROOT))
                active[gpu] = (job, proc, log_fh, time.perf_counter())
                log(f"[START GPU {gpu}] {rname} (remaining={len(pending)})")
                time.sleep(2.5)

        finished_gpus = []
        for gpu, (job, proc, log_fh, ts) in active.items():
            ret = proc.poll()
            if ret is not None:
                log_fh.close()
                rname = job["run_name"]
                dt = (time.perf_counter() - ts) / 60.0
                if ret == 0 and (RUNS_DIR / rname / "summary.json").exists():
                    done_ok += 1
                    log(f"[DONE  GPU {gpu}] {rname} | {fmt_summary(RUNS_DIR / rname / 'summary.json')}")
                else:
                    done_fail.append((rname, ret))
                    log(f"[FAIL  GPU {gpu}] {rname} exit={ret} ({dt:.1f}m) -> check runs/{rname}/train.log")
                finished_gpus.append(gpu)

        for gpu in finished_gpus:
            del active[gpu]

        if active:
            time.sleep(3.0)

    total_m = (time.perf_counter() - t0_all) / 60.0
    log(f"=== QUEUE FINISHED in {total_m:.1f}m | ok={done_ok} fail={len(done_fail)} skipped={skipped} ===")
    if done_fail:
        log(f"FAILED JOBS: {done_fail}")
    if qlog:
        qlog.close()
    if done_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
