#!/usr/bin/env python3
"""Scaling benchmark: how many 30 fps streams does one GPU sustain?

For each precision and stream count it generates the pipeline config, runs
deepstream-app, reads DeepStream's own per-stream FPS counters (**PERF lines),
samples GPU utilisation with nvidia-smi, and appends one row to a CSV.

Run inside the DeepStream container, from the repo root:
    python3 scripts/benchmark.py --precisions fp16 int8 --streams 1 4 8 12 16 20 24 28 32
    python3 scripts/benchmark.py --precisions int8 --interval 1      # frame skip + tracker

file mode (default): every stream decodes the same 1080p file with no clock
sync, so each stream runs as fast as the GPU allows. A stream count is "real
time" when the slowest stream still reaches 30 fps.
rtsp mode: live cameras from scripts/start_rtsp_streams.sh, capped at 30 fps
by the source; confirms the file-mode result under real network input.
"""
import argparse
import csv
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DS = ROOT / "deepstream"
sys.path.insert(0, str(DS))
import generate_config as gen  # noqa: E402

PERF_RE = re.compile(r"([\d.]+)\s*\(([\d.]+)\)")


def parse_perf(lines: list[str], skip_intervals: int) -> list[list[float]]:
    """Per-interval lists of per-stream instantaneous FPS from **PERF lines."""
    rows = []
    for line in lines:
        if not line.startswith("**PERF:") or "FPS" in line:
            continue
        vals = [float(m.group(1)) for m in PERF_RE.finditer(line)]
        if vals:
            rows.append(vals)
    return rows[skip_intervals:]


def summarise(rows: list[list[float]], n: int) -> dict:
    rows = [r for r in rows if len(r) == n]
    if not rows:
        return {"agg_fps": 0.0, "mean_stream_fps": 0.0, "min_stream_fps": 0.0, "intervals": 0}
    per_stream = [statistics.mean(r[i] for r in rows) for i in range(n)]
    return {
        "agg_fps": round(sum(per_stream), 1),
        "mean_stream_fps": round(statistics.mean(per_stream), 2),
        "min_stream_fps": round(min(per_stream), 2),
        "intervals": len(rows),
    }


class GpuSampler:
    """Polls nvidia-smi once a second in the background."""

    def __init__(self) -> None:
        self.util, self.mem, self.proc = [], [], None

    def start(self) -> None:
        try:
            self.proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits", "-lms", "1000"],
                stdout=subprocess.PIPE, text=True)
        except FileNotFoundError:
            return
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            try:
                u, m = (float(x) for x in line.split(","))
                self.util.append(u)
                self.mem.append(m)
            except ValueError:
                pass

    def stop(self, skip: int) -> tuple[float, float]:
        if self.proc:
            self.proc.terminate()
        u, m = self.util[skip:] or self.util, self.mem[skip:] or self.mem
        return (round(statistics.mean(u), 1) if u else 0.0, round(max(m), 0) if m else 0.0)


def run_app(seconds: float, log: Path, env: dict, stop_when=None) -> list[str]:
    cmd = ["deepstream-app", "-c", "run_app.txt"]
    if subprocess.run(["which", "stdbuf"], capture_output=True).returncode == 0:
        cmd = ["stdbuf", "-oL"] + cmd  # line-buffer so PERF lines arrive live
    lines: list[str] = []
    with open(log, "w") as fh:
        p = subprocess.Popen(cmd, cwd=DS, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, errors="replace")

        def pump() -> None:
            for line in p.stdout:
                fh.write(line)
                lines.append(line.rstrip("\n"))

        t = threading.Thread(target=pump, daemon=True)
        t.start()
        end = time.time() + seconds
        while time.time() < end and p.poll() is None:
            if stop_when and stop_when():
                time.sleep(5)
                break
            time.sleep(1)
        if p.poll() is None:
            p.send_signal(signal.SIGINT)
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                p.kill()
        t.join(5)
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--precisions", nargs="+", default=["fp16", "int8"], choices=list(gen.NETWORK_MODE))
    ap.add_argument("--streams", nargs="+", type=int, default=[1, 4, 8, 12, 16, 20, 24, 28, 32])
    ap.add_argument("--interval", type=int, default=0)
    ap.add_argument("--mode", choices=["file", "rtsp"], default="file")
    ap.add_argument("--engine-batch", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=15, help="seconds ignored at the start of each run")
    ap.add_argument("--duration", type=int, default=45, help="seconds measured per run")
    ap.add_argument("--target-fps", type=float, default=30.0)
    ap.add_argument("--stop-below", action="store_true",
                    help="stop a precision once the slowest stream falls under 70%% of target")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="extra args passed to generate_config.py (e.g. --osd --video media/x.mp4)")
    ap.add_argument("--out", default=str(ROOT / "results" / "scaling.csv"))
    a = ap.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    logs = ROOT / "results" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    calib = DS / "calibration.txt"
    if calib.exists():
        env["INT8_CALIB_IMG_PATH"] = str(calib)
        env.setdefault("INT8_CALIB_BATCH_SIZE", "8")

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip() or "unknown GPU"
    fields = ["timestamp", "gpu", "mode", "precision", "interval", "streams", "agg_fps",
              "mean_stream_fps", "min_stream_fps", "realtime", "gpu_util_pct", "gpu_mem_mb", "intervals"]
    new = not out.exists()
    skip = max(1, round(a.warmup / 5))

    for prec in a.precisions:
        if prec == "int8" and "INT8_CALIB_IMG_PATH" not in env and not (DS / "calib.table").exists():
            print("int8 needs deepstream/calibration.txt or an existing calib.table; skipping int8")
            continue
        engine = DS / gen.engine_name(a.engine_batch, prec)
        common = ["--precision", prec, "--engine-batch", str(a.engine_batch),
                  "--interval", str(a.interval), "--mode", a.mode] + a.extra
        if not engine.exists():
            print(f"[{prec}] building TensorRT engine (batch {a.engine_batch}); this can take 10-30 min ...")
            gen.main(["--streams", "1"] + common)
            run_app(3600, logs / f"build_{prec}.log", env, stop_when=engine.exists)
            if not engine.exists():
                print(f"[{prec}] engine build failed, see {logs / f'build_{prec}.log'}")
                continue
        for n in a.streams:
            gen.main(["--streams", str(n)] + common)
            g = GpuSampler()
            g.start()
            lines = run_app(a.warmup + a.duration, logs / f"{a.mode}_{prec}_i{a.interval}_n{n}.log", env)
            util, mem = g.stop(skip=a.warmup)
            s = summarise(parse_perf(lines, skip), n)
            rt = s["min_stream_fps"] >= a.target_fps * 0.97
            row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "gpu": gpu, "mode": a.mode,
                   "precision": prec, "interval": a.interval, "streams": n, **s,
                   "realtime": int(rt), "gpu_util_pct": util, "gpu_mem_mb": mem}
            row = {k: row[k] for k in fields}
            with open(out, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                if new:
                    w.writeheader()
                    new = False
                w.writerow(row)
            print(f"[{prec} i={a.interval}] {n:>3} streams: {s['agg_fps']:>7.1f} fps total, "
                  f"slowest {s['min_stream_fps']:>6.1f} fps, GPU {util:>5.1f}%  {'REAL-TIME' if rt else ''}")
            if s["intervals"] == 0:
                print(f"   no PERF data; check {logs}")
            if a.stop_below and s["min_stream_fps"] < a.target_fps * 0.7:
                break
    print(f"Results appended to {out}")


if __name__ == "__main__":
    main()
