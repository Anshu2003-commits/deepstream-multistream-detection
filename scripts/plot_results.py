#!/usr/bin/env python3
"""Turn benchmark and accuracy results into a chart, a Markdown summary and
the JSON the showcase page reads.

    python3 scripts/plot_results.py
Reads   results/scaling.csv (+ accuracy JSON files from Colab, if present)
Writes  results/scaling.png, results/RESULTS.md, results/showcase.json
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def load_rows(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("streams", "interval", "realtime"):
            r[k] = int(r[k])
        for k in ("agg_fps", "mean_stream_fps", "min_stream_fps", "gpu_util_pct", "gpu_mem_mb"):
            r[k] = float(r[k])
    return rows


def series(rows: list[dict]) -> dict:
    """Latest result per (mode, precision, interval, streams)."""
    s = defaultdict(dict)
    for r in sorted(rows, key=lambda r: r["timestamp"]):
        s[(r["mode"], r["precision"], r["interval"])][r["streams"]] = r
    return s


def label(key) -> str:
    mode, prec, interval = key
    t = prec.upper()
    if interval:
        t += f" + skip {interval}"
    if mode != "file":
        t += f" ({mode})"
    return t


def max_realtime(points: dict) -> int:
    ok = [n for n, r in points.items() if r["realtime"]]
    return max(ok) if ok else 0


def plot(s: dict, target: float, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    xmax = max(n for pts in s.values() for n in pts)
    ax.plot([0, xmax], [0, xmax * target], "--", color="#333", lw=1.2, label=f"real time ({target:g} fps x streams)")
    colors = {"FP32": "#8a8f98", "FP16": "#0b4f8a", "INT8": "#c1121f"}
    for key, pts in sorted(s.items(), key=lambda kv: label(kv[0])):
        xs = sorted(pts)
        ys = [pts[n]["agg_fps"] for n in xs]
        c = colors.get(key[1].upper(), None)
        ls = "-" if key[2] == 0 else ":"
        ax.plot(xs, ys, ls, marker="o", ms=4, lw=2.2 if key[1] == "int8" else 1.6, color=c, label=label(key))
        m = max_realtime(pts)
        if m:
            ax.annotate(f"{m} streams", (m, pts[m]["agg_fps"]), textcoords="offset points",
                        xytext=(-10, 10), ha="right", fontsize=9, color=c)
    gpu = next(iter(next(iter(s.values())).values()))["gpu"]
    ax.set_xlabel("concurrent 1080p streams")
    ax.set_ylabel("aggregate frames per second")
    ax.set_title(f"DeepStream YOLOv8s PPE detector on {gpu}", loc="left")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    print(f"Wrote {out}")


def read_json(name: str):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(RES / "scaling.csv"))
    ap.add_argument("--target-fps", type=float, default=30.0)
    a = ap.parse_args()

    rows = load_rows(Path(a.csv))
    if not rows:
        raise SystemExit("No benchmark rows yet. Run scripts/benchmark.py first.")
    s = series(rows)
    plot(s, a.target_fps, RES / "scaling.png")

    md = ["# Results", "", f"GPU: {rows[-1]['gpu']}", "", "## Scaling", "",
          "| Build | Max real-time streams | Aggregate FPS at that point | GPU util | GPU memory |",
          "|---|---:|---:|---:|---:|"]
    for key, pts in sorted(s.items(), key=lambda kv: label(kv[0])):
        m = max_realtime(pts)
        r = pts.get(m)
        md.append(f"| {label(key)} | {m} | {r['agg_fps']:.0f} | {r['gpu_util_pct']:.0f}% | {r['gpu_mem_mb']:.0f} MB |"
                  if r else f"| {label(key)} | 0 | - | - | - |")

    acc = read_json("accuracy_fp32.json")
    prec = read_json("accuracy_precision.json")
    base = read_json("baseline_person.json")
    if acc:
        md += ["", "## Accuracy (validation split)", "",
               f"mAP@50 **{acc['map50']:.3f}**, mAP@50-95 **{acc['map50_95']:.3f}**", "",
               "| Class | AP@50 |", "|---|---:|"]
        md += [f"| {c['name']} | {c['map50']:.3f} |" for c in acc["classes"]]
    if base:
        md += ["", f"Person AP@50: COCO-pretrained **{base['coco_pretrained']['map50']:.3f}** "
                   f"-> fine-tuned **{base['fine_tuned']['map50']:.3f}**"]
    if prec:
        md += ["", "## Precision trade-off (TensorRT, batch 1)", "",
               "| Build | mAP@50 | mAP@50-95 | Inference ms |", "|---|---:|---:|---:|"]
        md += [f"| {k} | {v['map50']:.3f} | {v['map50_95']:.3f} | {v['speed_ms']['inference']:.2f} |"
               for k, v in prec.items()]
    md += ["", "![scaling](scaling.png)", ""]
    (RES / "RESULTS.md").write_text("\n".join(md))
    print(f"Wrote {RES / 'RESULTS.md'}")

    # JSON in the shape the showcase page's "Use your numbers" box accepts.
    file_series = {k: v for k, v in s.items() if k[0] == "file" and k[2] == 0}
    streams = sorted({n for pts in file_series.values() for n in pts})
    show = {
        "model": "YOLOv8s",
        "gpu": rows[-1]["gpu"],
        "gpuShort": rows[-1]["gpu"].replace("NVIDIA", "").replace("Tesla", "").strip().split()[0],
        "ds": "7.1",
        "perStreamFps": a.target_fps,
        "streams": streams,
        "fps": {k[1].upper(): [file_series[k].get(n, {}).get("agg_fps", 0) for n in streams]
                for k in file_series},
    }
    if acc:
        show["classes"] = [{"name": c["name"], "after": c["map50"]} for c in acc["classes"]]
    if base:
        show["personBaseline"] = base
    (RES / "showcase.json").write_text(json.dumps(show, indent=1))
    print(f"Wrote {RES / 'showcase.json'}")


if __name__ == "__main__":
    main()
