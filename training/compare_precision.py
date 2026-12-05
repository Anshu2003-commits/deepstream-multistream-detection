#!/usr/bin/env python3
"""Measure what TensorRT FP16 and INT8 cost in accuracy, and gain in speed.

Exports the fine-tuned model to TensorRT engines and evaluates each on the
same validation split. Run on the same GPU family you deploy on (Colab T4).

    python training/compare_precision.py --weights runs/ppe/yolov8s_ppe/weights/best.pt
"""
import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

from evaluate import evaluate


def export_engine(weights: Path, data: str, mode: str) -> Path:
    model = YOLO(str(weights))
    kw = {"format": "engine", "imgsz": 640, "batch": 1}
    if mode == "fp16":
        kw["half"] = True
    elif mode == "int8":
        kw.update(int8=True, data=data)  # calibrates on images from the dataset
    out = Path(model.export(**kw))
    dst = out.with_name(f"{weights.stem}_{mode}.engine")
    shutil.move(str(out), dst)
    return dst


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data", default="construction-ppe.yaml")
    p.add_argument("--out", default="results/accuracy_precision.json")
    a = p.parse_args()
    w = Path(a.weights)

    rows = {"fp32_pytorch": evaluate(str(w), a.data)}
    for mode in ("fp16", "int8"):
        rows[f"{mode}_tensorrt"] = evaluate(str(export_engine(w, a.data, mode)), a.data)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=2))
    print(f"\n{'build':<16}{'mAP@50':>8}{'mAP@50-95':>11}{'infer ms':>10}")
    for k, r in rows.items():
        print(f"{k:<16}{r['map50']:>8.3f}{r['map50_95']:>11.3f}{r['speed_ms']['inference']:>10.2f}")
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
