#!/usr/bin/env python3
"""Evaluate a model on the validation split and save per-class mAP as JSON.

Works for .pt weights and TensorRT .engine files:
    python training/evaluate.py --weights runs/ppe/yolov8s_ppe/weights/best.pt --out results/accuracy_fp32.json
"""
import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def evaluate(weights: str, data: str, imgsz: int = 640, batch: int = 16, half: bool = False) -> dict:
    model = YOLO(weights)
    if str(weights).endswith(".engine"):
        batch = 1  # engines exported without --dynamic have a fixed batch of 1
    m = model.val(data=data, imgsz=imgsz, batch=batch, half=half, split="val", plots=False, verbose=False)
    names = m.names
    per_class = []
    for i, c in enumerate(m.box.ap_class_index):
        per_class.append({
            "name": names[int(c)],
            "map50": round(float(m.box.ap50[i]), 4),
            "map50_95": round(float(m.box.ap[i]), 4),
        })
    return {
        "weights": str(weights),
        "map50": round(float(m.box.map50), 4),
        "map50_95": round(float(m.box.map), 4),
        "precision": round(float(m.box.mp), 4),
        "recall": round(float(m.box.mr), 4),
        "speed_ms": {k: round(float(v), 3) for k, v in m.speed.items()},
        "classes": per_class,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data", default="construction-ppe.yaml")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--half", action="store_true")
    p.add_argument("--out", default="results/accuracy.json")
    a = p.parse_args()

    r = evaluate(a.weights, a.data, a.imgsz, half=a.half)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, indent=2))
    print(f"mAP@50 {r['map50']:.3f}   mAP@50-95 {r['map50_95']:.3f}")
    for c in r["classes"]:
        print(f"  {c['name']:<12} AP50 {c['map50']:.3f}")
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
