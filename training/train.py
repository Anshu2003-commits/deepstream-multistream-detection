#!/usr/bin/env python3
"""Fine-tune a COCO-pretrained YOLOv8 detector on the Construction-PPE dataset.

Run on a GPU (Google Colab's free T4 is enough):
    python training/train.py --epochs 100

The dataset (Ultralytics Construction-PPE, CC BY 4.0) downloads automatically
on first use. Best weights land in runs/ppe/<name>/weights/best.pt.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="yolov8s.pt", help="pretrained checkpoint to start from")
    p.add_argument("--data", default="construction-ppe.yaml", help="dataset yaml")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--freeze", type=int, default=0,
                   help="freeze the first N layers (10 = whole backbone); 0 trains everything")
    p.add_argument("--name", default="yolov8s_ppe")
    p.add_argument("--project", default="runs/ppe")
    a = p.parse_args()

    model = YOLO(a.model)
    model.train(
        data=a.data,
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        freeze=a.freeze or None,
        close_mosaic=10,     # last 10 epochs without mosaic, closer to real frames
        cos_lr=True,
        patience=25,         # stop early if val mAP stops improving
        project=a.project,
        name=a.name,
        exist_ok=True,
        seed=0,
        deterministic=True,
    )
    best = Path(a.project) / a.name / "weights" / "best.pt"
    print(f"\nBest weights: {best.resolve()}")


if __name__ == "__main__":
    main()
