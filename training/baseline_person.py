#!/usr/bin/env python3
"""Before/after on the one class COCO already knows: Person.

A COCO-pretrained YOLOv8 cannot detect helmets or vests at all, so the only
fair "before" number is on people. This script builds a person-only copy of
the validation split and scores both the stock COCO model and the fine-tuned
model on it, so the improvement comes from the same images and the same metric.

    python training/baseline_person.py --finetuned runs/ppe/yolov8s_ppe/weights/best.pt
"""
import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset, img2label_paths


def build_person_split(data: str, person_name: str, work: Path) -> Path:
    d = check_det_dataset(data)  # downloads the dataset if needed
    names = d["names"]
    pid = next(i for i, n in names.items() if n.lower() == person_name.lower())
    val_imgs = Path(d["val"]) if not isinstance(d["val"], list) else Path(d["val"][0])

    out_i, out_l = work / "images" / "val", work / "labels" / "val"
    if work.exists():
        shutil.rmtree(work)
    out_i.mkdir(parents=True)
    out_l.mkdir(parents=True)
    n_img = n_box = 0
    for img in sorted(val_imgs.iterdir()):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        lbl = Path(img2label_paths([str(img)])[0])
        rows = []
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                parts = line.split()
                if parts and int(parts[0]) == pid:
                    rows.append("0 " + " ".join(parts[1:]))
        shutil.copy(img, out_i / img.name)
        (out_l / (img.stem + ".txt")).write_text("\n".join(rows))
        n_img += 1
        n_box += len(rows)
    yaml = work / "person.yaml"
    yaml.write_text(f"path: {work.resolve()}\ntrain: images/val\nval: images/val\nnames:\n  0: person\n")
    print(f"Person-only val split: {n_img} images, {n_box} person boxes (source class id {pid})")
    return yaml


def person_ap(weights: str, yaml: Path, keep_class: int) -> dict:
    m = YOLO(weights).val(data=str(yaml), classes=[keep_class], imgsz=640, batch=16,
                          plots=False, verbose=False)
    return {"map50": round(float(m.box.map50), 4), "map50_95": round(float(m.box.map), 4)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--finetuned", required=True)
    p.add_argument("--pretrained", default="yolov8s.pt")
    p.add_argument("--data", default="construction-ppe.yaml")
    p.add_argument("--person-name", default="Person")
    p.add_argument("--out", default="results/baseline_person.json")
    a = p.parse_args()

    work = Path("person_only_val")
    yaml = build_person_split(a.data, a.person_name, work)

    # COCO class 0 is "person": it lines up with label 0 in the person-only split.
    before = person_ap(a.pretrained, yaml, keep_class=0)
    # In the fine-tuned model "Person" has its own id; remap by scoring on the
    # full dataset's Person class instead (same images, same labels).
    names = YOLO(a.finetuned).names
    pid = next(i for i, n in names.items() if n.lower() == a.person_name.lower())
    m = YOLO(a.finetuned).val(data=a.data, classes=[pid], imgsz=640, batch=16, plots=False, verbose=False)
    after = {"map50": round(float(m.box.map50), 4), "map50_95": round(float(m.box.map), 4)}

    r = {"class": "person", "coco_pretrained": before, "fine_tuned": after}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, indent=2))
    print(f"Person AP50: COCO pretrained {before['map50']:.3f} -> fine-tuned {after['map50']:.3f}")
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
