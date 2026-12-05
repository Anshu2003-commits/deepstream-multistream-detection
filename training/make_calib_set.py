#!/usr/bin/env python3
"""Pick random dataset images for DeepStream INT8 calibration and zip them.

The zip goes to the GPU machine; scripts/make_calibration_list.sh turns it
into the calibration.txt list DeepStream-Yolo reads.

    python training/make_calib_set.py --count 500
"""
import argparse
import random
import zipfile
from pathlib import Path

from ultralytics.data.utils import check_det_dataset

EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="construction-ppe.yaml")
    p.add_argument("--count", type=int, default=500)
    p.add_argument("--out", default="calib_images.zip")
    a = p.parse_args()

    d = check_det_dataset(a.data)
    dirs = []
    for split in ("train", "val"):
        v = d.get(split)
        dirs += [Path(x) for x in (v if isinstance(v, list) else [v])]
    imgs = sorted(f for x in dirs for f in x.rglob("*") if f.suffix.lower() in EXT)
    random.Random(0).shuffle(imgs)
    pick = imgs[: a.count]

    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        for i, f in enumerate(pick):
            name = f"{i:04d}{f.suffix.lower()}"
            z.write(f, f"calib_images/{name}")
    print(f"Wrote {len(pick)} of {len(imgs)} images to {a.out}")


if __name__ == "__main__":
    main()
