"""Download the YOLO26 PyTorch weights and export each size to 32-bit and 16-bit Core ML.

Usage: python bench/export.py [--sizes n s m l x]
"""

from __future__ import annotations

import argparse
import os
import shutil

from ultralytics import YOLO

from common import IMGSZ, MODELS, SIZES, model_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    args = ap.parse_args()

    MODELS.mkdir(exist_ok=True)
    os.chdir(MODELS)  # Ultralytics downloads weights into the working directory
    for size in args.sizes:
        pt = model_path(size, "pt")
        model = YOLO(pt.name)  # downloads yolo26{size}.pt if missing
        for fmt, half in [("coreml-fp32", False), ("coreml-fp16", True)]:
            dest = model_path(size, fmt)
            if dest.exists():
                print(f"skip {dest.relative_to(MODELS)} (exists)")
                continue
            out = model.export(format="coreml", imgsz=IMGSZ, half=half)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(out, dest)
            print(f"wrote {dest.relative_to(MODELS)}")


if __name__ == "__main__":
    main()
