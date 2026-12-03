"""Measure COCO val2017 accuracy (mAP50-95, mAP50) for each size and format.

Downloads only the COCO labels and the 5,000 validation images (about 1 GB), not the 19 GB
training set. Results go to docs/data/<machine>.json.

Usage: python bench/accuracy.py [--sizes n s m l x] [--formats pt coreml-fp32 coreml-fp16]
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import yaml
import ultralytics
from ultralytics import YOLO
from ultralytics.utils import ASSETS_URL
from ultralytics.utils.downloads import download

from common import IMGSZ, ROOT, SIZES, load_result, machine_info, model_path, save_result, upsert

DATASETS = ROOT / "datasets"
COCO = DATASETS / "coco"
FORMATS = ["pt", "coreml-fp32", "coreml-fp16"]


def coco_val_yaml() -> Path:
    if not (COCO / "images" / "val2017").exists():
        download([ASSETS_URL + "/coco2017labels.zip"], dir=DATASETS)
        download(["http://images.cocodataset.org/zips/val2017.zip"], dir=COCO / "images")
    cfg_path = DATASETS / "coco-val.yaml"
    names = yaml.safe_load(open(Path(ultralytics.__file__).parent / "cfg/datasets/coco.yaml"))["names"]
    cfg = {"path": str(COCO), "train": "val2017.txt", "val": "val2017.txt", "names": names}
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return cfg_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    ap.add_argument("--formats", nargs="+", default=FORMATS, choices=FORMATS)
    args = ap.parse_args()

    data = str(coco_val_yaml())
    info = machine_info()
    result = load_result(info)
    os.chdir(ROOT)

    for size in args.sizes:
        for fmt in args.formats:
            kw = dict(device="mps", batch=32) if fmt == "pt" else dict(batch=1)
            t = time.time()
            m = YOLO(str(model_path(size, fmt)), task="detect").val(
                data=data, imgsz=IMGSZ, plots=False, verbose=False,
                project=str(ROOT / "runs" / "val"), name=f"{size}-{fmt}", exist_ok=True, **kw)
            row = {
                "model": f"yolo26{size}",
                "format": "pytorch-fp32" if fmt == "pt" else fmt,
                "map50_95": round(float(m.box.map), 4),
                "map50": round(float(m.box.map50), 4),
                "images": 5000,
                "minutes": round((time.time() - t) / 60, 1),
            }
            upsert(result["accuracy"], row, ("model", "format"))
            save_result(info, result)
            print(f"yolo26{size:2} {row['format']:13} mAP50-95 {row['map50_95']:.4f}  mAP50 {row['map50']:.4f}", flush=True)


if __name__ == "__main__":
    main()
