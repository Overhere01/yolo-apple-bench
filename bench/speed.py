"""Time the model itself (no image loading or post-processing) for every size and backend.

Backends:
  PyTorch  fp32 / fp16 on the GPU (MPS), fp32 on the CPU
  Core ML  fp32 / fp16 on each compute-unit setting (ALL, CPU_AND_NE, CPU_AND_GPU, CPU_ONLY)

Every backend gets the same 640x640 input. Results go to docs/data/<machine>.json.

Usage: python bench/speed.py [--sizes n s m l x] [--runs 200] [--warmup 20]
"""

from __future__ import annotations

import argparse
import statistics
import time

import coremltools as ct
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from common import IMGSZ, SIZES, load_result, machine_info, model_path, save_result, upsert

COMPUTE_UNITS = ["ALL", "CPU_AND_NE", "CPU_AND_GPU", "CPU_ONLY"]


def time_fn(fn, runs: int, warmup: int) -> list[float]:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1000)
    return times


def summarize(times: list[float]) -> dict:
    return {
        "median_ms": round(statistics.median(times), 3),
        "p90_ms": round(statistics.quantiles(times, n=10)[8], 3),
        "runs": len(times),
    }


def bench_pytorch(size: str, device: str, half: bool, runs: int, warmup: int) -> list[float]:
    net = YOLO(str(model_path(size, "pt"))).model.fuse().eval().to(device)
    x = torch.rand(1, 3, IMGSZ, IMGSZ, device=device)
    if half:
        net, x = net.half(), x.half()
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)

    @torch.inference_mode()
    def step():
        net(x)
        sync()

    return time_fn(step, runs, warmup)


def bench_coreml(size: str, fmt: str, units: str, image: Image.Image, runs: int, warmup: int) -> list[float]:
    m = ct.models.MLModel(str(model_path(size, fmt)), compute_units=getattr(ct.ComputeUnit, units))
    key = m.get_spec().description.input[0].name
    return time_fn(lambda: m.predict({key: image}), runs, warmup)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", nargs="+", default=SIZES, choices=SIZES)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    args = ap.parse_args()

    info = machine_info()
    result = load_result(info)
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 256, (IMGSZ, IMGSZ, 3), dtype=np.uint8))

    configs = [("pytorch-fp32", "mps"), ("pytorch-fp16", "mps"), ("pytorch-fp32", "cpu")]
    configs += [(fmt, u) for fmt in ("coreml-fp32", "coreml-fp16") for u in COMPUTE_UNITS]

    for size in args.sizes:
        for fmt, unit in configs:
            if fmt.startswith("pytorch"):
                if unit == "mps" and not torch.backends.mps.is_available():
                    continue
                times = bench_pytorch(size, unit, fmt.endswith("fp16"), args.runs, args.warmup)
            else:
                times = bench_coreml(size, fmt, unit, image, args.runs, args.warmup)
            row = {"model": f"yolo26{size}", "format": fmt, "device": unit, **summarize(times)}
            upsert(result["speed"], row, ("model", "format", "device"))
            print(f"yolo26{size:2} {fmt:13} {unit:12} median {row['median_ms']:7.2f} ms  p90 {row['p90_ms']:7.2f} ms", flush=True)
            save_result(info, result)  # save as we go so a crash keeps earlier rows

    print(f"saved {save_result(info, result)}")


if __name__ == "__main__":
    main()
