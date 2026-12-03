"""Shared paths and machine/software metadata for the benchmark scripts."""

from __future__ import annotations

import json
import platform
import re
import subprocess
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
DATA_DIR = ROOT / "docs" / "data"
SIZES = ["n", "s", "m", "l", "x"]
# Files in docs/data/ that are not one machine's results.
SPECIAL_FILES = {"index.json", "published.json", "benchmark.json"}
IMGSZ = 640


def model_path(size: str, fmt: str) -> Path:
    """fmt: 'pt', 'coreml-fp32' or 'coreml-fp16'."""
    if fmt == "pt":
        return MODELS / f"yolo26{size}.pt"
    return MODELS / fmt / f"yolo26{size}.mlpackage"


def _sysctl(key: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _hw_profile() -> dict:
    try:
        out = subprocess.run(["system_profiler", "SPHardwareDataType"], capture_output=True, text=True).stdout
    except OSError:
        return {}
    fields = {}
    for line in out.splitlines():
        if ":" in line:
            k, v = line.strip().split(":", 1)
            fields[k.strip()] = v.strip()
    return fields


def _pkg(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def machine_info() -> dict:
    hw = _hw_profile()
    mem = int(_sysctl("hw.memsize") or 0) // 2**30
    chip = hw.get("Chip") or _sysctl("machdep.cpu.brand_string")
    return {
        "name": hw.get("Model Name", "Mac"),
        "identifier": hw.get("Model Identifier", ""),
        "chip": chip,
        "cores": hw.get("Total Number of Cores", ""),
        "memory_gb": mem,
        "macos": platform.mac_ver()[0],
    }


def software_info() -> dict:
    return {
        "python": platform.python_version(),
        "ultralytics": _pkg("ultralytics"),
        "torch": _pkg("torch"),
        "coremltools": _pkg("coremltools"),
    }


def machine_slug(info: dict) -> str:
    chip = re.sub(r"^Apple\s+", "", info["chip"])
    return re.sub(r"[^a-z0-9]+", "-", f"{chip} {info['memory_gb']}gb".lower()).strip("-")


def result_file(info: dict) -> Path:
    return DATA_DIR / f"{machine_slug(info)}.json"


def load_result(info: dict) -> dict:
    p = result_file(info)
    if p.exists():
        return json.loads(p.read_text())
    return {"machine": info, "software": software_info(), "speed": [], "accuracy": []}


def save_result(info: dict, result: dict) -> Path:
    """Write this machine's results and keep docs/data/index.json listing every machine file."""
    result["machine"] = info
    result["software"] = software_info()
    result["updated"] = date.today().isoformat()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    p = result_file(info)
    p.write_text(json.dumps(result, indent=2) + "\n")
    files = sorted(f.name for f in DATA_DIR.glob("*.json") if f.name not in SPECIAL_FILES)
    (DATA_DIR / "index.json").write_text(json.dumps({"machines": files}, indent=2) + "\n")
    return p


def upsert(rows: list[dict], row: dict, keys: tuple[str, ...]) -> None:
    """Replace the row with the same key fields, or append it."""
    for i, r in enumerate(rows):
        if all(r.get(k) == row.get(k) for k in keys):
            rows[i] = row
            return
    rows.append(row)
