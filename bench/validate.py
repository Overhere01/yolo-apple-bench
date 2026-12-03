"""Check the results files in docs/data/ before they are merged.

Errors (the check fails): a file the site can't read, wrong or missing fields, impossible values,
a file name that doesn't match its machine, or index.json out of step with the files.

Warnings (shown, but the check passes): missing speed rows, speeds in a surprising order,
accuracy far from Ultralytics' published numbers, or package versions that differ from the pins.
The contribution guide says these are discussed rather than rejected.

Uses only the standard library, so it runs without installing the benchmark's dependencies.

Usage: python bench/validate.py [docs/data/<file>.json ...]   (default: every results file)
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from common import DATA_DIR, ROOT, SIZES, SPECIAL_FILES, machine_slug

SPECIAL = SPECIAL_FILES
FORMATS_SPEED = {
    "pytorch-fp32": {"mps", "cpu"},
    "pytorch-fp16": {"mps"},
    "coreml-fp32": {"ALL", "CPU_AND_NE", "CPU_AND_GPU", "CPU_ONLY"},
    "coreml-fp16": {"ALL", "CPU_AND_NE", "CPU_AND_GPU", "CPU_ONLY"},
}
FORMATS_ACC = {"pytorch-fp32", "coreml-fp32", "coreml-fp16"}
MODELS = {f"yolo26{s}" for s in SIZES}
MACHINE_FIELDS = {"name": str, "identifier": str, "chip": str, "cores": str, "memory_gb": int, "macos": str}
SOFTWARE_FIELDS = ("python", "ultralytics", "torch", "coremltools")
MAX_ACC_GAP = 0.003  # 0.3 mAP, as in CONTRIBUTING.md


class Report:
    def __init__(self) -> None:
        self.errors: list[tuple[str, str]] = []
        self.warnings: list[tuple[str, str]] = []

    def error(self, file: str, msg: str) -> None:
        self.errors.append((file, msg))

    def warn(self, file: str, msg: str) -> None:
        self.warnings.append((file, msg))


def is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def pinned_versions() -> dict[str, str]:
    pins = {}
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_.-]+)\s*==\s*([^\s#]+)", line)
        if m:
            pins[m.group(1).lower()] = m.group(2)
    return pins


def check_file(path: Path, rep: Report, published: dict, pins: dict) -> None:
    name = path.name
    try:
        d = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        rep.error(name, f"not valid JSON: {e}")
        return
    if not isinstance(d, dict):
        rep.error(name, "top level must be an object")
        return

    # machine
    m = d.get("machine")
    if not isinstance(m, dict):
        rep.error(name, "missing 'machine' object")
        return
    for key, typ in MACHINE_FIELDS.items():
        if not isinstance(m.get(key), typ) or (typ is str and key in ("name", "chip") and not m.get(key)):
            rep.error(name, f"machine.{key} must be a {'non-empty ' if key in ('name', 'chip') else ''}{typ.__name__}")
    if isinstance(m.get("chip"), str) and isinstance(m.get("memory_gb"), int):
        expected = f"{machine_slug(m)}.json"
        if name != expected:
            rep.error(name, f"file name should be {expected} for chip '{m['chip']}' with {m['memory_gb']} GB")
        if not m["chip"].startswith("Apple M"):
            rep.warn(name, f"chip '{m['chip']}' doesn't look like Apple Silicon")

    # software
    sw = d.get("software")
    if not isinstance(sw, dict):
        rep.error(name, "missing 'software' object")
    else:
        for key in SOFTWARE_FIELDS:
            if not isinstance(sw.get(key), str):
                rep.error(name, f"software.{key} must be a version string")
        for pkg, want in pins.items():
            got = sw.get(pkg)
            if isinstance(got, str) and got != want:
                rep.warn(name, f"{pkg} {got} differs from the pinned {want}; the site will label these results as unpinned")

    if "updated" in d and not (isinstance(d["updated"], str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", d["updated"])):
        rep.error(name, "updated must be a YYYY-MM-DD date")

    # speed
    speed = d.get("speed")
    if not isinstance(speed, list):
        rep.error(name, "missing 'speed' list")
        speed = []
    seen = {}
    for i, r in enumerate(speed):
        where = f"speed[{i}]"
        if not isinstance(r, dict):
            rep.error(name, f"{where} must be an object")
            continue
        model, fmt, dev = r.get("model"), r.get("format"), r.get("device")
        if model not in MODELS:
            rep.error(name, f"{where}: unknown model {model!r}")
            continue
        if fmt not in FORMATS_SPEED or dev not in FORMATS_SPEED[fmt]:
            rep.error(name, f"{where}: unknown backend {fmt!r} / {dev!r}")
            continue
        key = (model, fmt, dev)
        if key in seen:
            rep.error(name, f"{where}: duplicate row for {model} {fmt} {dev}")
            continue
        med, p90, runs = r.get("median_ms"), r.get("p90_ms"), r.get("runs")
        if not (is_num(med) and med > 0 and is_num(p90) and p90 > 0):
            rep.error(name, f"{where}: median_ms and p90_ms must be positive numbers")
            continue
        if p90 < med:
            rep.error(name, f"{where}: p90_ms ({p90}) is below median_ms ({med})")
        if not (isinstance(runs, int) and runs >= 20):
            rep.error(name, f"{where}: runs must be a whole number of at least 20")
        elif runs < 200:
            rep.warn(name, f"{where}: only {runs} timed runs; the default is 200")
        if med > 5000:
            rep.warn(name, f"{where}: {med} ms is unusually slow for {model} {fmt} {dev}")
        seen[key] = med

    expected = {(f"yolo26{s}", f, dev) for s in SIZES for f, devs in FORMATS_SPEED.items() for dev in devs}
    missing = sorted(expected - set(seen))
    if missing:
        sample = ", ".join(f"{m_} {f} {dv}" for m_, f, dv in missing[:4])
        more = f" and {len(missing) - 4} more" if len(missing) > 4 else ""
        rep.warn(name, f"{len(missing)} of {len(expected)} speed rows missing: {sample}{more}")

    # sanity: the fastest path should beat the slowest one at every size
    for s in SIZES:
        model = f"yolo26{s}"
        fast, slow = seen.get((model, "coreml-fp16", "CPU_AND_GPU")), seen.get((model, "pytorch-fp32", "cpu"))
        if fast and slow and fast >= slow:
            rep.warn(name, f"{model}: Core ML 16-bit on the GPU ({fast} ms) is not faster than PyTorch on the CPU ({slow} ms)")
    for f, dev in [("coreml-fp16", "CPU_AND_GPU"), ("pytorch-fp32", "mps")]:
        times = [seen.get((f"yolo26{s}", f, dev)) for s in SIZES]
        known = [t for t in times if t]
        if len(known) == len(SIZES) and known[0] > known[-1]:
            rep.warn(name, f"{f} {dev}: yolo26n ({known[0]} ms) is slower than yolo26x ({known[-1]} ms)")

    # accuracy (optional)
    acc = d.get("accuracy", [])
    if not isinstance(acc, list):
        rep.error(name, "'accuracy' must be a list")
        acc = []
    seen_acc = set()
    for i, r in enumerate(acc):
        where = f"accuracy[{i}]"
        if not isinstance(r, dict):
            rep.error(name, f"{where} must be an object")
            continue
        model, fmt = r.get("model"), r.get("format")
        if model not in MODELS or fmt not in FORMATS_ACC:
            rep.error(name, f"{where}: unknown model or format {model!r} / {fmt!r}")
            continue
        if (model, fmt) in seen_acc:
            rep.error(name, f"{where}: duplicate row for {model} {fmt}")
            continue
        seen_acc.add((model, fmt))
        m95, m50 = r.get("map50_95"), r.get("map50")
        if not (is_num(m95) and 0 <= m95 <= 1 and is_num(m50) and 0 <= m50 <= 1):
            rep.error(name, f"{where}: map50_95 and map50 must be fractions between 0 and 1")
            continue
        if m95 > m50:
            rep.error(name, f"{where}: map50_95 ({m95}) is above map50 ({m50})")
        if fmt == "pytorch-fp32" and model in published:
            gap = abs(m95 - published[model])
            if gap > MAX_ACC_GAP:
                rep.warn(name, f"{model}: PyTorch mAP50-95 {m95 * 100:.1f} is {gap * 100:.1f} from the published {published[model] * 100:.1f} (limit 0.3)")


def check_index(rep: Report) -> None:
    idx_path = DATA_DIR / "index.json"
    try:
        idx = json.loads(idx_path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        rep.error("index.json", f"not readable: {e}")
        return
    listed = idx.get("machines") if isinstance(idx, dict) else None
    if not isinstance(listed, list) or not all(isinstance(x, str) for x in listed):
        rep.error("index.json", "must be {\"machines\": [\"<file>.json\", ...]}")
        return
    present = sorted(p.name for p in DATA_DIR.glob("*.json") if p.name not in SPECIAL)
    if sorted(listed) != present:
        extra, absent = sorted(set(listed) - set(present)), sorted(set(present) - set(listed))
        parts = []
        if absent:
            parts.append(f"missing {', '.join(absent)}")
        if extra:
            parts.append(f"lists files that don't exist: {', '.join(extra)}")
        rep.error("index.json", "; ".join(parts) + f". Expected {json.dumps({'machines': present})}")
    if len(listed) != len(set(listed)):
        rep.error("index.json", "lists a file more than once")


def check_pins(rep: Report, pins: dict) -> None:
    """The site labels unpinned results using docs/data/benchmark.json, so it must match requirements.txt."""
    try:
        site_pins = json.loads((DATA_DIR / "benchmark.json").read_text())["pins"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as e:
        rep.error("benchmark.json", f"not readable or missing 'pins': {e}")
        return
    if site_pins != pins:
        rep.error("benchmark.json", f"pins {json.dumps(site_pins)} don't match requirements.txt {json.dumps(pins)}")


def annotate(kind: str, file: str, msg: str) -> str:
    """Format for GitHub Actions annotations when running in CI, plain text otherwise."""
    rel = f"docs/data/{file}"
    if os.environ.get("GITHUB_ACTIONS") == "true":
        return f"::{kind} file={rel}::{msg}"
    return f"{kind.upper():7} {rel}: {msg}"


def main(argv: list[str]) -> int:
    files = [Path(a) for a in argv] if argv else sorted(p for p in DATA_DIR.glob("*.json") if p.name not in SPECIAL)
    files = [p for p in files if p.name not in SPECIAL]
    try:
        published = json.loads((DATA_DIR / "published.json").read_text())["map50_95"]
    except (OSError, KeyError, json.JSONDecodeError):
        published = {}
    pins = pinned_versions()

    rep = Report()
    for p in files:
        check_file(p, rep, published, pins)
    check_index(rep)
    check_pins(rep, pins)

    for file, msg in rep.warnings:
        print(annotate("warning", file, msg))
    for file, msg in rep.errors:
        print(annotate("error", file, msg))
    print(f"Checked {len(files)} results file(s): {len(rep.errors)} error(s), {len(rep.warnings)} warning(s).")
    return 1 if rep.errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
