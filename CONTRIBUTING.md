# Contributing

Thanks for helping. The most useful contribution is **results from a Mac that isn't on the site yet**. Fixes to the scripts or the site are welcome too.

## Results we need most

Any Apple Silicon Mac whose chip and memory aren't already in [`docs/data/`](docs/data/). Especially:

- M1, M2, M3 and M4 chips
- Base, Max and Ultra variants of any generation
- Machines with 8 GB or 16 GB of memory

## Before you run

The benchmark is only useful if runs are comparable, so please:

- **Plug the Mac in** and turn **Low Power Mode off** (System Settings → Battery).
- **Close other apps,** especially browsers, video calls and anything using the GPU.
- **Let the Mac cool down** if it has just been working hard.
- **Use macOS 14 or newer and Python 3.11, 3.12 or 3.13** in a fresh virtual environment. The pinned PyTorch has no build for older macOS or Python 3.10, and coremltools has none for Python 3.14 yet.
- **Install the pinned versions** from `requirements.txt` exactly. Speed depends on the software as well as the chip, so everyone runs the same Ultralytics, PyTorch and coremltools. The scripts record every version in your results file, so there's nothing to write down.

If the pinned versions won't install on your Mac, run with newer ones and say so in your pull request. The site labels those results as "unpinned versions" and shows which packages differ, so readers know they may not compare directly.

## Run the benchmark

```bash
git clone https://github.com/Overhere01/yolo-apple-bench.git
cd yolo-apple-bench
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

1. **Export the models** (a few minutes; downloads about 240 MB of weights):

   ```bash
   python bench/export.py
   ```

2. **Measure speed** (about 15 minutes):

   ```bash
   python bench/speed.py
   ```

3. **Measure accuracy** (optional; downloads about 1 GB and takes roughly an hour):

   ```bash
   python bench/accuracy.py
   ```

   Speed results alone are welcome. Accuracy should be the same on every Mac, so it's mainly a check that your setup is sound.

Each script saves to `docs/data/<chip>-<memory>gb.json`, for example `m2-max-32gb.json`, and updates `docs/data/index.json`. You can rerun a script safely; it replaces your earlier numbers.

To check your results on the site before you send them:

```bash
python -m http.server 8000 --directory docs
```

Then open http://localhost:8000 and pick your Mac from the Machine menu.

## Open a pull request

1. Fork the repo and create a branch, for example `results/m2-max-32gb`.
2. Commit **only** your new `docs/data/*.json` file and the updated `docs/data/index.json`.
3. In the pull request description, include:
   - your Mac's model name (for example "MacBook Air 13-inch, M2, 2022")
   - whether it was plugged in, with Low Power Mode off
   - anything unusual during the run (fans loud, other apps open, a script retried)

If a file for your chip and memory already exists, still send yours and say so in the pull request. We'll compare the two runs and decide whether to keep one or average them.

## How results are checked

Every pull request runs an automatic check of the results files, and it must pass before the pull request can be merged. You can run the same check before you push:

```bash
python bench/validate.py
```

**Errors fail the check** and need fixing before a merge:

- a file that isn't valid JSON, or is missing the machine, software or speed fields
- impossible values, such as a 90th percentile below the median, or mAP50-95 above mAP50
- duplicate rows, or a backend or model the benchmark doesn't produce
- a file name that doesn't match its chip and memory
- `docs/data/index.json` not listing exactly the results files present
- the pins in `docs/data/benchmark.json` not matching `requirements.txt`

**Warnings don't fail the check,** but a maintainer will ask about them:

- fewer than all 55 speed rows (11 backends × 5 sizes)
- speeds in a surprising order: for example, 16-bit Core ML on the GPU not beating PyTorch on the CPU
- package versions that differ from the pins in `requirements.txt` (the site labels these results as unpinned)
- PyTorch accuracy more than 0.3 mAP from [Ultralytics' published numbers](https://docs.ultralytics.com/models/yolo26/)

Results with warnings aren't rejected outright; we'll ask about the setup and may suggest a rerun.

## Fixing the scripts or the site

- **Bugs:** open an issue with the command you ran, the full error, your macOS version and your `pip freeze` output.
- **Changes:** open an issue first for anything bigger than a small fix, so we can agree on the approach.
- **The site** is plain HTML, CSS and JavaScript in `docs/`, with no build step. Check it in light mode, dark mode and at phone width before sending changes.

## License

By contributing, you agree that your contributions are released under this repo's [MIT License](LICENSE).
