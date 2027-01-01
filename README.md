# YOLO26 on Apple Silicon

How fast and how accurate is every [YOLO26](https://docs.ultralytics.com/models/yolo26/) model size on a Mac? This repo measures it across:

- **PyTorch** on the GPU (MPS, 32-bit and 16-bit) and on the CPU
- **Core ML** at 32-bit and 16-bit, on every compute-unit setting: automatic, CPU + GPU, CPU + Neural Engine, CPU only

and publishes the results as a static site in [`docs/`](docs/), ready for GitHub Pages.

**[See the results](https://overhere01.github.io/yolo-apple-bench/)** in your browser, with nothing to install.

## In plain terms

YOLO26 is a family of AI models that look at a picture and point out the things in it: a person here, a dog there. It
comes in five sizes. Small ones are quick but miss more; large ones are more accurate but slower. A Mac can also run
each one in several ways, and the choice makes a big difference to speed.

This project works like a car magazine's road test. It puts every size through the same tests, in each of those ways,
and publishes the results so you can pick the right one.

1. **It gets the models ready.** It downloads each size and makes versions in Apple's own format, including a lighter
   one that stores its numbers with fewer digits, a bit like writing 3.14 instead of 3.14159.
2. **It times them.** Each setup gets some practice runs to warm up and then 200 timed ones. The result is the middle
   time, so one unusually slow run doesn't spoil it.
3. **It marks their work.** Each model looks at the same 5,000 photos, where people have already labeled what's there,
   and gets a score for how well its answers match.
4. **It shows the results** on a web page, with a chart of speed against accuracy. People with other Macs can add
   theirs.

**What it found on one Mac, an M5 Pro:** the lighter version in Apple's format, run on the graphics chip, was the
fastest at every size and lost almost no accuracy. With the largest model, that took about 12 thousandths of a second
per picture, against about a third of a second for the original version on the Mac's main processor.

Two things to keep in mind. These times cover only the model's own thinking, and a real app also has to load each
picture and use the answer, so it will be slower. And other Macs will give different numbers.

## Results on an M5 Pro (64 GB)

| Model | Fastest backend | Model time | COCO mAP50-95 (Core ML 16-bit) |
|---|---|---|---|
| yolo26n | Core ML 16-bit on the GPU | 1.82 ms | 40.9 |
| yolo26x | Core ML 16-bit on the GPU | 11.9 ms | 57.4 |

Main findings:

- **16-bit Core ML is the fastest way to run YOLO26 on a Mac,** and it costs at most 0.2 mAP compared with the original PyTorch model.
- **In PyTorch, use 16-bit on the GPU for larger models.** yolo26x takes 15.6 ms at 16-bit against 34.1 ms at 32-bit.
- **The Neural Engine only works with 16-bit models.** 32-bit models fall back to CPU speed on the Neural Engine setting.
- **For larger models the GPU beats the Neural Engine,** but the Neural Engine is still the choice when the GPU is busy or power matters.
- **PyTorch accuracy reproduces Ultralytics' published numbers** to within 0.1 mAP at every size.

The site has the full tables and an interactive speed-vs-accuracy chart.

## Run it on your Mac

Needs an Apple Silicon Mac on macOS 14 or newer, with Python 3.11, 3.12 or 3.13.

`requirements.txt` pins Ultralytics 8.4.226, PyTorch 2.15.0 and coremltools 9.0, so results from different Macs are comparable. Changing a pin starts a new benchmark version: the reference Mac is rerun and the change is noted here. The same pins are in `docs/data/benchmark.json`, which the site uses to label results run with other versions; the results check fails if the two files disagree.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

1. **Export the models** (downloads the official weights, writes 32-bit and 16-bit Core ML into `models/`):

   ```bash
   python bench/export.py
   ```

2. **Measure speed** (about 15 minutes for all sizes):

   ```bash
   python bench/speed.py
   ```

3. **Measure accuracy** on COCO val2017 (downloads about 1 GB; roughly an hour for all sizes and formats):

   ```bash
   python bench/accuracy.py
   ```

Each script writes `docs/data/<chip>-<memory>gb.json` and updates `docs/data/index.json`, so the site picks up your machine automatically. Use `--sizes n s` to run a subset.

To view the site locally:

```bash
python -m http.server 8000 --directory docs
```

## Add your results

Open a pull request with your new `docs/data/*.json` file. Results from other chips (M1 to M5, base, Pro, Max, Ultra) are especially welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for how to get comparable numbers and what to include.

## Method

- **Speed** is the model call only: no image decoding, resizing or reading boxes back. PyTorch runs the fused model on a 640×640 tensor and waits for the GPU after each call. Core ML calls `MLModel.predict` on a 640×640 image. 20 warm-up runs, then the median and 90th percentile of 200 timed runs.
- **Accuracy** is `yolo val` on all 5,000 COCO val2017 images at 640 px, with default thresholds and the default (NMS) head, so it is comparable with Ultralytics' published table.
- **In a real app**, add image preprocessing and post-processing on top of the model time. Ultralytics' own Python Core ML path adds about 13 ms per image converting frames, so in Python, PyTorch on the GPU is usually quicker end to end.

## Layout

```
bench/      export.py, speed.py, accuracy.py, validate.py, common.py
.github/    the check that validates results files in pull requests
docs/       the static site (index.html, app.js, style.css)
docs/data/  one JSON file per machine, plus index.json, published.json and benchmark.json (the pins)
```

## License

The scripts, site and results in this repo are released under the [MIT License](LICENSE).

YOLO26 models and weights are from [Ultralytics](https://github.com/ultralytics/ultralytics) and are licensed separately under AGPL-3.0. They are downloaded at run time and not included here.
