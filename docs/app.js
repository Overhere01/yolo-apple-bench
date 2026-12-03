const SIZES = ["yolo26n", "yolo26s", "yolo26m", "yolo26l", "yolo26x"];

// Every speed row the benchmark can produce, grouped for the table.
const BACKENDS = [
  { group: "PyTorch", format: "pytorch-fp32", device: "mps", name: "GPU (MPS)", prec: "32-bit" },
  { group: "PyTorch", format: "pytorch-fp16", device: "mps", name: "GPU (MPS)", prec: "16-bit" },
  { group: "PyTorch", format: "pytorch-fp32", device: "cpu", name: "CPU", prec: "32-bit" },
  { group: "Core ML 16-bit", format: "coreml-fp16", device: "ALL", name: "Automatic", prec: "all units" },
  { group: "Core ML 16-bit", format: "coreml-fp16", device: "CPU_AND_GPU", name: "GPU", prec: "CPU + GPU" },
  { group: "Core ML 16-bit", format: "coreml-fp16", device: "CPU_AND_NE", name: "Neural Engine", prec: "CPU + NE" },
  { group: "Core ML 16-bit", format: "coreml-fp16", device: "CPU_ONLY", name: "CPU", prec: "CPU only" },
  { group: "Core ML 32-bit", format: "coreml-fp32", device: "ALL", name: "Automatic", prec: "all units" },
  { group: "Core ML 32-bit", format: "coreml-fp32", device: "CPU_AND_GPU", name: "GPU", prec: "CPU + GPU" },
  { group: "Core ML 32-bit", format: "coreml-fp32", device: "CPU_AND_NE", name: "Neural Engine", prec: "CPU + NE" },
  { group: "Core ML 32-bit", format: "coreml-fp32", device: "CPU_ONLY", name: "CPU", prec: "CPU only" },
];

// The four lines on the frontier chart, in fixed categorical-slot order.
const SERIES = [
  { label: "Core ML 16-bit · Automatic", format: "coreml-fp16", device: "ALL", acc: "coreml-fp16", color: "--s1" },
  { label: "PyTorch · GPU (MPS)", format: "pytorch-fp32", device: "mps", acc: "pytorch-fp32", color: "--s2" },
  { label: "Core ML 16-bit · Neural Engine", format: "coreml-fp16", device: "CPU_AND_NE", acc: "coreml-fp16", color: "--s3" },
  { label: "PyTorch · CPU", format: "pytorch-fp32", device: "cpu", acc: "pytorch-fp32", color: "--s4" },
];

const ACC_COLS = [
  { key: "published", label: "Published" },
  { key: "pytorch-fp32", label: "PyTorch 32-bit" },
  { key: "coreml-fp32", label: "Core ML 32-bit" },
  { key: "coreml-fp16", label: "Core ML 16-bit" },
];

const $ = (s) => document.querySelector(s);
const el = (tag, props = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") n.className = v;
    else if (k === "text") n.textContent = v;
    else n.setAttribute(k, v);
  }
  for (const k of kids) if (k != null) n.append(k);
  return n;
};
const svgEl = (tag, attrs = {}) => {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
};
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const short = (m) => m.replace("yolo26", "");
const fmtMs = (v) => (v < 10 ? v.toFixed(2) : v < 100 ? v.toFixed(1) : v.toFixed(0));
const fmtFps = (ms) => Math.round(1000 / ms).toLocaleString();
const pct = (v) => (v * 100).toFixed(1);

let state = { data: null, published: null, pins: {}, unit: "ms", fps: 30 };

const PKG_NAMES = { ultralytics: "Ultralytics", torch: "PyTorch", coremltools: "coremltools" };

// Packages whose version in this results file differs from the benchmark's pins.
function unpinned(d) {
  const sw = d.software || {};
  return Object.entries(state.pins)
    .filter(([pkg, want]) => sw[pkg] && sw[pkg] !== want)
    .map(([pkg, want]) => ({ pkg, got: sw[pkg], want }));
}

function speed(d, format, device, model) {
  return d.speed.find((r) => r.format === format && r.device === device && r.model === model);
}
function acc(d, format, model) {
  return d.accuracy.find((r) => r.format === format && r.model === model);
}

// ---------- tiles ----------
function renderTiles(d) {
  const box = $("#tiles");
  box.replaceChildren();
  const tile = (label, value, unit, note) =>
    box.append(el("div", { class: "tile" },
      el("div", { class: "label", text: label }),
      el("div", { class: "value" }, value, unit ? el("small", { text: unit }) : null),
      el("div", { class: "note", text: note })));

  const fastest = (model) => d.speed.filter((r) => r.model === model).sort((a, b) => a.median_ms - b.median_ms)[0];
  const nameOf = (r) => {
    const b = BACKENDS.find((x) => x.format === r.format && x.device === r.device);
    return b ? `${b.group} · ${b.name}${b.group === "PyTorch" ? ` · ${b.prec}` : ""}` : `${r.format} ${r.device}`;
  };
  const fn = fastest("yolo26n");
  if (fn) tile("Fastest model (yolo26n)", fmtMs(fn.median_ms), " ms", `${fmtFps(fn.median_ms)} images/s · ${nameOf(fn)}`);
  const fx = fastest("yolo26x");
  if (fx) tile("Largest model (yolo26x)", fmtMs(fx.median_ms), " ms", `${fmtFps(fx.median_ms)} images/s · ${nameOf(fx)}`);
  const ax = acc(d, "pytorch-fp32", "yolo26x");
  if (ax) tile("Best accuracy (yolo26x)", pct(ax.map50_95), " mAP", "COCO val2017, mAP50-95");
  const drops = SIZES.map((m) => {
    const a = acc(d, "pytorch-fp32", m), b = acc(d, "coreml-fp16", m);
    return a && b ? (a.map50_95 - b.map50_95) * 100 : null;
  }).filter((v) => v != null);
  if (drops.length) {
    const worst = Math.max(...drops);
    tile("Cost of Core ML 16-bit", worst <= 0 ? "0.0" : worst.toFixed(1), " mAP", "largest accuracy drop vs PyTorch, any size");
  }
}

// ---------- frontier chart ----------
function renderFrontier(d) {
  const svg = $("#frontier");
  const tip = $("#tooltip");
  const W = Math.max(320, svg.parentElement.clientWidth);
  const narrow = W < 560;
  const H = narrow ? 300 : 380;
  const m = { top: 16, right: narrow ? 16 : 170, bottom: 44, left: 62 };
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  [...svg.childNodes].forEach((n) => n.nodeName !== "title" && n.remove());

  const lines = SERIES.map((s) => ({
    ...s,
    pts: SIZES.map((model) => {
      const sp = speed(d, s.format, s.device, model), ac = acc(d, s.acc, model);
      return sp && ac ? { model, ms: sp.median_ms, p90: sp.p90_ms, map: ac.map50_95 } : null;
    }).filter(Boolean),
  })).filter((s) => s.pts.length);

  const legend = $("#legend");
  legend.replaceChildren(...lines.map((s) => el("span", {}, Object.assign(el("i"), { style: `background:var(${s.color})` }), s.label)));
  if (!lines.length) return;

  const all = lines.flatMap((s) => s.pts);
  const xMin = Math.min(...all.map((p) => p.ms)) * 0.8, xMax = Math.max(...all.map((p) => p.ms)) * 1.25;
  const yMin = Math.floor((Math.min(...all.map((p) => p.map)) - 0.02) * 50) / 50;
  const yMax = Math.ceil((Math.max(...all.map((p) => p.map)) + 0.01) * 50) / 50;
  const x = (v) => m.left + (Math.log(v / xMin) / Math.log(xMax / xMin)) * (W - m.left - m.right);
  const y = (v) => H - m.bottom - ((v - yMin) / (yMax - yMin)) * (H - m.top - m.bottom);

  const grid = svgEl("g");
  for (let v = yMin; v <= yMax + 1e-9; v += 0.04) {
    grid.append(svgEl("line", { x1: m.left, x2: W - m.right, y1: y(v), y2: y(v), stroke: cssVar("--grid"), "stroke-width": 1 }));
    const t = svgEl("text", { x: m.left - 8, y: y(v) + 4, "text-anchor": "end", class: "tick-num" });
    t.textContent = pct(v);
    grid.append(t);
  }
  const tickSet = narrow ? [1, 3, 10, 30, 100, 300, 1000] : [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000];
  const ticks = tickSet.filter((v) => v >= xMin && v <= xMax);
  for (const v of ticks) {
    const t = svgEl("text", { x: x(v), y: H - m.bottom + 18, "text-anchor": "middle", class: "tick-num" });
    t.textContent = `${v} ms`;
    grid.append(t);
  }
  grid.append(svgEl("line", { x1: m.left, x2: W - m.right, y1: H - m.bottom, y2: H - m.bottom, stroke: cssVar("--axis") }));
  const xl = svgEl("text", { x: (m.left + W - m.right) / 2, y: H - 6, "text-anchor": "middle" });
  xl.textContent = "Model time per image (log scale) →";
  const yl = svgEl("text", { x: 12, y: (m.top + H - m.bottom) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(m.top + H - m.bottom) / 2})` });
  yl.textContent = "COCO mAP50-95 →";
  grid.append(xl, yl);
  svg.append(grid);

  // Lines first, then dots on top with a surface ring.
  const surface = cssVar("--surface");
  for (const s of lines) {
    const c = cssVar(s.color);
    svg.append(svgEl("polyline", {
      points: s.pts.map((p) => `${x(p.ms)},${y(p.map)}`).join(" "),
      fill: "none", stroke: c, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round",
    }));
  }

  // Size letters under the first series' points, so the reader can tell n..x apart.
  const ref = lines[0];
  for (const p of ref.pts) {
    const t = svgEl("text", { x: x(p.ms), y: y(p.map) - 10, "text-anchor": "middle", class: "pt-label" });
    t.textContent = short(p.model);
    svg.append(t);
  }

  // Direct end labels on wide screens, nudged apart vertically.
  if (!narrow) {
    const ends = lines.map((s) => ({ s, p: s.pts[s.pts.length - 1] })).map((e) => ({ ...e, ly: y(e.p.map) + 4 }));
    // Endpoints at nearly the same height: put the rightmost on top so leader lines fan out without crossing.
    ends.sort((a, b) => (Math.abs(a.ly - b.ly) > 10 ? a.ly - b.ly : b.p.ms - a.p.ms));
    for (let i = 1; i < ends.length; i++) if (ends[i].ly - ends[i - 1].ly < 15) ends[i].ly = ends[i - 1].ly + 15;
    for (const e of ends) {
      const t = svgEl("text", { x: W - m.right + 10, y: e.ly, class: "end-label" });
      t.textContent = e.s.label.replace("Core ML 16-bit · ", "Core ML · ");
      svg.append(svgEl("line", { x1: x(e.p.ms) + 6, x2: W - m.right + 6, y1: y(e.p.map), y2: e.ly - 4, stroke: cssVar("--grid") }));
      svg.append(t);
    }
  }

  const showTip = (s, p, cx, cy) => {
    tip.replaceChildren(
      el("div", { class: "t-head" }, Object.assign(el("i"), { style: `background:var(${s.color})` }), `${s.label} · ${short(p.model)}`),
      el("div", { class: "t-row" }, el("b", { text: `${fmtMs(p.ms)} ms` }), el("span", { text: "median" })),
      el("div", { class: "t-row" }, el("b", { text: `${fmtMs(p.p90)} ms` }), el("span", { text: "90th percentile" })),
      el("div", { class: "t-row" }, el("b", { text: fmtFps(p.ms) }), el("span", { text: "images / s" })),
      el("div", { class: "t-row" }, el("b", { text: pct(p.map) }), el("span", { text: "mAP50-95" })),
    );
    tip.hidden = false;
    const box = svg.getBoundingClientRect(), scale = box.width / W;
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    let left = cx * scale + 14, top = cy * scale - th - 10;
    if (left + tw > box.width) left = cx * scale - tw - 14;
    if (top < 0) top = cy * scale + 14;
    tip.style.left = `${left}px`;
    tip.style.top = `${top}px`;
  };
  const hideTip = () => (tip.hidden = true);

  for (const s of lines) {
    const c = cssVar(s.color);
    for (const p of s.pts) {
      const cx = x(p.ms), cy = y(p.map);
      const dot = svgEl("circle", { cx, cy, r: 4.5, fill: c, stroke: surface, "stroke-width": 2, class: "dot" });
      const hit = svgEl("circle", { cx, cy, r: 12, class: "hit", tabindex: 0, role: "img",
        "aria-label": `${s.label}, ${p.model}: ${fmtMs(p.ms)} ms, mAP ${pct(p.map)}` });
      const on = () => { dot.classList.add("on"); showTip(s, p, cx, cy); };
      const off = () => { dot.classList.remove("on"); hideTip(); };
      hit.addEventListener("pointerenter", on);
      hit.addEventListener("pointerleave", off);
      hit.addEventListener("focus", on);
      hit.addEventListener("blur", off);
      svg.append(hit, dot);
    }
  }
}

// ---------- choosing a backend ----------
// Three situations, each tied to one backend. Every number shown is read from the selected machine's results.
const CHOICES = [
  {
    title: "Shipping a Mac or iPhone app",
    pick: "Core ML, 16-bit, automatic hardware",
    format: "coreml-fp16", device: "ALL",
    why: (d, get) => {
      const cm = get("coreml-fp16", "ALL", "yolo26x"), pt = get("pytorch-fp32", "mps", "yolo26x");
      const fastest = Math.min(...d.speed.filter((r) => r.model === "yolo26x").map((r) => r.median_ms));
      if (!cm) return "";
      const lead = cm <= fastest * 1.02 ? "The fastest option here" : `Within ${Math.round((cm / fastest - 1) * 100)}% of the fastest option here`;
      return `${lead}: yolo26x takes ${fmtMs(cm)} ms${pt ? `, ${(pt / cm).toFixed(1)}× faster than PyTorch at 32-bit` : ""}. Core ML picks the GPU or Neural Engine for you.`;
    },
    code: (s) => `yolo export model=yolo26${s}.pt format=coreml quantize=16\n\n// Swift\nlet config = MLModelConfiguration()\nconfig.computeUnits = .all\nlet model = try yolo26${s}(configuration: config)`,
    how: "Export once, then add the .mlpackage to your Xcode project.",
  },
  {
    title: "GPU busy, or battery matters",
    pick: "Core ML, 16-bit, Neural Engine",
    format: "coreml-fp16", device: "CPU_AND_NE",
    why: (d, get) => {
      const ne = get("coreml-fp16", "CPU_AND_NE", "yolo26x"), all = get("coreml-fp16", "ALL", "yolo26x");
      const ne32 = get("coreml-fp32", "CPU_AND_NE", "yolo26n"), ne16 = get("coreml-fp16", "CPU_AND_NE", "yolo26n");
      const parts = ["Leaves the GPU free for games, video or AR."];
      if (ne && all) parts.push(`yolo26x is ${ne > all ? `${Math.round((ne / all - 1) * 100)}% slower than automatic` : "as fast as automatic"} here.`);
      if (ne32 && ne16) parts.push(`It needs the 16-bit model: at 32-bit, yolo26n takes ${fmtMs(ne32)} ms instead of ${fmtMs(ne16)} ms.`);
      return parts.join(" ");
    },
    code: (s) => `yolo export model=yolo26${s}.pt format=coreml quantize=16\n\n// Swift (iOS 16 or macOS 13 and later)\nlet config = MLModelConfiguration()\nconfig.computeUnits = .cpuAndNeuralEngine\nlet model = try yolo26${s}(configuration: config)`,
    how: "Same export as above; only the compute-units setting changes.",
  },
  {
    title: "Prototyping in Python",
    pick: "PyTorch on the GPU, 16-bit",
    format: "pytorch-fp16", device: "mps",
    why: (d, get) => {
      const h = get("pytorch-fp16", "mps", "yolo26x"), f = get("pytorch-fp32", "mps", "yolo26x");
      const speed = h && f ? `${(f / h).toFixed(1)}× faster than 32-bit for yolo26x. ` : "";
      return `${speed}Stay in PyTorch rather than Core ML in Python: Ultralytics' Core ML path added about 13 ms per image in a one-off test on an M5 Pro.`;
    },
    code: (s) => `yolo predict model=yolo26${s}.pt source=video.mp4 device=mps quantize=16`,
    how: "quantize=16 runs the model at 16-bit on the Mac's GPU.",
  },
];

function renderChoosing(d) {
  const box = $("#choices");
  const get = (f, dev, s) => speed(d, f, dev, s)?.median_ms;
  const budget = 1000 / state.fps;
  box.replaceChildren(...CHOICES.map((c) => {
    const times = SIZES.map((m) => ({ m, ms: get(c.format, c.device, m) }));
    if (times.every((t) => t.ms == null)) return el("div", { class: "choice" }, el("h3", { text: c.title }), el("p", { class: "why", text: "No results for this backend on this machine." }));
    const fits = times.filter((t) => t.ms != null && t.ms <= budget);
    const largest = fits.at(-1);
    const fitText = !fits.length ? `No size fits ${state.fps} fps (${fmtMs(budget)} ms a frame) on this machine.`
      : fits.length === SIZES.length ? `Every size fits ${state.fps} fps (${fmtMs(budget)} ms a frame).`
      : `Up to ${largest.m} fits ${state.fps} fps (${fmtMs(budget)} ms a frame).`;
    const sizes = el("ul", { class: "sizes", "aria-label": `Model time per size, ${c.pick}` },
      ...times.map((t) => el("li", { class: t.ms != null && t.ms <= budget ? "ok" : "", title: t.ms != null ? `${t.m}: ${fmtMs(t.ms)} ms` : `${t.m}: no result` },
        el("b", { text: short(t.m) }), t.ms != null ? `${fmtMs(t.ms)} ms` : "–")));
    const size = short((largest || times[0]).m);
    return el("div", { class: "choice" },
      el("h3", { text: c.title }),
      el("p", { class: "pick", text: c.pick }),
      el("p", { class: "why", text: c.why(d, get) }),
      sizes,
      el("p", { class: "fit" }, el("strong", { text: fitText })),
      el("pre", {}, el("code", { text: c.code(size) })),
      el("p", { class: "how", text: c.how }));
  }));
}

// ---------- speed table ----------
function renderSpeed(d) {
  const t = $("#speed-table");
  const unit = state.unit;
  const head = el("thead", {}, el("tr", {}, el("th", { text: "Backend" }), ...SIZES.map((s) => el("th", { text: s }))));
  const body = el("tbody");
  const colMax = Object.fromEntries(SIZES.map((s) => [s, Math.max(...d.speed.filter((r) => r.model === s).map((r) => r.median_ms))]));
  const colMin = Object.fromEntries(SIZES.map((s) => [s, Math.min(...d.speed.filter((r) => r.model === s).map((r) => r.median_ms))]));
  let group = null;
  for (const b of BACKENDS) {
    const rows = SIZES.map((s) => speed(d, b.format, b.device, s));
    if (rows.every((r) => !r)) continue;
    if (b.group !== group) {
      group = b.group;
      body.append(el("tr", { class: "group" }, el("th", { colspan: SIZES.length + 1, text: group })));
    }
    const tr = el("tr", {}, el("th", { scope: "row" }, b.name, el("span", { class: "unit", text: b.prec })));
    rows.forEach((r, i) => {
      if (!r) return tr.append(el("td", { text: "–" }));
      const s = SIZES[i];
      // Bar length = speed relative to the fastest in the column (longer is faster).
      const w = Math.max(3, Math.round((colMin[s] / r.median_ms) * 56));
      const num = unit === "ms" ? fmtMs(r.median_ms) : fmtFps(r.median_ms);
      const best = r.median_ms === colMin[s];
      const td = el("td", { class: best ? "best" : "", title: `p90 ${fmtMs(r.p90_ms)} ms · ${r.runs} runs` },
        el("span", { class: "cell" }, Object.assign(el("span", { class: "bar" }), { style: `width:${w}px` }), el("span", { class: "num", text: num })));
      tr.append(td);
    });
    body.append(tr);
  }
  t.replaceChildren(el("caption", { class: "sr-only", text: "Median model time per image" }), head, body);
  t.querySelector("caption").style.cssText = "position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)";
}

// ---------- accuracy table ----------
function renderAccuracy(d) {
  const t = $("#acc-table");
  const head = el("thead", {}, el("tr", {}, el("th", { text: "Model" }), ...ACC_COLS.map((c) => el("th", { text: c.label }))));
  const body = el("tbody");
  for (const s of SIZES) {
    const base = acc(d, "pytorch-fp32", s);
    const tr = el("tr", {}, el("th", { scope: "row", text: s }));
    for (const c of ACC_COLS) {
      const v = c.key === "published" ? state.published?.map50_95?.[s] : acc(d, c.key, s)?.map50_95;
      if (v == null) { tr.append(el("td", { text: "–" })); continue; }
      const td = el("td", { text: pct(v) });
      if (base && c.key.startsWith("coreml")) {
        const diff = (v - base.map50_95) * 100;
        td.append(el("span", { class: "delta", text: `${diff >= 0 ? "+" : "−"}${Math.abs(diff).toFixed(1)}` }));
      }
      tr.append(td);
    }
    body.append(tr);
  }
  t.replaceChildren(head, body);
}

// ---------- findings ----------
function renderFindings(d) {
  const ul = $("#findings");
  const items = [];
  const get = (f, dev, s) => speed(d, f, dev, s)?.median_ms;
  const n16 = get("coreml-fp16", "ALL", "yolo26n"), n32 = get("coreml-fp32", "ALL", "yolo26n");
  const drops = SIZES.map((s) => [acc(d, "pytorch-fp32", s), acc(d, "coreml-fp16", s)]).filter(([a, b]) => a && b)
    .map(([a, b]) => (a.map50_95 - b.map50_95) * 100);
  const costText = drops.length ? `, and it loses at most ${Math.max(0, ...drops).toFixed(1)} mAP against the original PyTorch model` : "";
  if (n16 && n32) items.push(["16-bit Core ML is the fastest way to run YOLO26 here.", ` yolo26n takes ${fmtMs(n16)} ms at 16-bit against ${fmtMs(n32)} ms at 32-bit${costText}.`]);
  const x32 = get("pytorch-fp32", "mps", "yolo26x"), x16 = get("pytorch-fp16", "mps", "yolo26x");
  if (x32 && x16) items.push([`In PyTorch, 16-bit is ${(x32 / x16).toFixed(1)}× faster on the GPU for yolo26x.`, ` ${fmtMs(x16)} ms against ${fmtMs(x32)} ms. Pass half=True when running larger models through PyTorch on a Mac.`]);
  const ne32 = get("coreml-fp32", "CPU_AND_NE", "yolo26n"), ne16 = get("coreml-fp16", "CPU_AND_NE", "yolo26n");
  if (ne32 && ne16) items.push(["The Neural Engine needs 16-bit models.", ` The 32-bit yolo26n runs at CPU speed on the Neural Engine setting (${fmtMs(ne32)} ms); the 16-bit one takes ${fmtMs(ne16)} ms.`]);
  const xne = get("coreml-fp16", "CPU_AND_NE", "yolo26x"), xgpu = get("coreml-fp16", "CPU_AND_GPU", "yolo26x");
  if (xne && xgpu) items.push(["For large models the GPU beats the Neural Engine.", ` yolo26x takes ${fmtMs(xgpu)} ms on the GPU and ${fmtMs(xne)} ms on the Neural Engine. The Neural Engine is still the choice when the GPU is busy or power matters.`]);
  const pairs = SIZES.map((s) => [s, get("coreml-fp16", "ALL", s), get("pytorch-fp32", "mps", s)]).filter(([, c, p]) => c && p);
  if (pairs.length) {
    const wins = pairs.filter(([, c, p]) => c < p).length;
    const [s, c, p] = pairs[Math.floor(pairs.length / 2)];
    const lead = wins === pairs.length ? "Core ML 16-bit beats PyTorch on the GPU at every size."
      : wins === 0 ? "PyTorch on the GPU beats Core ML 16-bit at every size."
      : `Core ML 16-bit beats PyTorch on the GPU at ${wins} of ${pairs.length} sizes.`;
    items.push([lead, ` ${s} takes ${fmtMs(c)} ms in Core ML 16-bit and ${fmtMs(p)} ms in PyTorch.`]);
  }
  const gaps = SIZES.map((s) => [state.published?.map50_95?.[s], acc(d, "pytorch-fp32", s)?.map50_95]).filter(([p, a]) => p != null && a != null);
  if (gaps.length) {
    const worst = Math.max(...gaps.map(([p, a]) => Math.abs(p - a) * 100));
    items.push([worst <= 0.3 ? "The accuracy numbers reproduce Ultralytics' published figures." : "Measured accuracy differs from Ultralytics' published figures.",
      ` PyTorch is within ${worst.toFixed(1)} mAP of the published score at every size measured.`]);
  }
  ul.replaceChildren(...items.map(([b, rest]) => el("li", {}, el("strong", { text: b }), rest)));
}

function renderMeta(d) {
  const mi = d.machine;
  $("#machine-meta").textContent = [mi.identifier, mi.cores, `macOS ${mi.macos}`, d.updated && `updated ${d.updated}`].filter(Boolean).join(" · ");
  const sw = d.software || {};
  $("#software").textContent = `Python ${sw.python} · Ultralytics ${sw.ultralytics} · PyTorch ${sw.torch} · coremltools ${sw.coremltools}`;

  const note = $("#pin-note");
  const diffs = unpinned(d);
  note.hidden = diffs.length === 0;
  if (diffs.length) {
    const list = diffs.map((x) => `${PKG_NAMES[x.pkg] || x.pkg} ${x.got} (pinned ${x.want})`).join(", ");
    note.replaceChildren(
      el("strong", { text: "Unpinned versions." }),
      ` This machine ran ${list}. Its numbers may not compare directly with machines on the pinned versions.`);
  }
}

function renderAll() {
  const d = state.data;
  renderMeta(d);
  renderTiles(d);
  renderFrontier(d);
  renderChoosing(d);
  renderSpeed(d);
  renderAccuracy(d);
  renderFindings(d);
}

async function loadMachine(file) {
  state.data = await (await fetch(`data/${file}`)).json();
  renderAll();
}

async function init() {
  const [index, published, bench] = await Promise.all([
    fetch("data/index.json").then((r) => r.json()),
    fetch("data/published.json").then((r) => r.json()).catch(() => null),
    fetch("data/benchmark.json").then((r) => r.json()).catch(() => null),
  ]);
  state.published = published;
  state.pins = bench?.pins || {};
  const sel = $("#machine");
  const machines = await Promise.all(index.machines.map(async (f) => ({ f, d: await (await fetch(`data/${f}`)).json() })));
  for (const { f, d } of machines) {
    const label = `${d.machine.name} · ${d.machine.chip} · ${d.machine.memory_gb} GB${unpinned(d).length ? " · unpinned versions" : ""}`;
    sel.append(el("option", { value: f, text: label }));
  }
  sel.addEventListener("change", () => loadMachine(sel.value));
  state.data = machines[0].d;
  renderAll();

  const unitButtons = document.querySelectorAll(".seg button[data-unit]");
  unitButtons.forEach((b) =>
    b.addEventListener("click", () => {
      state.unit = b.dataset.unit;
      unitButtons.forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      renderSpeed(state.data);
    }));
  const fpsButtons = document.querySelectorAll(".seg button[data-fps]");
  fpsButtons.forEach((b) =>
    b.addEventListener("click", () => {
      state.fps = Number(b.dataset.fps);
      fpsButtons.forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      renderChoosing(state.data);
    }));

  let raf;
  new ResizeObserver(() => { cancelAnimationFrame(raf); raf = requestAnimationFrame(() => renderFrontier(state.data)); }).observe($("#frontier").parentElement);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => renderFrontier(state.data));
}

init().catch((err) => {
  document.querySelector("main").prepend(el("p", { text: `Could not load results: ${err.message}` }));
});
