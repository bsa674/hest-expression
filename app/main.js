"use strict";
const $ = (id) => document.getElementById(id);
const el = (tag, text, attrs = {}) => {
  const node = document.createElement(tag);
  node.textContent = text;
  Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
  return node;
};
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const INK = css("--ink"), MUTED = css("--muted"), RULE = css("--rule");
const PICK = css("--pick"), BLUE = css("--blue"), ORANGE = css("--orange");
const LEVELS = 48;
// Same three stops as the figures in reports/.
const RAMP = Array.from({ length: LEVELS }, (_, i) => {
  const stops = [[226, 236, 248], [37, 125, 224], [8, 37, 77]];
  const t = (i / (LEVELS - 1)) * 2, k = Math.min(1, Math.floor(t));
  return `rgb(${stops[k].map((c, j) => Math.round(c + (stops[k + 1][j] - c) * (t - k)))})`;
});
const r2 = (v) => (v === null ? "undefined" : v.toFixed(2));
const MAPS = ["tissue", "measured", "predicted"];

const data = window.HEST;
if (!data) {
  $("verdict").textContent =
    "No data yet. Run: uv run python -m hest_expression.export_viz, then reload this page.";
  throw new Error("app/data.js is missing");
}

const bytes = (text) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
const ids = Object.keys(data.slides);
let slideId, gene, slide, g, values; // values: decoded expression of the current gene
let spot = -1;
let view = { zoom: 1, x: 0, y: 0 };

for (const s of Object.values(data.slides)) {
  s.n = s.x.length;
  s.raw = { measured: bytes(s.measured), predicted: bytes(s.predicted) };
  s.order = s.genes.map((_, i) => i).sort((a, b) => (s.pearson[b] ?? -2) - (s.pearson[a] ?? -2));
  const xs = [...s.x].sort((a, b) => a - b), ys = [...s.y].sort((a, b) => a - b);
  s.box = [xs[0] - s.step, ys[0] - s.step, xs.at(-1) + s.step, ys.at(-1) + s.step];
  s.img = new Image();
  s.img.onload = () => s === slide && drawMaps();
  s.img.src = s.image;
}

// ---------- state ----------
function choose(newSlide, newGene) {
  if (newSlide !== slideId) {
    slideId = newSlide;
    slide = data.slides[slideId];
    resetView();
  }
  gene = newGene;
  spot = -1;
  g = slide.genes.indexOf(gene);
  const [low, high] = slide.range.map((v) => v[g]);
  values = {};
  for (const kind of ["measured", "predicted"]) {
    const raw = slide.raw[kind].subarray(g * slide.n, (g + 1) * slide.n);
    values[kind] = Float32Array.from(raw, (b) => low + (b / 255) * (high - low));
  }
  $("slide").value = slideId;
  $("gene").replaceChildren(
    ...slide.order.map((i) => el("option", `${slide.genes[i]}  (r ${r2(slide.pearson[i])})`, { value: slide.genes[i] })),
  );
  $("gene").value = gene;
  $("keyname").textContent = `${gene}, predicted from the image`;
  $("low").textContent = slide.colour[0][g].toFixed(1);
  $("high").textContent = slide.colour[1][g].toFixed(1);
  writeVerdict();
  drawAll();
}

function writeVerdict() {
  const rank = slide.order.indexOf(g) + 1;
  const bias = slide.bias[g];
  const size = Math.abs(bias);
  const level = size < 0.1
    ? "Its average level is about right."
    : `On average it is predicted ${size.toFixed(1)} log units too ${bias < 0 ? "low" : "high"}.`;
  const link = el("a", "Look up this gene", {
    href: `https://www.ncbi.nlm.nih.gov/gene/?term=${encodeURIComponent(`${gene}[sym] AND human[orgn]`)}`,
    target: "_blank", rel: "noopener",
  });
  $("verdict").replaceChildren(
    el("b", gene),
    ` ranks ${rank} of ${slide.genes.length} in this patient, with a correlation of `,
    el("b", r2(slide.pearson[g])),
    `. The amount of other RNA in each spot alone gives ${r2(slide.reference[g])}. ${level} `,
    link,
  );
  for (const kind of ["measured", "predicted"]) {
    $(kind).setAttribute("aria-label", `${kind} ${gene} across the tissue of ${slideId}`);
  }
  $("tissue").setAttribute("aria-label", `H&E image of ${slideId}`);
  $("scatter").setAttribute("aria-label", `Measured against predicted ${gene}, correlation ${r2(slide.pearson[g])}`);
}

// ---------- tissue maps ----------
function resetView() {
  const [l, t, r, b] = slide.box;
  view = { zoom: 1, x: (l + r) / 2, y: (t + b) / 2 };
}
function setZoom(zoom, x = view.x, y = view.y) {
  if (zoom <= 1) resetView();
  else view = { zoom: Math.min(zoom, 16), x, y };
  drawMaps();
}
function prepare(canvas, height) {
  const w = canvas.clientWidth, dpr = window.devicePixelRatio || 1;
  canvas.style.height = `${height}px`;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [ctx, w, height];
}
// Keep finished drawings, so that moving the cursor does not redraw every spot.
const finished = {};
function keep(canvas) {
  const copy = document.createElement("canvas");
  copy.width = canvas.width;
  copy.height = canvas.height;
  copy.getContext("2d").drawImage(canvas, 0, 0);
  finished[canvas.id] = copy;
}
function restore(canvas) {
  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(finished[canvas.id], 0, 0);
  ctx.restore();
  return ctx;
}

let place; // image pixels to canvas pixels
function drawMaps() {
  const [l, t, r, b] = slide.box;
  const w = $("tissue").clientWidth;
  const h = Math.min((w * (b - t)) / (r - l), Math.max(320, window.innerHeight * 0.68));
  const k = Math.min(w / (r - l), h / (b - t)) * view.zoom;
  place = { k, x: w / 2 - view.x * k, y: h / 2 - view.y * k, w, h };
  $("maps").classList.toggle("zoomed", view.zoom > 1);
  document.querySelector('[data-zoom="0.5"]').disabled = view.zoom <= 1;
  document.querySelector('[data-zoom="0"]').disabled = view.zoom <= 1;
  document.querySelector('[data-zoom="2"]').disabled = view.zoom >= 16;
  for (const id of MAPS) {
    const [ctx] = prepare($(id), h);
    if (id !== "tissue") drawSpots(ctx, values[id]);
    else if (slide.img.complete) {
      ctx.drawImage(slide.img, place.x, place.y, slide.img.naturalWidth * k, slide.img.naturalHeight * k);
    }
    keep($(id));
  }
  drawCursor();
}
function drawSpots(ctx, v) {
  const [low, high] = slide.colour.map((c) => c[g]);
  const span = high > low ? high - low : 1;
  const radius = (slide.step * place.k) / 2;
  const bins = Array.from({ length: LEVELS }, () => []);
  for (let i = 0; i < slide.n; i++) {
    const t = Math.max(0, Math.min(1, (v[i] - low) / span));
    bins[Math.round(t * (LEVELS - 1))].push(i);
  }
  bins.forEach((members, level) => {
    ctx.fillStyle = RAMP[level];
    ctx.beginPath();
    for (const i of members) {
      const x = slide.x[i] * place.k + place.x, y = slide.y[i] * place.k + place.y;
      if (x < -radius || y < -radius || x > place.w + radius || y > place.h + radius) continue;
      ctx.moveTo(x + radius, y);
      ctx.arc(x, y, radius, 0, 2 * Math.PI);
    }
    ctx.fill();
  });
}
function drawCursor() {
  for (const id of MAPS) {
    const ctx = restore($(id));
    if (spot < 0) continue;
    ctx.beginPath();
    ctx.arc(slide.x[spot] * place.k + place.x, slide.y[spot] * place.k + place.y,
      Math.max(7, slide.step * place.k * 0.75), 0, 2 * Math.PI);
    ctx.lineWidth = 5;
    ctx.strokeStyle = "#fff";
    ctx.stroke();
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = PICK;
    ctx.stroke();
  }
  if (spot < 0) {
    $("spot").textContent = "Point at a spot to compare it across all three. Double-click to zoom, then drag to move.";
  } else {
    $("spot").replaceChildren(
      "This spot: measured ", el("b", values.measured[spot].toFixed(1)),
      ", predicted ", el("b", values.predicted[spot].toFixed(1)),
    );
  }
}
function pick(i) {
  if (i === spot) return;
  spot = i;
  drawCursor();
  drawScatterCursor();
}
function nearest(n, distance, limit) {
  let best = -1, least = limit;
  for (let i = 0; i < n; i++) {
    const d = distance(i);
    if (d < least) [best, least] = [i, d];
  }
  return best;
}
const toImage = (e) => [(e.offsetX - place.x) / place.k, (e.offsetY - place.y) / place.k];
let drag = null;
for (const id of MAPS) {
  const canvas = $(id);
  canvas.addEventListener("pointerdown", (e) => {
    if (view.zoom <= 1) return;
    drag = { px: e.clientX, py: e.clientY, x: view.x, y: view.y };
    canvas.setPointerCapture(e.pointerId);
  });
  for (const end of ["pointerup", "pointercancel"]) canvas.addEventListener(end, () => (drag = null));
  canvas.addEventListener("pointermove", (e) => {
    if (drag) {
      const [l, t, r, b] = slide.box;
      view.x = Math.max(l, Math.min(r, drag.x - (e.clientX - drag.px) / place.k));
      view.y = Math.max(t, Math.min(b, drag.y - (e.clientY - drag.py) / place.k));
      drawMaps();
      return;
    }
    const [x, y] = toImage(e);
    pick(nearest(slide.n, (i) => (slide.x[i] - x) ** 2 + (slide.y[i] - y) ** 2, slide.step ** 2));
  });
  canvas.addEventListener("pointerleave", () => pick(-1));
  canvas.addEventListener("dblclick", (e) => setZoom(view.zoom * 2, ...toImage(e)));
}

// ---------- scatter ----------
let axes;
function drawScatter() {
  const canvas = $("scatter");
  const [ctx, w, h] = prepare(canvas, Math.min(canvas.clientWidth, 400));
  const left = 44, bottom = h - 42, right = w - 8, top = 8;
  const low = Math.min(0, slide.range[0][g]), high = slide.range[1][g];
  axes = {
    x: (v) => left + ((v - low) / (high - low)) * (right - left),
    y: (v) => bottom - ((v - low) / (high - low)) * (bottom - top),
  };
  ctx.font = "14px " + getComputedStyle(document.body).fontFamily;
  ctx.fillStyle = MUTED;
  const gap = high - low > 4 ? 2 : high - low > 2 ? 1 : 0.5;
  for (let v = Math.ceil(low / gap) * gap; v <= high; v += gap) {
    ctx.strokeStyle = RULE;
    ctx.beginPath();
    ctx.moveTo(axes.x(v), top); ctx.lineTo(axes.x(v), bottom);
    ctx.moveTo(left, axes.y(v)); ctx.lineTo(right, axes.y(v));
    ctx.stroke();
    const label = String(+v.toFixed(1));
    ctx.textAlign = "center"; ctx.fillText(label, axes.x(v), bottom + 17);
    ctx.textAlign = "right"; ctx.fillText(label, left - 7, axes.y(v) + 5);
  }
  ctx.textAlign = "center";
  ctx.fillText("Measured (log1p counts)", (left + right) / 2, h - 6);
  ctx.save();
  ctx.translate(13, (top + bottom) / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Predicted", 0, 0);
  ctx.restore();
  ctx.globalAlpha = Math.max(0.12, Math.min(0.4, 1200 / slide.n));
  ctx.fillStyle = BLUE;
  for (let i = 0; i < slide.n; i++) {
    ctx.beginPath();
    ctx.arc(axes.x(values.measured[i]), axes.y(values.predicted[i]), 2, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
  ctx.strokeStyle = INK;
  ctx.beginPath();
  ctx.moveTo(axes.x(low), axes.y(low)); ctx.lineTo(axes.x(high), axes.y(high));
  ctx.stroke();
  ctx.save();
  ctx.translate(axes.x(low + (high - low) * 0.8), axes.y(low + (high - low) * 0.8));
  ctx.rotate(-Math.atan2(bottom - top, right - left));
  ctx.fillStyle = INK;
  ctx.fillText("exactly right", 0, -7);
  ctx.restore();
  keep(canvas);
}
function drawScatterCursor() {
  const ctx = restore($("scatter"));
  if (spot < 0) return;
  ctx.beginPath();
  ctx.arc(axes.x(values.measured[spot]), axes.y(values.predicted[spot]), 6, 0, 2 * Math.PI);
  ctx.fillStyle = PICK;
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = "#fff";
  ctx.stroke();
}
$("scatter").addEventListener("pointermove", (e) =>
  pick(nearest(slide.n, (i) =>
    (axes.x(values.measured[i]) - e.offsetX) ** 2 + (axes.y(values.predicted[i]) - e.offsetY) ** 2, 400)));
$("scatter").addEventListener("pointerleave", () => pick(-1));

// ---------- every gene, every patient ----------
const known = (list) => list.filter((v) => v !== null);
const least = Math.floor(Math.min(...ids.flatMap((id) =>
  known([...data.slides[id].pearson, ...data.slides[id].reference]))) * 5) / 5;
function drawStrip() {
  const host = $("strip"), w = host.clientWidth;
  const narrow = w < 560, left = narrow ? 12 : 130, row = narrow ? 92 : 78, h = row * ids.length + 44;
  const x = (r) => left + ((r - least) / (1 - least)) * (w - left - 14);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const add = (tag, attrs, text) => {
    const node = document.createElementNS(svg.namespaceURI, tag);
    Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
    if (text) node.textContent = text;
    svg.append(node);
  };
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Correlation of 50 genes in each of four patients. The table below lists the values.");
  for (let i = Math.round(least * 5); i <= 5; i++) {
    const v = i / 5;
    add("line", { x1: x(v), x2: x(v), y1: 0, y2: h - 40, stroke: i === 0 ? "#8a8a8a" : RULE });
    add("text", { x: x(v), y: h - 23, "text-anchor": "middle" }, v.toFixed(1));
  }
  add("text", { x: x((1 + least) / 2), y: h - 4, "text-anchor": "middle" }, "Correlation (r)");
  const dots = [];
  ids.forEach((id, k) => {
    const s = data.slides[id], y = row * (k + 0.5) + (narrow ? 10 : 0), current = id === slideId;
    const sorted = known(s.pearson).sort((a, b) => a - b), mid = sorted.length >> 1;
    const median = sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
    const name = { x: narrow ? left : 0, y: narrow ? y - 36 : y - 3, style: `fill:${INK};font-weight:${current ? 700 : 400}` };
    add("text", name, narrow ? `${id}, median ${r2(median)}` : id);
    if (!narrow) add("text", { x: 0, y: y + 15 }, `median ${r2(median)}`);
    add("line", { x1: x(median), x2: x(median), y1: y - 28, y2: y + 28, stroke: INK, "stroke-width": 1.5 });
    // Stack dots that would overlap, nearest free lane to the middle first.
    const ends = [], mine = [];
    for (const i of [...s.order].reverse()) {
      if (s.pearson[i] === null) continue;
      const cx = x(s.pearson[i]);
      let lane = 0;
      while (lane < 6 && cx - (ends[lane] ?? -99) < 8.5) lane++;
      ends[lane] = cx;
      const cy = y + (lane % 2 ? 1 : -1) * Math.ceil(lane / 2) * 8.5;
      mine.push({ id, gene: s.genes[i], r: s.pearson[i], cx, cy });
    }
    dots.push(...mine);
    for (const d of mine) {
      if (d.gene !== gene) add("circle", { cx: d.cx, cy: d.cy, r: 4, fill: BLUE, "fill-opacity": current ? 0.8 : 0.35 });
    }
    const reference = s.reference[s.genes.indexOf(gene)], me = mine.find((d) => d.gene === gene);
    if (reference !== null) add("circle", { cx: x(reference), cy: y, r: 6, fill: "none", stroke: ORANGE, "stroke-width": 2.5 });
    if (me) add("circle", { cx: me.cx, cy: me.cy, r: 7, fill: PICK, stroke: "#fff", "stroke-width": 2 });
  });
  host.replaceChildren(svg);
  const at = (e) => {
    const box = svg.getBoundingClientRect(), px = e.clientX - box.left, py = e.clientY - box.top;
    return dots[nearest(dots.length, (i) => (dots[i].cx - px) ** 2 + (dots[i].cy - py) ** 2, 400)];
  };
  const clear = () => $("tip")?.remove();
  svg.addEventListener("pointermove", (e) => {
    clear();
    const d = at(e);
    if (!d) return;
    const tip = el("div", `${r2(d.r)}  ${d.gene}, ${d.id}`, { id: "tip" });
    host.append(tip);
    tip.style.left = `${Math.max(0, Math.min(w - tip.offsetWidth, d.cx - tip.offsetWidth / 2))}px`;
    tip.style.top = `${d.cy - 42}px`;
  });
  svg.addEventListener("pointerleave", clear);
  svg.addEventListener("click", (e) => {
    const d = at(e);
    if (d) choose(d.id, d.gene);
  });
}

function drawTable() {
  const head = el("tr", "");
  head.append(...["Gene", ...ids, "Mean of four"].map((t) => el("th", t, { scope: "col" })));
  const rows = data.slides[ids[0]].genes.map((name) => {
    const r = ids.map((id) => data.slides[id].pearson[data.slides[id].genes.indexOf(name)]);
    return { name, r, mean: r.includes(null) ? null : r.reduce((a, b) => a + b) / r.length };
  });
  rows.sort((a, b) => (b.mean ?? -2) - (a.mean ?? -2));
  $("table").replaceChildren(head, ...rows.map(({ name, r, mean }) => {
    const tr = el("tr", "");
    tr.append(el("th", name, { scope: "row" }), ...[...r, mean].map((v) => el("td", r2(v))));
    return tr;
  }));
}

function drawAll() {
  drawMaps();
  drawScatter();
  drawStrip();
}

// ---------- controls ----------
$("slide").append(...ids.map((id) =>
  el("option", `${id} (${data.slides[id].n.toLocaleString("en")} spots)`, { value: id })));
$("slide").addEventListener("change", (e) => choose(e.target.value, gene));
$("gene").addEventListener("change", (e) => choose(slideId, e.target.value));
document.querySelectorAll("[data-rank]").forEach((b) => b.addEventListener("click", () => {
  const ranked = slide.order.filter((i) => slide.pearson[i] !== null);
  const at = { best: 0, middle: ranked.length >> 1, worst: ranked.length - 1 }[b.dataset.rank];
  choose(slideId, slide.genes[ranked[at]]);
}));
document.querySelectorAll("[data-zoom]").forEach((b) =>
  b.addEventListener("click", () => setZoom(view.zoom * Number(b.dataset.zoom))));
$("source").textContent =
  `Run ${data.run}, commit ${data.commit}. Data and tissue images from HEST-1k (Jaume et al., NeurIPS 2024), CC BY-NC-SA 4.0.`;
drawTable();
choose(...data.start);
// Redraw on a new width only: drawing changes the height, and width is 0 while hidden.
let drawnWidth = $("maps").clientWidth;
new ResizeObserver(() => {
  const width = $("maps").clientWidth;
  if (width === 0 || width === drawnWidth) return;
  drawnWidth = width;
  drawAll();
}).observe($("maps"));
