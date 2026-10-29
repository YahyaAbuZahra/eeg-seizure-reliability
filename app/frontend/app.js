// EEG reliability lab — front end (no build step, no framework).
// Every number shown is computed by the back end (src/eegrel/app/service.py).

import { HeadView } from "./head3d.js";
import { BIPOLAR_TEXT, CHAINS, CHANNELS, LETTERS, NUMBERS } from "./guide.js";

// Canvas colours come from the CSS theme tokens (light / dark), so charts and page always match.
const C = {};
function readColors() {
  const v = getComputedStyle(document.documentElement);
  const get = (n) => v.getPropertyValue(n).trim();
  Object.assign(C, {
    ink: get("--ink"), ink2: get("--ink-2"), ink3: get("--ink-3"), trace: get("--trace"), grid: get("--grid"),
    gridStrong: get("--grid-strong"), model: get("--model"), modelB: get("--model-b"), seizure: get("--seizure"),
    seizureEdge: get("--seizure-edge"), perturbed: get("--perturbed"), recordedUnder: get("--trace-under"),
  });
}
readColors();
const FONT = "'IBM Plex Sans', system-ui, sans-serif";
const BAND_SYMBOL = { delta: "δ", theta: "θ", alpha: "α", beta: "β", gamma: "γ" };
const CHAIN_SHORT = { left_temporal: "L temporal", left_parasagittal: "L parasagittal",
  right_parasagittal: "R parasagittal", right_temporal: "R temporal", midline: "Midline" };
const GUTTER = 96;             // left gutter of traces and timeline (time axes line up)

const S = {
  montage: null, runs: [], recordings: [], runA: null, runB: "", file: null,
  start: 0, page: 20, gain: 100, selected: new Set(), applied: { kind: "clean" },
  segClean: null, segPert: null, tlA: null, tlAPert: null, tlB: null, spectrum: null,
  cursor: null, explain: null, busy: 0, head: null, guideHead: null,
};

// ------------------------------------------------------------------ utilities
const $ = (id) => document.getElementById(id);
async function api(path, body) {
  const opt = body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  const r = await fetch(`/api/${path}`, opt);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { msg = (await r.json()).detail || msg; } catch { /* keep the status text */ }
    throw new Error(msg);
  }
  return r.json();
}
function hms(t) {
  t = Math.max(0, Math.round(t));
  const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t % 60;
  return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}
const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
function setStatus(text, error = false) {
  $("status").textContent = text || "";
  $("status").classList.toggle("error", error);
}
async function busy(label, fn) {
  S.busy += 1;
  for (const id of ["apply", "explain", "reset"]) if ($(id)) $(id).disabled = true;
  setStatus(label);
  try {
    const r = await fn();
    setStatus("");
    return r;
  } catch (e) { setStatus(e.message, true); throw e; } finally {
    S.busy -= 1;
    if (!S.busy) for (const id of ["apply", "explain", "reset"]) if ($(id)) $(id).disabled = false;
  }
}
function canvas2d(cv) {
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  }
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  g.font = `12px ${FONT}`;
  g.textBaseline = "middle";
  return { g, w, h };
}
const rec = () => S.recordings.find((r) => r.file === S.file);
const runInfo = (name) => S.runs.find((r) => r.name === name);
function conditionLabel(c) {
  if (!c || c.kind === "clean") return "recorded signal";
  const parts = { gaussian: "broadband noise", emg: "muscle noise", drop_region: "region removed",
    drop_channels: "channels removed", band_stop: "band removed", shuffle: "channels shuffled" };
  let s = parts[c.kind];
  if (c.snr_db !== undefined) s += ` at ${c.snr_db} dB`;
  if (c.continuous) s += ", continuous";
  if (c.region) s += `: ${c.region.replace("_", " ")}`;
  if (c.band) s += `: ${c.band}`;
  if (c.channels) s += `: ${c.channels.join(", ")}`;
  return s;
}

// ------------------------------------------------------------------ start
async function init() {
  [S.montage, S.runs, S.recordings] = await Promise.all([api("montage"), api("runs"), api("recordings")]);
  bindStatic();
  renderGuide();
  if (!S.runs.length) {
    setStatus("No finished models found in results/runs. Train one first (make train-all).", true);
    return;
  }
  for (const sel of [$("run-a"), $("run-b"), $("subj-run")]) for (const r of S.runs) sel.add(new Option(r.name, r.name));
  S.runA = (S.runs.find((r) => r.name === "cnn1d_bp0.5-45") || S.runs[0]).name;
  $("run-a").value = S.runA;
  $("subj-run").value = S.runA;
  for (const k of Object.keys(S.montage.regions)) $("region").add(new Option(CHAINS[k] || k, k));
  for (const [k, [lo, hi]] of Object.entries(S.montage.bands)) $("band").add(new Option(`${k} (${lo}–${hi} Hz)`, k));
  for (const s of [...new Set(S.recordings.map((r) => r.subject))].sort()) $("subject").add(new Option(s, s));

  S.head = new HeadView($("head"), { channels: S.montage.channels, pairs: S.montage.pairs, onToggle: toggleChannel });
  bindViewer();
  syncParams();
  const first = S.recordings.find((r) => r.seizures.length) || S.recordings[0];
  $("subject").value = first.subject;
  fillRecordings(first.subject, first.file);
  await selectRecording(first.file);
}

function bindStatic() {
  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".tabs button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
    for (const t of ["viewer", "results", "guide"]) $(`tab-${t}`).hidden = b.dataset.tab !== t;
    $("pickers").hidden = b.dataset.tab !== "viewer";
    if (b.dataset.tab === "results") renderResults();
    if (b.dataset.tab === "viewer") redrawAll();
    if (b.dataset.tab === "guide") ensureGuideHead();
  }));
  $("theme").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("eeglab-theme", next); } catch { /* private mode: theme just isn't remembered */ }
    readColors();
    redrawAll();
  });
  document.querySelectorAll(".help-btn").forEach((b) => b.addEventListener("click", () => {
    const p = b.closest(".pane, .card, .stage").querySelector(".help");
    p.hidden = !p.hidden;
    b.setAttribute("aria-expanded", String(!p.hidden));
  }));
}

function bindViewer() {
  $("run-a").addEventListener("change", async (e) => { S.runA = e.target.value; S.explain = null; renderExplain(); await reloadTimelines(); });
  $("run-b").addEventListener("change", async (e) => { S.runB = e.target.value; await reloadTimelines(); });
  $("subject").addEventListener("change", async (e) => { fillRecordings(e.target.value); await selectRecording($("recording").value); });
  $("recording").addEventListener("change", (e) => selectRecording(e.target.value));
  $("prev").addEventListener("click", () => goTo(S.start - S.page));
  $("next").addEventListener("click", () => goTo(S.start + S.page));
  $("start").addEventListener("change", (e) => goTo(Number(e.target.value)));
  $("page").addEventListener("change", (e) => { S.page = Number(e.target.value); goTo(S.start); });
  $("gain").addEventListener("change", (e) => { S.gain = Number(e.target.value); drawEEG(); });
  $("overlay").addEventListener("change", drawEEG);
  $("perturb").addEventListener("change", syncParams);
  $("apply").addEventListener("click", () => applyPerturbation(currentCondition()));
  $("reset").addEventListener("click", () => {
    document.querySelector('input[name="kind"][value="clean"]').checked = true;
    syncParams();
    applyPerturbation({ kind: "clean" });
  });
  $("explain-out").addEventListener("click", (e) => {
    if (e.target.closest("#explain")) explainWindow();
    if (e.target.closest("#more-channels")) { S.allChannels = !S.allChannels; renderExplain(); }
  });
  $("sel-clear").addEventListener("click", () => { S.selected.clear(); paintHead(); drawEEG(); loadSpectrum(); });
  $("subj-run").addEventListener("change", renderSubjectTable);
  document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => S.head.view(b.dataset.view)));
  $("eeg").addEventListener("click", (e) => {
    const r = e.target.getBoundingClientRect();
    const x = e.clientX - r.left;
    if (x < GUTTER) return;
    S.cursor = S.start + ((x - GUTTER) / (r.width - GUTTER)) * S.page;
    if (!S.explain) renderExplain();
    else $("cursor-text").textContent = cursorText();
    drawEEG();
  });
  $("timeline").addEventListener("click", (e) => {
    if (!S.tlA) return;
    const r = e.target.getBoundingClientRect();
    const x = e.clientX - r.left;
    if (x < GUTTER) return;
    goTo(((x - GUTTER) / (r.width - GUTTER - 12)) * rec().duration_s - S.page / 2);
  });
  window.addEventListener("keydown", (e) => {
    if (["INPUT", "SELECT"].includes(e.target.tagName) || $("tab-viewer").hidden) return;
    if (e.key === "ArrowRight") goTo(S.start + S.page);
    if (e.key === "ArrowLeft") goTo(S.start - S.page);
  });
  let t;
  const later = () => { clearTimeout(t); t = setTimeout(redrawAll, 80); };
  new ResizeObserver(later).observe(document.querySelector(".trace-area"));
  new ResizeObserver(later).observe(document.querySelector(".inspector"));
}

function fillRecordings(subject, keep) {
  const sel = $("recording");
  sel.innerHTML = "";
  for (const r of S.recordings.filter((x) => x.subject === subject)) {
    const n = r.seizures.length;
    sel.add(new Option(`${r.file} · ${(r.duration_s / 3600).toFixed(1)} h · ${n ? `${n} seizure${n > 1 ? "s" : ""}` : "no seizure"}`, r.file));
  }
  if (keep) sel.value = keep;
}

function currentCondition() {
  const kind = document.querySelector('input[name="kind"]:checked').value;
  const c = { kind };
  if (kind === "gaussian" || kind === "emg") c.snr_db = Number($("snr").value);
  if (kind === "emg" && $("continuous").checked) c.continuous = true;
  if (kind === "drop_region") c.region = $("region").value;
  if (kind === "band_stop") c.band = $("band").value;
  if (kind === "drop_channels") c.channels = [...S.selected];
  return c;
}
function syncParams() {
  const kind = document.querySelector('input[name="kind"]:checked').value;
  document.querySelectorAll(".params [data-for]").forEach((l) => { l.hidden = !l.dataset.for.split(" ").includes(kind); });
}
function toggleChannel(ch) {
  if (S.selected.has(ch)) S.selected.delete(ch); else S.selected.add(ch);
  paintHead();
  drawEEG();
  loadSpectrum();
}

// ------------------------------------------------------------------ loading
async function selectRecording(file) {
  S.file = file;
  S.explain = null;
  S.cursor = null;
  S.tlAPert = null;
  const r = rec();
  S.start = r.seizures.length ? Math.max(0, Math.floor(r.seizures[0][0] - S.page / 4)) : 0;
  renderExplain();
  await reloadTimelines();
}

async function reloadTimelines() {
  await busy("Loading predictions…", async () => {
    [S.tlA, S.tlB] = await Promise.all([
      api("timeline", { run: S.runA, file: S.file }),
      S.runB ? api("timeline", { run: S.runB, file: S.file }) : Promise.resolve(null),
    ]);
    S.tlAPert = S.applied.kind !== "clean"
      ? await api("timeline", { run: S.runA, file: S.file, condition: S.applied }) : null;
  });
  renderFacts();
  renderSummary();
  await loadPage();
}

async function applyPerturbation(c) {
  if (c.kind === "drop_channels" && !c.channels.length) {
    setStatus("Select the channels to remove on the head model first.", true);
    return;
  }
  S.applied = c;
  S.explain = null;
  renderExplain();
  if (c.kind === "clean") {
    S.tlAPert = null;
  } else {
    await busy(`Re-scoring ${hms(rec().duration_s)} of signal with ${S.runA}…`, async () => {
      S.tlAPert = await api("timeline", { run: S.runA, file: S.file, condition: c });
    });
  }
  paintHead();
  renderSummary();
  await loadPage();
}

function goTo(t) {
  const dur = rec().duration_s;
  S.start = Math.max(0, Math.min(Math.floor(t), Math.max(0, Math.floor(dur - S.page))));
  loadPage();
}

let pageToken = 0;
async function loadPage() {
  const token = ++pageToken;
  $("start").value = S.start;
  const body = { file: S.file, start_s: S.start, dur_s: S.page };
  try {
    const [clean, pert] = await Promise.all([
      api("segment", body),
      S.applied.kind !== "clean" ? api("segment", { ...body, condition: S.applied }) : Promise.resolve(null),
    ]);
    if (token !== pageToken) return;
    S.segClean = clean;
    S.segPert = pert;
  } catch (e) { setStatus(e.message, true); return; }
  drawEEG();
  drawTimeline();
  paintHead();
  if ($("cursor-text")) $("cursor-text").textContent = cursorText();
  loadSpectrum();
}

async function loadSpectrum() {
  try {
    S.spectrum = await api("spectrum", {
      file: S.file, start_s: S.start, dur_s: S.page, condition: S.applied,
      channels: S.selected.size ? [...S.selected] : null,
    });
  } catch (e) { setStatus(e.message, true); return; }
  drawSpectrum();
}

async function explainWindow() {
  const t = S.cursor ?? S.start;
  await busy("Computing Integrated Gradients…", async () => {
    S.explain = await api("explain", { run: S.runA, file: S.file, start_s: t, condition: S.applied });
  });
  drawEEG();
  paintHead();
  renderExplain();
}

function redrawAll() { drawEEG(); drawTimeline(); drawSpectrum(); if (S.head) S.head.resize(); }

// ------------------------------------------------------------------ context facts + summary table
function renderFacts() {
  const r = rec(), tl = S.tlA;
  const items = [
    ["Duration", hms(r.duration_s)],
    ["Annotated seizures", r.seizures.length],
    ["Scored by", tl ? `fold ${tl.fold} model (never saw ${tl.subject})` : "–"],
    ["Threshold", tl ? fmt(tl.threshold, 2) : "–"],
  ];
  $("facts").innerHTML = items.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("");
}

function renderSummary() {
  const rows = [];
  const add = (tl, model, signal, colour, faded = false) => {
    if (!tl) return;
    const s = tl.summary;
    rows.push(`<div class="outcome">
      <span class="key" style="background:${colour};opacity:${faded ? 0.4 : 1}"></span>
      <div>
        <div class="who"><b>${esc(model)}</b><span>${tl.source === "live inference" ? "re-scored now" : "saved test result"}</span></div>
        <div class="sig">${esc(signal)}</div>
        <div class="nums">
          <div><b>${s.detected}<small> / ${s.seizures}</small></b><span>seizures detected</span></div>
          <div><b>${s.false_alarms}</b><span>false alarms (${fmt(s.fp_per_hour, 2)} / h)</span></div>
          <div><b>${fmt(tl.threshold, 2)}</b><span>threshold</span></div>
        </div>
      </div>
    </div>`);
  };
  add(S.tlA, S.runA, "recorded signal", C.model, !!S.tlAPert);
  add(S.tlAPert, S.runA, conditionLabel(S.applied), C.perturbed);
  add(S.tlB, S.runB, "recorded signal", C.modelB);
  $("summary").innerHTML = rows.join("");
}

// ------------------------------------------------------------------ EEG traces
function rowLayout(channels, top, height) {
  // rows grouped by chain, with a gap between chains
  const chainOf = (ch) => CHANNELS[ch]?.[0] || "other";
  const groups = [];
  channels.forEach((ch, i) => {
    const c = chainOf(ch);
    if (!groups.length || groups[groups.length - 1].chain !== c) groups.push({ chain: c, idx: [] });
    groups[groups.length - 1].idx.push(i);
  });
  const gap = 10;
  const rowH = (height - gap * (groups.length - 1)) / channels.length;
  const y = new Array(channels.length);
  let cur = top;
  for (const g of groups) {
    g.top = cur;
    for (const i of g.idx) { y[i] = cur + rowH / 2; cur += rowH; }
    g.bottom = cur;
    cur += gap;
  }
  return { y, rowH, groups };
}

function drawEEG() {
  const seg = S.segClean;
  if (!seg) return;
  const { g, w, h } = canvas2d($("eeg"));
  const top = 10, axisH = 22;
  const plotW = w - GUTTER - 4;
  const { y, rowH, groups } = rowLayout(seg.channels, top, h - top - axisH);
  const bottom = groups[groups.length - 1].bottom;
  const tx = (t) => GUTTER + ((t - S.start) / S.page) * plotW;
  const inPage = (a, b) => b >= S.start && a <= S.start + S.page;
  const clipX = (t) => Math.max(GUTTER, Math.min(GUTTER + plotW, tx(t)));

  // annotated seizures
  g.fillStyle = C.seizure;
  for (const [a, b] of seg.seizures) if (inPage(a, b)) g.fillRect(clipX(a), top, clipX(b) - clipX(a), bottom - top);
  // detections (bar along the top)
  const det = (S.tlAPert || S.tlA)?.detections || [];
  g.fillStyle = S.tlAPert ? C.perturbed : C.model;
  for (const [a, b] of det) if (inPage(a, b)) g.fillRect(clipX(a), 0, clipX(b) - clipX(a), 5);

  // attribution shading
  const ex = S.explain;
  if (ex && ex.file === S.file) {
    const bins = ex.profile[0].length, bw = ex.window_s / bins;
    ex.channels.forEach((ch, i) => ex.profile[i].forEach((v, k) => {
      const a = ex.start_s + k * bw;
      if (!inPage(a, a + bw)) return;
      g.globalAlpha = 0.45 * v;
      g.fillStyle = C.model;
      g.fillRect(clipX(a), y[i] - rowH / 2, clipX(a + bw) - clipX(a) + 0.5, rowH);
      g.globalAlpha = 1;
    }));
  }

  // time grid
  g.textAlign = "center";
  const labelEvery = S.page > 20 ? 5 : 2;
  for (let s = Math.ceil(S.start); s <= S.start + S.page; s++) {
    const x = Math.round(tx(s)) + 0.5;
    g.strokeStyle = s % 5 === 0 ? C.gridStrong : C.grid;
    for (const gr of groups) { g.beginPath(); g.moveTo(x, gr.top); g.lineTo(x, gr.bottom); g.stroke(); }
    if (s % labelEvery === 0) { g.fillStyle = C.ink2; g.fillText(hms(s), x, bottom + axisH / 2 + 2); }
  }

  // chain labels + brackets in the gutter
  g.textAlign = "left";
  for (const gr of groups) {
    g.strokeStyle = C.gridStrong;
    g.beginPath(); g.moveTo(6.5, gr.top + 2); g.lineTo(6.5, gr.bottom - 2); g.stroke();
    g.save();
    g.translate(16, (gr.top + gr.bottom) / 2);
    g.rotate(-Math.PI / 2);
    g.textAlign = "center";
    g.fillStyle = C.ink3;
    g.font = `10px ${FONT}`;
    g.fillText(gr.idx.length > 2 ? CHAIN_SHORT[gr.chain] || "" : "Mid", 0, 0);
    g.restore();
  }

  // channel labels + traces
  const dropped = droppedChannels();
  const showRecorded = $("overlay").checked && S.segPert;
  seg.channels.forEach((ch, i) => {
    const y0 = y[i];
    const sel = S.selected.has(ch);
    g.textAlign = "right";
    g.font = `${sel ? 600 : 400} 12px ${FONT}`;
    g.fillStyle = dropped.has(ch) ? C.perturbed : sel ? C.ink : C.ink2;
    g.fillText(ch, GUTTER - 10, y0);
    const trace = (data, sf, colour) => {
      g.strokeStyle = colour; g.lineWidth = 1; g.beginPath();
      const lo = y0 - rowH * 1.2, hi = y0 + rowH * 1.2;
      for (let k = 0; k < data.length; k++) {
        const x = tx(seg.start_s + k / sf);
        const yy = Math.max(lo, Math.min(hi, y0 - (data[k] / S.gain) * rowH));
        if (k === 0) g.moveTo(x, yy); else g.lineTo(x, yy);
      }
      g.stroke();
    };
    g.save();
    g.beginPath(); g.rect(GUTTER, top, plotW, bottom - top); g.clip();
    if (S.segPert) {
      if (showRecorded) trace(seg.uv[i], seg.sfreq, C.recordedUnder);
      trace(S.segPert.uv[i], S.segPert.sfreq, C.trace);
    } else {
      trace(seg.uv[i], seg.sfreq, C.trace);
    }
    g.restore();
  });
  g.font = `12px ${FONT}`;

  // cursor and the window it defines
  if (S.cursor !== null && inPage(S.cursor, S.cursor)) {
    const win = runInfo(S.runA)?.window_s || 4;
    g.globalAlpha = 0.1;
    g.fillStyle = C.model;
    g.fillRect(tx(S.cursor), top, Math.min(tx(S.cursor + win), GUTTER + plotW) - tx(S.cursor), bottom - top);
    g.globalAlpha = 1;
    g.strokeStyle = C.model; g.setLineDash([4, 3]);
    g.beginPath(); g.moveTo(tx(S.cursor) + 0.5, top); g.lineTo(tx(S.cursor) + 0.5, bottom); g.stroke();
    g.setLineDash([]);
  }

  $("clock").textContent = `${hms(S.start)} – ${hms(S.start + S.page)} of ${hms(rec().duration_s)}`;
  $("pert-badge").hidden = !S.segPert;
  $("pert-badge").textContent = S.segPert ? `Perturbed: ${conditionLabel(S.applied)}` : "";
  const leg = [`<span>1 row = ${S.gain} µV · grid 1 s</span>`,
    `<span><i style="background:${C.seizure};outline:1px solid ${C.seizureEdge}"></i>annotated seizure</span>`,
    `<span><i style="background:${S.tlAPert ? C.perturbed : C.model};height:4px"></i>detection</span>`];
  if (S.segPert) {
    leg.push(`<span><i style="background:${C.trace};height:2px"></i>${esc(conditionLabel(S.applied))} (what the model sees)</span>`);
    if (showRecorded) leg.push(`<span><i style="background:${C.recordedUnder};height:2px"></i>recorded signal</span>`);
  }
  if (ex) leg.push(`<span><i style="background:${C.model};opacity:0.45"></i>evidence used by the model</span>`);
  leg.push('<span><i class="k-dash"></i>threshold (probability strip)</span>', '<span><i class="k-page"></i>current page</span>');
  $("eeg-legend").innerHTML = leg.join("");
}

function droppedChannels() {
  const c = S.applied;
  if (c.kind === "drop_region") return new Set(S.montage.regions[c.region]);
  if (c.kind === "drop_channels") return new Set(c.channels);
  return new Set();
}

// ------------------------------------------------------------------ probability timeline
function drawTimeline() {
  const tl = S.tlA;
  if (!tl) return;
  // one panel per model (stacked, same time axis) — easier to compare than overlaid curves
  const dual = !!S.tlB;
  $("timeline").parentElement.classList.toggle("dual", dual);
  const { g, w, h } = canvas2d($("timeline"));
  const right = 12, bottom = 22, head = 16, gap = 10;
  const dur = rec().duration_s;
  const pw = w - GUTTER - right;
  const tx = (t) => GUTTER + (t / dur) * pw;
  const panels = dual ? 2 : 1;
  const ph = (h - bottom - panels * head - (panels - 1) * gap) / panels;

  // per-pixel maximum: a readable envelope of ~3600 one-second scores on a few hundred pixels
  const envelope = (t) => {
    const n = Math.max(1, Math.round(pw));
    const m = new Float32Array(n).fill(-1);
    t.starts_s.forEach((s, k) => {
      const i = Math.min(n - 1, Math.max(0, Math.floor(((s + t.window_s / 2) / dur) * n)));
      if (t.probs[k] > m[i]) m[i] = t.probs[k];
    });
    for (let i = 1; i < n; i++) if (m[i] < 0) m[i] = m[i - 1];
    return m;
  };

  const panel = (t, top, colour, label, under) => {
    const py = (p) => top + (1 - p) * ph;
    g.fillStyle = C.seizure;
    for (const [a, b] of t.seizures) g.fillRect(tx(a), top, Math.max(2, tx(b) - tx(a)), ph);
    g.strokeStyle = C.gridStrong; g.strokeRect(GUTTER + 0.5, top + 0.5, pw, ph);
    g.fillStyle = C.ink2; g.textAlign = "right";
    for (const p of [0, 1]) g.fillText(p.toFixed(1), GUTTER - 8, py(p));
    // label: model name + its result on this recording
    const s = t.summary;
    g.textAlign = "left"; g.fillStyle = colour; g.fillRect(GUTTER, top - head + 4, 10, 8);
    g.fillStyle = C.ink; g.font = `600 12px ${FONT}`;
    g.fillText(label, GUTTER + 16, top - head / 2);
    const lw = g.measureText(label).width;
    g.font = `12px ${FONT}`; g.fillStyle = C.ink2;
    g.fillText(`${s.detected}/${s.seizures} seizures · ${s.false_alarms} false alarms · threshold ${fmt(t.threshold, 2)}`,
               GUTTER + 28 + lw, top - head / 2);
    const curve = (tt, col, alpha) => {
      const m = envelope(tt);
      g.globalAlpha = alpha * 0.25; g.fillStyle = col; g.beginPath(); g.moveTo(GUTTER, py(0));
      m.forEach((v, i) => g.lineTo(GUTTER + i, py(v)));
      g.lineTo(GUTTER + m.length, py(0)); g.closePath(); g.fill();
      g.globalAlpha = alpha; g.strokeStyle = col; g.lineWidth = 1.2; g.beginPath();
      m.forEach((v, i) => (i ? g.lineTo(GUTTER + i, py(v)) : g.moveTo(GUTTER, py(v))));
      g.stroke(); g.globalAlpha = 1; g.lineWidth = 1;
    };
    if (under) curve(under, colour, 0.35);
    curve(t, under ? C.perturbed : colour, 1);
    g.strokeStyle = C.ink2; g.setLineDash([5, 4]); g.beginPath();
    g.moveTo(GUTTER, py(t.threshold) + 0.5); g.lineTo(GUTTER + pw, py(t.threshold) + 0.5); g.stroke(); g.setLineDash([]);
    g.fillStyle = under ? C.perturbed : colour;
    for (const [a, b] of t.detections) g.fillRect(tx(a), top + 1, Math.max(2, tx(b) - tx(a)), 4);
    g.strokeStyle = C.ink; g.lineWidth = 1.5;
    g.strokeRect(tx(S.start), top - 1, Math.max(3, tx(S.start + S.page) - tx(S.start)), ph + 2);
    g.lineWidth = 1;
  };

  let top = head;
  if (S.tlAPert) panel(S.tlAPert, top, C.model, `${S.runA} — ${conditionLabel(S.applied)}`, tl);
  else panel(tl, top, C.model, S.runA);
  if (dual) panel(S.tlB, head * 2 + ph + gap, C.modelB, S.runB);

  g.fillStyle = C.ink2;
  const step = [300, 600, 1200, 1800, 3600].find((x) => dur / x <= 8) || 7200;
  for (let x = 0; x <= dur; x += step) {
    g.textAlign = x === 0 ? "left" : tx(x) > w - 40 ? "right" : "center";
    g.fillText(hms(x), tx(x), h - bottom / 2 + 3);
  }
}

// ------------------------------------------------------------------ spectrum
function drawSpectrum() {
  const sp = S.spectrum;
  if (!sp) return;
  const { g, w, h } = canvas2d($("spectrum"));
  const left = 54, right = 10, top = 20, bottom = 34, fMax = 45;
  const idx = sp.freqs.map((f, i) => [f, i]).filter(([f]) => f >= 0.5 && f <= fMax).map(([, i]) => i);
  const showP = S.applied.kind !== "clean";
  const vals = idx.flatMap((i) => (showP ? [sp.clean[i], sp.perturbed[i]] : [sp.clean[i]]));
  const yMax = Math.ceil(Math.max(...vals)), yMin = Math.max(Math.floor(Math.min(...vals)), yMax - 6);
  const pw = w - left - right, ph = h - top - bottom;
  const fx = (f) => left + (f / fMax) * pw;
  const vy = (v) => top + (1 - (Math.max(v, yMin) - yMin) / (yMax - yMin || 1)) * ph;

  g.strokeStyle = C.gridStrong; g.strokeRect(left + 0.5, top + 0.5, pw, ph);
  g.textAlign = "center"; g.fillStyle = C.ink2;
  for (const [name, [lo, hi]] of Object.entries(sp.bands)) {
    if (lo > 0.5) { g.strokeStyle = C.grid; g.beginPath(); g.moveTo(fx(lo) + 0.5, top); g.lineTo(fx(lo) + 0.5, top + ph); g.stroke(); }
    g.fillText(BAND_SYMBOL[name] || name, fx((lo + Math.min(hi, fMax)) / 2), top - 9);
  }
  for (const f of [0, 10, 20, 30, 40]) g.fillText(String(f), fx(f), top + ph + 11);
  g.fillStyle = C.ink3; g.fillText("frequency (Hz)", left + pw / 2, h - 8);
  g.textAlign = "right"; g.fillStyle = C.ink2;
  for (let v = yMin; v <= yMax; v++) g.fillText(String(v), left - 8, vy(v));
  g.save(); g.translate(14, top + ph / 2); g.rotate(-Math.PI / 2); g.textAlign = "center";
  g.fillStyle = C.ink3; g.fillText("log10 µV²/Hz", 0, 0); g.restore();
  const line = (arr, colour) => {
    g.strokeStyle = colour; g.lineWidth = 1.4; g.beginPath();
    idx.forEach((i, k) => { const x = fx(sp.freqs[i]), yy = vy(arr[i]); if (k === 0) g.moveTo(x, yy); else g.lineTo(x, yy); });
    g.stroke(); g.lineWidth = 1;
  };
  line(sp.clean, C.ink);
  if (showP) line(sp.perturbed, C.perturbed);
  const chans = sp.channels.length === S.montage.channels.length ? "all 18 channels" : sp.channels.join(", ");
  $("spectrum-text").textContent = `Mean over ${chans}.` + (showP ? ` Black: recorded. Red: ${conditionLabel(S.applied)}.` : "");
}

// ------------------------------------------------------------------ head model
function paintHead() {
  if (!S.head) return;
  const imp = S.explain && S.explain.file === S.file
    ? Object.fromEntries(S.explain.channels.map((c, i) => [c, S.explain.importance[i]])) : null;
  S.head.setState({ selected: new Set(S.selected), dropped: droppedChannels(), importance: imp });
  $("selection-text").textContent = S.selected.size
    ? `Selected: ${[...S.selected].join(", ")}`
    : "No channel selected — the spectrum uses all channels.";
}

// ------------------------------------------------------------------ explanation
function cursorText() {
  const win = runInfo(S.runA)?.window_s || 4;
  return S.cursor === null
    ? `No cursor placed: the ${win} s window at the start of the page (${hms(S.start)}) will be used.`
    : `Cursor at ${hms(S.cursor)}: the ${win} s window starting there will be explained.`;
}

function barRows(entries, max, label = (k) => k) {
  return entries.map(([k, v]) => `<span>${esc(label(k))}</span><span class="track"><span class="b" style="width:${(100 * v / (max || 1)).toFixed(1)}%"></span></span><span class="n">${(100 * v).toFixed(0)} %</span>`).join("");
}

function renderExplain() {
  const ex = S.explain;
  if (!ex) {
    $("explain-out").innerHTML = `<div class="empty-state">
      <ol class="steps">
        <li>Click the signal traces above to choose the moment you want to understand.</li>
        <li>Press the button. The model looks at the window starting there and reports which channels,
          chains and frequency bands its output depends on.</li>
      </ol>
      <div class="actions"><button id="explain" class="primary">Explain window at cursor</button></div>
      <p class="muted small" id="cursor-text">${cursorText()}</p></div>`;
    return;
  }
  const order = ex.channels.map((c, i) => [c, ex.importance[i]]).sort((a, b) => b[1] - a[1]);
  const shown = S.allChannels ? order : order.slice(0, 6);
  const chains = Object.entries(ex.regions).sort((a, b) => b[1] - a[1]);
  const bands = ex.spectral ? Object.entries(ex.spectral) : [];
  const ok = ex.completeness_error < 0.1;
  $("explain-out").innerHTML = `
    <div class="ex-head">
      <div class="num"><b>${fmt(ex.prob, 2)}</b><span>model output (probability)</span></div>
      <div class="num"><b>${hms(ex.target_start_s ?? ex.start_s)}</b><span>${ex.target_s && ex.target_s < ex.window_s ? `${ex.target_s} s target · ${fmt(ex.window_s, 0)} s seen` : `${ex.window_s} s window`} · ${esc(conditionLabel(S.applied))}</span></div>
      <div class="num"><b class="${ok ? "" : "warn"}">${fmt(ex.completeness_error, 3)}</b><span>check (near 0 = reliable)</span></div>
    </div>
    <div class="ex-grid">
      <div><h4>By chain</h4><div class="bars">${barRows(chains, chains[0][1], (k) => CHAINS[k] || k)}</div></div>
      <div><h4>By frequency band</h4><div class="bars">${barRows(bands, Math.max(...bands.map((b) => b[1])), (k) => `${BAND_SYMBOL[k]} ${k}`)}</div></div>
    </div>
    <h4>By channel ${S.allChannels ? "(all 18)" : "(top 6)"}</h4>
    <div class="bars">${barRows(shown, order[0][1])}</div>
    <div class="actions">
      <button id="more-channels" class="link">${S.allChannels ? "Show top 6" : "Show all 18 channels"}</button>
      <button id="explain" class="link">Explain again at cursor</button>
    </div>
    <p class="muted small" id="cursor-text">${cursorText()}</p>`;
}

// ------------------------------------------------------------------ results tab
let resultsCache = null;
async function renderResults() {
  try { resultsCache = await api("results"); } catch (e) { $("runs-table").textContent = e.message; return; }
  const R = resultsCache;
  $("runs-table").innerHTML = `<table><thead><tr><th>Model</th><th>Architecture</th><th>Window</th><th>Augmented</th>
    <th>Seizures detected</th><th>Sensitivity</th><th>False alarms / h</th><th>Event F1</th><th>AUROC</th><th>AUPRC</th>
    <th>Threshold per fold</th></tr></thead><tbody>${R.runs.map((r) => `<tr><td>${esc(r.name)}</td><td>${r.model}</td>
    <td>${r.window_s} s${r.context_s ? ` (sees ${r.context_s} s)` : ""}</td><td>${r.augment ? "yes" : "no"}</td><td>${r.seizures_detected} / ${r.n_seizures}</td>
    <td>${fmt(r.subject_mean.sensitivity, 2)}</td><td>${fmt(r.subject_mean.fp_per_hour, 2)}</td>
    <td>${fmt(r.subject_mean.event_f1, 2)}</td><td>${fmt(r.subject_mean.window_auroc, 3)}</td>
    <td>${fmt(r.subject_mean.window_auprc, 3)}</td>
    <td>${Object.values(r.thresholds).map((t) => t.toFixed(2)).join("  ")}</td></tr>`).join("")}</tbody></table>`;

  const names = Object.keys(R.stress);
  if (!names.length) {
    $("stress-table").innerHTML = '<p class="muted small">No stress tests yet. Run: make stress-all CONFIG=…</p>';
  } else {
    const conds = [...new Set(names.flatMap((n) => R.stress[n].map((r) => r.condition)))].filter((c) => c !== "clean");
    const sign = (v, d) => `${v > 0 ? "+" : ""}${v.toFixed(d)}`;
    $("stress-table").innerHTML = `<table><thead><tr><th rowspan="2">Condition</th>${names.map((n) => `<th colspan="2">${esc(n)}</th>`).join("")}</tr>
      <tr>${names.map(() => "<th>Δ AUROC</th><th>Δ false alarms / h</th>").join("")}</tr></thead>
      <tbody>${conds.map((c) => `<tr><td>${esc(c)}</td>${names.map((n) => {
        const r = R.stress[n].find((x) => x.condition === c);
        return r ? `<td class="${r.delta_auroc < -0.02 ? "neg" : ""}">${sign(r.delta_auroc, 3)}</td><td>${sign(r.delta_fp_per_hour, 2)}</td>` : "<td>–</td><td>–</td>";
      }).join("")}</tr>`).join("")}</tbody></table>`;
  }
  renderSubjectTable();
}
function renderSubjectTable() {
  if (!resultsCache) return;
  const run = $("subj-run").value;
  const rows = resultsCache.per_subject[run] || [];
  const lat = Object.fromEntries((resultsCache.laterality[run] || []).map((r) => [r.subject, r]));
  $("subject-table").innerHTML = `<table><thead><tr><th>Subject</th><th>Fold</th><th>Seizures</th><th>Detected</th>
    <th>False alarms / h</th><th>Event F1</th><th>Latency (s)</th><th>AUROC</th><th>AUPRC</th><th>Left–right evidence</th></tr></thead>
    <tbody>${rows.map((r) => `<tr><td>${r.subject}</td><td>${r.fold}</td><td>${r.n_seizures}</td><td>${r.detected}</td>
      <td>${fmt(r.fp_per_hour, 2)}</td><td>${fmt(r.event_f1, 2)}</td><td>${fmt(r.median_latency_s, 0)}</td>
      <td>${fmt(r.window_auroc, 3)}</td><td>${fmt(r.window_auprc, 3)}</td>
      <td>${lat[r.subject] ? `${lat[r.subject].laterality_index > 0 ? "+" : ""}${lat[r.subject].laterality_index.toFixed(2)}` : "–"}</td></tr>`).join("")}
    </tbody></table>`;
}

// ------------------------------------------------------------------ channel guide tab
function renderGuide() {
  $("letters").innerHTML = `<thead><tr><th>Letter</th><th>Region</th><th>What lies underneath</th></tr></thead>
    <tbody>${LETTERS.map(([a, b, c]) => `<tr><td>${a}</td><td>${b}</td><td>${c}</td></tr>`).join("")}</tbody>`;
  $("numbers").innerHTML = `<thead><tr><th>Number</th><th>Meaning</th></tr></thead>
    <tbody>${NUMBERS.map(([a, b]) => `<tr><td>${a}</td><td>${b}</td></tr>`).join("")}</tbody>`;
  $("bipolar").textContent = BIPOLAR_TEXT;
  const chans = S.montage.channels;
  $("channel-table").innerHTML = `<thead><tr><th>Channel</th><th>Chain</th><th>From → to</th><th>What it typically shows</th></tr></thead>
    <tbody>${chans.map((ch) => {
      const [chain, span, note] = CHANNELS[ch] || ["", "", ""];
      return `<tr data-ch="${ch}"><td>${ch}</td><td>${CHAINS[chain] || ""}</td><td>${span}</td><td>${note}</td></tr>`;
    }).join("")}</tbody>`;
  $("channel-table").querySelectorAll("tbody tr").forEach((tr) => {
    tr.addEventListener("mouseenter", () => S.guideHead?.setState({ highlight: tr.dataset.ch }));
    tr.addEventListener("mouseleave", () => S.guideHead?.setState({ highlight: null }));
  });
}
function ensureGuideHead() {
  if (!S.guideHead) {
    S.guideHead = new HeadView($("guide-head"), { channels: S.montage.channels, pairs: S.montage.pairs });
  } else {
    S.guideHead.resize();
  }
}

init().catch((e) => setStatus(`Could not start: ${e.message}`, true));
