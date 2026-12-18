// The browser version of Squirrel Scanner uses the desktop app's own screens (app/static/app.js).
// This file stands in for the app's local server: it answers the same requests, but everything
// happens here in the browser. Files are never uploaded anywhere.

import { Detector, readModelInfo, scanVideo, scanPhoto, fileStatus, friendly, LEVELS } from "./scanner.js";

const ORT_DIST = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const MODE_NAME = { quick: "Quick check", all: "Find every sighting", track: "Find and track" };

let det = null, modelError = null, modelFile = "model.onnx";
let picked = [];                        // File objects chosen for the next scan
const scans = [];                       // newest last: { id, camera, started, res, job }
const last = { mode: "track", level: "balanced" };

async function loadModel() {
  try {
    let checks = [];
    try { const j = await (await fetch("model.json")).json(); modelFile = j.file || modelFile; checks = j.checks || []; }
    catch { /* name unknown */ }
    const r = await fetch("model.onnx");
    if (!r.ok) throw new Error("model file missing");
    const buf = await r.arrayBuffer();
    if (window.TEST_INFER) {
      det = new Detector(readModelInfo(buf), window.TEST_INFER); det.info.backend = "test";
      det.info.check = await det.selfCheck(checks); return;
    }
    if (!window.ort) throw new Error("couldn't load ONNX Runtime");
    window.ort.env.wasm.wasmPaths = ORT_DIST;
    det = await Detector.load(buf, window.ort, checks);
  } catch (e) { modelError = e.message; }
}

const json = (data, status = 200) => ({ status, data });
const now = () => new Date().toISOString().slice(0, 19);
const timeOfDay = () => new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
const isPhoto = (f) => /^image\//.test(f.type) || /\.(jpe?g|png)$/i.test(f.name);
const target = () => { const n = Object.values(det.names); return n.includes("red") ? "red" : n[0]; };

function model() {
  if (modelError) return { file: modelFile, error: modelError };
  if (!det) return null;
  const names = Object.values(det.names);
  return { path: modelFile, file: modelFile, names, classes: names.map(friendly), date: det.info.date, target: target(),
           engine: det.info.backend === "webgpu" ? "the graphics card" : "the processor", check: det.info.check };
}

function reviewCount() {
  let n = 0;
  for (const s of scans) for (const f of s.res.files) for (const x of f.sightings) if (!x.confident && x.review == null) n++;
  return n;
}

function state() {
  const running = scans.filter((s) => s.job.status === "running" || s.job.status === "paused").map((s) => ({ id: s.id }))[0] || null;
  return {
    web: true, browser: true, model: model(), extra_model: null, models: [], last: { ...last },
    scans: [...scans].reverse().map((s) => ({ id: s.id, camera: s.camera, started: s.started })),
    running, review_count: reviewCount(), cameras: {}, cameras_seen: [],
  };
}

function summary(res) {
  const t = res.target, files = res.files;
  const n = (st) => files.filter((f) => f.final === st).length;
  const other = {};
  for (const f of files) if (![t, "check", "empty", "error"].includes(f.final)) other[friendly(f.final)] = (other[friendly(f.final)] || 0) + 1;
  const sightings = {};
  for (const f of files) for (const x of f.sightings)
    if (x.review === "yes" || (x.confident && x.review !== "no")) sightings[friendly(x.name)] = (sightings[friendly(x.name)] || 0) + 1;
  const seen = files.filter((f) => f.final === t && f.datetime).map((f) => f.datetime).sort();
  const took = res.finished ? (new Date(res.finished) - new Date(res.started)) / 1000 : null;
  return { target_name: friendly(t), files: files.length, with_target: n(t), check: n("check"), empty: n("empty"), errors: n("error"),
    other, sightings, first_seen: seen[0] || null, last_seen: seen[seen.length - 1] || null,
    took_text: took == null ? null : took < 60 ? `${Math.round(took)} s` : `${Math.floor(took / 60)} min ${String(Math.round(took % 60)).padStart(2, "0")} s`,
    per_file_seconds: took && files.length ? +(took / files.length).toFixed(1) : null };
}

function results(s) {
  const res = s.res;
  for (const f of res.files) f.final = fileStatus(f, res.target);
  return { ...res, summary: summary(res), cameras: [s.camera], cameras_missing: [] };
}

async function runScan(s, files) {
  const job = s.job, res = s.res, opts = { ...res.settings, target: res.target, camera: s.camera };
  const started = Date.now();
  const feed = (kind, text, sub = "") => job.feed.unshift({ kind, text, sub, time: timeOfDay() });
  const nv = files.filter((f) => !isPhoto(f)).length, np = files.length - nv;
  feed("info", `Checking ${nv} video${nv === 1 ? "" : "s"} and ${np} photo${np === 1 ? "" : "s"}`, `Looking for ${friendly(res.target).toLowerCase()}s`);
  for (const [i, f] of files.entries()) {
    while (job.status === "paused") await new Promise((r) => setTimeout(r, 300));
    if (job.status === "cancelled") break;
    job.current = f.name;
    const t0 = Date.now();
    const item = isPhoto(f) ? await scanPhoto(f, det, opts)
      : await scanVideo(f, det, opts, (frac) => { job.progress = i + frac; }, () => job.status === "cancelled");
    if (!item) break;
    item.scan_seconds = (Date.now() - t0) / 1000;
    res.files.push(item);
    job.done = i + 1; job.progress = i + 1;
    const st = fileStatus(item, res.target);
    job.counts[st] = (job.counts[st] || 0) + 1;
    const bestT = item.sightings.filter((x) => x.name === st).sort((a, b) => b.best_conf - a.best_conf)[0];
    if (st === res.target) feed("found", `${friendly(st)} found in ${f.name}`, `${item.kind === "video" ? `seen at ${Math.floor(bestT.start / 60)}:${String(Math.round(bestT.start % 60)).padStart(2, "0")} · ` : ""}${Math.round(bestT.best_conf * 100)}% sure${item.night ? " · night" : ""}`);
    else if (st === "check" && item.sightings.every((y) => y.confident || y.note === "too close to the lens"))
      feed("check", `Something against the lens in ${f.name}`, "Probably a hand or clothing while the camera was set up: added to your review queue");
    else if (st === "check") { const x = item.sightings.find((y) => !y.confident); feed("check", `Possible ${friendly(res.target).toLowerCase()} in ${f.name}`, `Only ${Math.round(x.best_conf * 100)}% sure${x.note ? ` (${x.note})` : ""}: added to your review queue`); }
    else if (st === "error") feed("warn", `Couldn't open ${f.name}`, item.error);
    else if (st !== "empty") feed("other", `${friendly(st)} in ${f.name}`);
    else feed("empty", `Nothing found in ${f.name}`, "Probably wind, light or moving branches");
    const per = (Date.now() - started) / 1000 / job.done;
    job.seconds_left = per * (files.length - job.done);
    job.log.push(`${now()} INFO file=${f.name} seconds=${item.scan_seconds.toFixed(1)} result=${st}`);
  }
  if (job.status !== "cancelled") job.status = "done";
  res.status = job.status; res.finished = now();
  job.current = null; job.seconds_left = null;
  const took = Math.round((Date.now() - started) / 1000);
  feed("info", job.status === "cancelled" ? "Scan stopped" : "Scan finished", `${job.done} file${job.done === 1 ? "" : "s"} checked in ${took < 60 ? `${took} s` : `${Math.floor(took / 60)} min ${String(took % 60).padStart(2, "0")} s`}`);
}

function startScan(body) {
  if (!det) return json({ message: "The model hasn't loaded yet." }, 400);
  if (!picked.length) return json({ message: "Add some videos or photos first." }, 400);
  Object.assign(last, { mode: body.mode || last.mode, level: body.level || last.level });
  const id = `s${Date.now()}`, files = picked;
  picked = [];
  const s = {
    id, camera: (body.camera || "").trim() || "Uploaded", started: now(),
    job: { id, status: "running", done: 0, total: files.length, progress: 0, current: null, counts: {}, feed: [], log: [], seconds_left: null },
    res: { target: target(), files: [], status: "running", settings: { mode: last.mode, level: last.level },
      thresholds: { confident: LEVELS[last.level][0], check: LEVELS[last.level][1] }, model: { file: modelFile, names: det.names } },
  };
  s.res.camera = s.camera; s.res.started = s.started;
  scans.push(s);
  runScan(s, files);
  return json({ id });
}

function csv(s) {
  const head = ["file", "camera", "date_time", "seen_at", "kind", "result", "animal", "count", "confidence", "status", "seen_from_s", "seen_to_s", "night"];
  const rows = [head];
  const label = (st) => ({ check: "Needs a look", empty: "Empty", error: "Couldn't open" })[st] || friendly(st);
  for (const f of results(s).files) {
    const base = [f.name, f.camera, f.datetime || "", "", f.kind, label(f.final)];
    const kept = f.sightings.filter((x) => x.review !== "no");
    if (!kept.length) { rows.push([...base, "", 0, "", f.error || "", "", "", f.night ? "yes" : "no"]); continue; }
    for (const x of kept) {
      const at = f.datetime ? new Date(new Date(f.datetime + "Z").getTime() + x.start * 1000).toISOString().slice(0, 19) : "";
      const status = x.review === "yes" ? "Confirmed by you" : x.review === "unsure" ? "You weren't sure" : x.confident ? "Detected" : `Needs a look${x.note ? ` (${x.note})` : ""}`;
      base[3] = at;
      rows.push([...base, friendly(x.name), f.counts[x.name] || 1, x.best_conf.toFixed(3), status, x.start.toFixed(1), x.end.toFixed(1), f.night ? "yes" : "no"]);
    }
  }
  return "﻿" + rows.map((r) => r.map((c) => /[",\n]/.test(String(c)) ? `"${String(c).replace(/"/g, '""')}"` : c).join(",")).join("\r\n");
}

/** Answers a request the screens would send to the app's server. */
async function request(path, opts = {}) {
  const body = opts.json;
  const [p] = path.split("?");
  let m;
  if (p === "/api/state") return json(state());
  if (p === "/api/upload") {
    const add = opts.body ? opts.body.getAll("files") : [];
    picked.push(...add.filter((f) => /^(video|image)\//.test(f.type) || /\.(mp4|mov|m4v|avi|jpe?g|png)$/i.test(f.name)));
    return json({ files: picked.map((f) => f.name) });
  }
  if (p === "/api/folder-info") {
    const photos = picked.filter(isPhoto).length;
    return json({ ok: true, videos: picked.length - photos, photos, bursts: photos, subfolders: [], files_not_in_subfolder: picked.length, camera: "Uploaded" });
  }
  if (p === "/api/scan") return startScan(body || {});
  if ((m = p.match(/^\/api\/job\/([^/]+)(?:\/(pause|resume|cancel))?$/))) {
    const s = scans.find((x) => x.id === m[1]);
    if (!s) return json({ message: "That scan isn't here any more." }, 404);
    if (m[2] === "pause" && s.job.status === "running") s.job.status = "paused";
    if (m[2] === "resume" && s.job.status === "paused") s.job.status = "running";
    if (m[2] === "cancel" && ["running", "paused"].includes(s.job.status)) s.job.status = "cancelled";
    return json({ ...s.job, camera: s.camera, mode: s.res.settings.mode, level: s.res.settings.level });
  }
  if ((m = p.match(/^\/api\/results\/([^/]+)$/))) {
    const s = scans.find((x) => x.id === m[1]);
    return s ? json(results(s)) : json({ message: "That scan isn't here any more." }, 404);
  }
  if ((m = p.match(/^\/api\/review\/([^/]+)$/))) {
    const s = scans.find((x) => x.id === m[1]);
    for (const f of s.res.files) for (const x of f.sightings) if (x.id === body.sighting) {
      x.review = body.verdict === "is_target" ? "yes" : body.verdict;
      return json({ final: fileStatus(f, s.res.target) });
    }
    return json({ message: "Not found" }, 404);
  }
  return json({ message: "Not available in the browser version." }, 404);
}

/** URLs for a scanned file and its snapshots: the browser's own copies, nothing uploaded. */
function originalURL(scanId, idx) {
  const s = scans.find((x) => x.id === scanId);
  return s && s.res.files[idx] ? s.res.files[idx].url : "";
}
function mediaURL(scanId, key) { return key; }

function download(href) {
  const m = href.match(/^\/api\/export\/([^./]+)\.csv/);
  const s = m && scans.find((x) => x.id === m[1]);
  if (!s) return false;
  const a = Object.assign(document.createElement("a"), {
    href: URL.createObjectURL(new Blob([csv(s)], { type: "text/csv" })),
    download: `${s.camera} ${s.started.slice(0, 10)} sightings.csv`,
  });
  document.body.appendChild(a); a.click(); a.remove();
  return true;
}

window.LOCAL_API = { request, originalURL, mediaURL, download, modeName: MODE_NAME };
window.SCANNER = { get scans() { return scans; } };
// Closing or reloading the page loses the results (nothing is stored anywhere), so check first.
window.addEventListener("beforeunload", (e) => { if (scans.length) { e.preventDefault(); e.returnValue = ""; } });
const view = document.getElementById("view");
if (view) view.innerHTML = `<header><h1>Getting ready…</h1><p class="lead">Loading the squirrel-finding model. This takes a few seconds the first time.</p></header>`;
await loadModel();
const s = document.createElement("script");
s.src = "app.js";
document.body.appendChild(s);
