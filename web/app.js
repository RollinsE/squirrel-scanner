import { Detector, readModelInfo, scanVideo, scanPhoto, fileStatus, boxesAt, friendly } from "./scanner.js";

const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const ORT_DIST = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const COLOURS = { target: "#E0723A", check: "#F2C14E", other: "#5B8FC7" };

let det = null, target = "red", chosen = [], items = [], stop = false, filter = "all", playing = 0;
const opt = { mode: "all", level: "balanced" };

// ---------------------------------------------------------------- model

async function loadModel() {
  try {
    const buf = await (await fetch("model.onnx")).arrayBuffer();
    if (window.TEST_INFER) {
      det = new Detector(readModelInfo(buf), window.TEST_INFER);
      det.info.backend = "test";
    } else {
      if (!window.ort) throw new Error("couldn't load ONNX Runtime");
      window.ort.env.wasm.wasmPaths = ORT_DIST;
      det = await Detector.load(buf, window.ort);
    }
    const names = Object.values(det.names);
    target = names.includes("red") ? "red" : names[0];
    $("#foot-model").textContent = `Model finds: ${names.map(friendly).join(", ")}${det.info.date ? ` · made ${det.info.date}` : ""}`;
    $("#model-note").textContent = det.info.backend === "webgpu" ? "" : "Tip: Chrome or Edge on a laptop is fastest.";
    ready();
  } catch (e) {
    $("#go").textContent = "The model couldn't load";
    $("#model-note").textContent = `${e.message}. Try reloading the page.`;
  }
}

function ready() {
  $("#go").disabled = !det || !chosen.length;
  $("#go").textContent = chosen.length ? `Check ${chosen.length} file${chosen.length === 1 ? "" : "s"}` : "Choose files first";
}

// ---------------------------------------------------------------- picking files

const usable = (f) => /^(video|image)\//.test(f.type) || /\.(mp4|mov|m4v|avi|jpe?g|png)$/i.test(f.name);
function choose(files) {
  chosen = [...files].filter(usable).sort((a, b) => a.name.localeCompare(b.name));
  const v = chosen.filter((f) => !/^image\//.test(f.type) && !/\.(jpe?g|png)$/i.test(f.name)).length;
  $("#chosen").textContent = chosen.length ? `${v} video${v === 1 ? "" : "s"} and ${chosen.length - v} photo${chosen.length - v === 1 ? "" : "s"} chosen` : "";
  ready();
}
$("#files").onchange = (e) => choose(e.target.files);
const drop = $("#drop");
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); choose(e.dataTransfer.files); };
for (const id of ["mode", "level"]) {
  $(`#${id}`).onclick = (e) => {
    const b = e.target.closest("button"); if (!b) return;
    opt[id] = b.dataset.v;
    $(`#${id}`).querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
  };
}

// ---------------------------------------------------------------- scanning

$("#go").onclick = async () => {
  stop = false; items = [];
  $("#pick").classList.add("hidden"); $("#results").classList.add("hidden"); $("#progress").classList.remove("hidden");
  const started = Date.now();
  for (const [i, f] of chosen.entries()) {
    if (stop) break;
    $("#p-count").textContent = `${i} of ${chosen.length} files checked`;
    $("#p-file").textContent = `Now checking ${f.name}`;
    const step = (frac) => { $("#p-bar").style.width = `${100 * (i + frac) / chosen.length}%`; };
    const isPhoto = /^image\//.test(f.type) || /\.(jpe?g|png)$/i.test(f.name);
    const item = isPhoto ? await scanPhoto(f, det, { ...opt, target })
      : await scanVideo(f, det, { ...opt, target }, step, () => stop);
    if (!item) break;
    items.push(item); step(1);
  }
  window.SCAN_SECONDS = (Date.now() - started) / 1000;
  $("#progress").classList.add("hidden");
  showResults();
};
$("#stop").onclick = () => { stop = true; };
$("#again").onclick = () => { $("#results").classList.add("hidden"); $("#pick").classList.remove("hidden"); };

// ---------------------------------------------------------------- results

const LABEL = (st) => ({ check: "Needs a look", empty: "Empty", error: "Couldn't open" })[st] || friendly(st);
const DOT = (st) => ({ check: "var(--amber)", empty: "var(--grey-dot)", error: "#6b5d60" })[st] || (st === target ? "var(--red)" : "var(--other)");

function showResults() {
  for (const it of items) it.final = fileStatus(it, target);
  const n = (st) => items.filter((it) => it.final === st).length;
  const others = [...new Set(items.map((it) => it.final))].filter((s) => ![target, "check", "empty", "error"].includes(s));
  const tile = (v, label, cls = "") => `<div class="tile ${cls}"><b>${v}</b><span>${esc(label)}</span></div>`;
  $("#tiles").innerHTML = tile(items.length, "files checked") + tile(n(target), `with ${friendly(target).toLowerCase()}s`, "t")
    + others.map((o) => tile(n(o), `with ${friendly(o).toLowerCase()}s`)).join("")
    + tile(n("check"), "need a look", "c") + tile(n("empty"), "empty") + (n("error") ? tile(n("error"), "couldn't open") : "");
  const cats = [["all", "All"], [target, friendly(target)], ...others.map((o) => [o, friendly(o)]), ["check", "Needs a look"], ["empty", "Empty"], ["error", "Couldn't open"]]
    .filter(([k]) => k === "all" || n(k));
  $("#filters").innerHTML = cats.map(([k, l]) => `<button data-v="${esc(k)}" class="${k === filter ? "on" : ""}">${esc(l)} (${k === "all" ? items.length : n(k)})</button>`).join("");
  $("#filters").onclick = (e) => { const b = e.target.closest("button"); if (b) { filter = b.dataset.v; showResults(); } };
  const shown = items.filter((it) => filter === "all" || it.final === filter);
  $("#list").innerHTML = shown.map((it) => `<button class="item" data-i="${items.indexOf(it)}"><span class="dot" style="background:${DOT(it.final)}"></span>
    <span><b>${esc(it.name)}</b><span>${esc(subtitle(it))}</span></span></button>`).join("") || `<p class="muted">Nothing here.</p>`;
  $("#list").onclick = (e) => { const b = e.target.closest(".item"); if (b) view(+b.dataset.i); };
  $("#results").classList.remove("hidden");
}

function subtitle(it) {
  if (it.final === "error") return `Couldn't be read: ${it.error}`;
  if (it.final === "empty") return "Nothing found";
  const kept = it.sightings.filter((x) => x.review !== "no");
  const best = Math.max(...kept.map((x) => x.best));
  const note = kept.map((x) => x.note).find(Boolean);
  if (it.final === "check") return `Possible ${friendly(target).toLowerCase()} · ${Math.round(best * 100)}%${note ? ` · ${note}` : ""}`;
  const k = kept.filter((x) => x.name === it.final).length;
  return `${k} ${friendly(it.final).toLowerCase()} sighting${k === 1 ? "" : "s"} · ${Math.round(best * 100)}% sure`;
}

function view(i, sightId) {
  cancelAnimationFrame(playing);
  const it = items[i];
  document.querySelectorAll(".item").forEach((b) => b.classList.toggle("on", +b.dataset.i === i));
  const v = $("#viewer");
  if (it.final === "error") { v.innerHTML = `<p><b>${esc(it.name)}</b></p><p class="muted">This file couldn't be read here (${esc(it.error)}). Try the desktop app.</p>`; return; }
  const sights = it.sightings;
  const sel = sights.find((x) => x.id === sightId) || sights.find((x) => !x.confident && !x.review) || sights[0];
  const media = it.kind === "video" ? `<video src="${it.url}" controls muted playsinline></video>` : `<img src="${it.url}" alt="">`;
  v.innerHTML = `<div class="stage">${media}<canvas></canvas></div>
    ${sights.length > 1 ? `<div class="sights">${sights.map((x) => `<button data-s="${esc(x.id)}" class="${x === sel ? "on" : ""}">${esc(friendly(x.name))} #${x.track}${it.kind === "video" ? ` · ${x.start.toFixed(1)} s` : ""} · ${Math.round(x.best * 100)}%</button>`).join("")}</div>` : ""}
    ${sel ? ask(sel) : `<p class="muted">Nothing found in this file.</p>`}
    <p class="muted">${it.recorded ? `Recorded ${it.recorded.toISOString().slice(0, 16).replace("T", " ")}` : ""}</p>`;
  const cv = v.querySelector("canvas"), el = v.querySelector("video, img");
  const draw = (t) => paint(cv, it, it.kind === "video" ? boxesAt(it.tracks, t, it.fps) : it.tracks.map((tr) => ({ ...tr.points[0], id: tr.id, name: tr.name })), sel);
  if (it.kind === "video") {
    const loop = () => { draw(el.currentTime); playing = requestAnimationFrame(loop); };
    el.addEventListener("loadeddata", () => { el.currentTime = sel ? sel.start : 0; loop(); }, { once: true });
  } else {
    el.onload = () => draw(0);
  }
  v.querySelectorAll("[data-s]").forEach((b) => b.onclick = () => view(i, b.dataset.s));
  v.querySelectorAll("[data-a]").forEach((b) => b.onclick = () => {
    sel.review = b.dataset.a; showResults(); view(i, sel.id);
  });
}

function ask(x) {
  const said = { yes: "Saved: yes", no: "Saved: not one", unsure: "Saved: not sure" }[x.review];
  const n = friendly(x.name).toLowerCase(), an = /^[aeiou]/.test(n) ? "an" : "a";
  return `<div class="ask"><b>Is this ${an} ${esc(n)}?</b>
    <button class="btn primary" data-a="yes">Yes</button><button class="btn" data-a="no">No</button><button class="btn" data-a="unsure">Not sure</button>
    ${said ? `<span class="pill">${said}</span>` : x.note ? `<span class="muted">${esc(x.note)}</span>` : ""}</div>`;
}

function paint(cv, it, boxes, sel) {
  const r = cv.getBoundingClientRect();
  cv.width = r.width * devicePixelRatio; cv.height = r.height * devicePixelRatio;
  const ctx = cv.getContext("2d"), k = cv.width / it.width;
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.font = `${Math.round(13 * devicePixelRatio)}px sans-serif`;
  for (const b of boxes) {
    const s = it.sightings.find((x) => x.track === b.id);
    if (s && s.review === "no") continue;
    const col = b.name !== target ? COLOURS.other : (s && (s.confident || s.review === "yes") ? COLOURS.target : COLOURS.check);
    const [x1, y1, x2, y2] = b.box.map((v) => v * k);
    ctx.lineWidth = (sel && s === sel ? 3 : 2) * devicePixelRatio;
    ctx.strokeStyle = col; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = `${friendly(b.name)} #${b.id} ${Math.round(b.conf * 100)}%`;
    const tw = ctx.measureText(label).width + 10 * devicePixelRatio, th = 18 * devicePixelRatio;
    const ty = y1 - th > 0 ? y1 - th : y1;          // no room above: label inside the top of the box
    ctx.fillStyle = col; ctx.fillRect(x1, ty, tw, th);
    ctx.fillStyle = "#141414"; ctx.fillText(label, x1 + 5 * devicePixelRatio, ty + 13 * devicePixelRatio);
  }
}

// ---------------------------------------------------------------- export

$("#csv").onclick = () => {
  const head = ["file", "kind", "recorded", "seen_at", "result", "animal", "confidence", "status", "seen_from_s", "seen_to_s"];
  const rows = [head];
  for (const it of items) {
    const rec = it.recorded ? it.recorded.toISOString().slice(0, 19) : "";
    const kept = it.sightings.filter((x) => x.review !== "no");
    if (!kept.length) rows.push([it.name, it.kind, rec, "", LABEL(it.final), "", "", it.error || "", "", ""]);
    for (const x of kept) {
      const at = it.recorded ? new Date(it.recorded.getTime() + x.start * 1000).toISOString().slice(0, 19) : "";
      const status = x.review === "yes" ? "Confirmed by you" : x.review === "unsure" ? "You weren't sure" : x.confident ? "Detected" : `Needs a look${x.note ? ` (${x.note})` : ""}`;
      rows.push([it.name, it.kind, rec, at, LABEL(it.final), friendly(x.name), x.best.toFixed(3), status, x.start.toFixed(1), x.end.toFixed(1)]);
    }
  }
  const csv = "﻿" + rows.map((r) => r.map((c) => /[",\n]/.test(String(c)) ? `"${String(c).replace(/"/g, '""')}"` : c).join(",")).join("\r\n");
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(new Blob([csv], { type: "text/csv" })), download: "squirrel-scanner sightings.csv" });
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
};

window.SCANNER = { get items() { return items; } };
loadModel();
