/* Squirrel Scanner app screens. Plain JavaScript, no downloads needed (works offline). */
"use strict";

const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const FRIENDLY = { red: "Red squirrel", grey: "Grey squirrel", gray: "Grey squirrel", marten: "Pine marten", person: "Person", animal: "Other animal", vehicle: "Vehicle" };
const friendly = (n) => FRIENDLY[(n || "").toLowerCase()] || (n || "").replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
const COLOURS = { target: "#F07A40", check: "#F2C14E", other: "#5B9BD5" };
const DOTS = { target: "#8A2433", check: "#C98A00", other: "#3C6E9E", empty: "#A3ADA8", error: "#C98A00" };

let STATE = null;        // from /api/state
let POLL = null;

// In the browser version (web/local.js) there is no server: requests are answered in the page.
const LOCAL = window.LOCAL_API || null;
const originalURL = (id, idx) => LOCAL ? LOCAL.originalURL(id, idx) : `/api/original/${id}/${idx}`;
const mediaURL = (id, p) => LOCAL ? LOCAL.mediaURL(id, p) : `/api/media/${id}/${p}`;

async function api(path, opts = {}) {
  if (LOCAL) {
    const r = await LOCAL.request(path, opts);
    if (r.status >= 400) throw new Error((r.data && r.data.message) || "Something went wrong");
    return r.data;
  }
  const o = { ...opts };
  if (o.json !== undefined) { o.method = o.method || "POST"; o.headers = { "Content-Type": "application/json" }; o.body = JSON.stringify(o.json); }
  const r = await fetch(path, o);
  const ct = r.headers.get("content-type") || "";
  const data = ct.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw new Error((data && data.message) || `Something went wrong (${r.status})`);
  return data;
}

// The app's own yes/no dialog (the browser's confirm() box is headed "127.0.0.1:8765 says").
function ask(title, text, yes = "OK", no = "Cancel", danger = false) {
  return new Promise((resolve) => {
    const d = document.createElement("dialog");
    d.className = "ask";
    d.innerHTML = `<h2>${esc(title)}</h2><p>${esc(text)}</p>
      <div class="row"><button class="btn" value="no">${esc(no)}</button>
      <button class="btn ${danger ? "danger" : "primary"}" value="yes">${esc(yes)}</button></div>`;
    document.body.appendChild(d);
    d.querySelectorAll("button").forEach((b) => b.onclick = () => d.close(b.value));
    d.addEventListener("close", () => { resolve(d.returnValue === "yes"); d.remove(); });
    d.showModal();
    d.querySelector('button[value="no"]').focus();
  });
}

function toast(msg, ms = 3500) {
  const t = $("#toast"); t.textContent = msg; t.classList.remove("hidden");
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.add("hidden"), ms);
}

function fmtTime(sec) {
  if (sec == null || isNaN(sec)) return "";
  sec = Math.max(0, Math.round(sec));
  return `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`;
}
function fmtDuration(sec) {
  if (sec == null) return "";
  if (sec < 60) return "under a minute";
  const m = Math.round(sec / 60);
  if (m < 60) return `about ${m} minute${m === 1 ? "" : "s"}`;
  const h = Math.floor(m / 60), mm = m % 60;
  return `about ${h} hour${h === 1 ? "" : "s"}${mm ? ` ${mm} min` : ""}`;
}
function fmtWhen(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  return isNaN(d) ? "" : d.toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}

async function refreshState() {
  STATE = await api("/api/state");
  const m = STATE.model;
  $("#model-foot").innerHTML = m && !m.error
    ? `Model: ${esc(m.file)}<br>Finds: ${esc(m.classes.join(", "))}${m.date ? `<br>Made ${esc(m.date.slice(0, 10))}` : ""}`
    : `No model yet.<br><a href="#/settings" style="color:#F5E9EB">Add one in Settings</a>`;
  const b = $("#review-badge");
  b.textContent = STATE.review_count; b.classList.toggle("hidden", !STATE.review_count);
  $("#nav-scanning").classList.toggle("hidden", !STATE.running);
  return STATE;
}

/* --------------------------------------------------------------------- routing */
const VIEWS = {};
async function route() {
  clearInterval(POLL); POLL = null;
  stopPlayback();
  const [, view, arg] = (location.hash || "#/new").split("/");
  $$(".navlinks a").forEach((a) => a.classList.toggle("on", a.dataset.view === view));
  await refreshState().catch(() => {});
  const fn = VIEWS[view] || VIEWS.new;
  try { await fn(arg ? decodeURIComponent(arg) : undefined); }
  catch (e) { $("#view").innerHTML = `<div class="card"><h2>Something went wrong</h2><p class="lead">${esc(e.message)}</p></div>`; }
}
window.addEventListener("hashchange", route);

/* --------------------------------------------------------------------- new scan */
const MODES = [
  { id: "quick", label: "Quick check", hint: "Stops at the first red squirrel in each video and moves on. Best for sorting lots of footage fast.", tag: "Fastest" },
  { id: "all", label: "Find every sighting", hint: "Checks each whole video and lists every time a squirrel appears, with snapshots.", tag: "Thorough" },
  { id: "track", label: "Find and track", hint: "Everything in “Find every sighting”, plus boxes that follow each squirrel in playback.", tag: "Recommended" },
];
const LEVELS = [{ id: "strict", label: "Fewer false alarms" }, { id: "balanced", label: "Balanced" }, { id: "loose", label: "Catch more" }];

VIEWS.new = async function () {
  const L = { ...STATE.last };
  const web = STATE.web;
  const hasExtra = !!STATE.extra_model;
  let info = null, more = false;
  const v = $("#view");
  const targetName = STATE.model && STATE.model.target ? friendly(STATE.model.target).toLowerCase() : "red squirrel";
  v.innerHTML = `
  <header><h1>New scan</h1><p class="lead">Two quick choices, then start. Everything else is optional.</p></header>
  ${!STATE.model || STATE.model.error ? `<div class="note">The squirrel-finding model is missing. <a href="#/settings">Add it in Settings</a> first.</div>` : ""}
  ${STATE.running ? `<div class="note">A scan is running. <a href="#/scanning/${esc(STATE.running.id)}">See how it's going</a>.</div>` : ""}
  <section class="card">
    <h2>1. ${web ? "Add your videos or photos" : "Choose a folder"}</h2>
    ${web ? `
      <div class="drop" id="drop" tabindex="0" role="button">Drop videos or photos here, or <u>choose files</u><br><span class="muted">${STATE.browser ? "They're checked here in your browser and never uploaded." : `Up to ${STATE.max_upload_mb} MB at a time. They're only used for this scan.`}</span></div>
      <input type="file" id="files" multiple accept="video/*,image/*" class="hidden">` : `
      <div class="row">
        <label for="folder" class="hidden">Folder of videos or photos</label>
        <input type="text" id="folder" class="grow" placeholder="e.g. C:\\Camera traps\\CAM03_2026-11" value="${esc(L.folder || "")}">
        <button class="btn outline" id="browse">Browse…</button>
      </div>`}
    <div class="row" id="chips"></div>
    <div class="opt hidden" id="sub-row" style="border-top:none;padding-top:0">
      <div class="t"><b>Each subfolder is a different camera</b><span id="sub-hint"></span></div>
      <button class="switch" role="switch" id="subcams" aria-checked="true" aria-label="Each subfolder is a different camera"></button></div>
    <div class="row hidden" id="cam-row">
      <label for="camera" class="muted" id="cam-label">Camera name</label>
      <input type="text" id="camera" style="width:240px;height:40px">
      ${STATE.browser ? "" : `<span class="muted">Camera names place sightings on the map (Settings → Camera locations).</span>`}
    </div>
  </section>
  <section class="card">
    <h2>2. What do you need?</h2>
    <div class="modes" role="group" aria-label="Scan type">
      ${MODES.map((m) => `<button class="mode" data-mode="${m.id}" aria-pressed="false"><b>${m.label}</b><span class="hint">${m.hint.replace("red squirrel", targetName)}</span><span class="tag">${m.tag}</span></button>`).join("")}
    </div>
    <p class="muted" style="margin:0">Photos are checked one by one in every option. Tracking only applies to videos.</p>
  </section>
  <section class="card" style="padding:6px 24px">
    <button class="more-head" id="more" aria-expanded="false"><span style="font-weight:600">More options</span><span class="sum" id="more-sum"></span>
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M6 9l6 6 6-6"/></svg></button>
    <div id="more-body" class="hidden" style="padding:4px 0 14px;display:flex;flex-direction:column;gap:14px">
      <div><div style="font-weight:500;font-size:14px;margin-bottom:8px">How careful should it be?</div>
        <div class="seg" role="group" aria-label="Sensitivity">${LEVELS.map((l) => `<button data-level="${l.id}">${l.label}</button>`).join("")}</div></div>
      ${STATE.browser ? "" : opt("other_species", "Also find other animals and people", hasExtra ? "Slower: also runs MegaDetector, which finds any animal or person." : "Needs MegaDetector, which isn't in this copy of the app.", !hasExtra)}
      ${STATE.browser ? "" : `${opt("save_clips", "Save a short clip of each sighting", "Easy to share with the team")}
      ${opt("blur_people", "Blur people in saved images", hasExtra ? "Recommended if results are shared. Works when “other animals and people” is on." : "Needs MegaDetector, which isn't in this copy of the app.", !hasExtra)}
      ${opt("sort_when_done", "Sort into folders when finished", "Copies files into Red squirrel, Needs a look and Empty folders. Originals stay put.")}`}
      ${web ? "" : `<div class="opt"><div class="t"><b>Where to save results</b><span>Leave empty to save next to the videos, in “Squirrel Scanner results”.</span></div>
        <div class="row" style="gap:8px;flex-wrap:nowrap"><input type="text" id="outdir" style="width:300px;height:40px" value="${esc(L.out_dir || "")}" placeholder="Next to the videos" aria-label="Where to save results">
        <button class="btn" id="pick-outdir" type="button">Browse…</button></div></div>`}
    </div>
  </section>
  <div class="row spread">
    <span class="muted">${STATE.browser ? "Results stay until you close this page" : "Your last settings are remembered"}</span>
    <div class="row"><span id="estimate" style="color:var(--ink-2)"></span>
      <button class="btn primary big" id="start">Start scan <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg></button></div>
  </div>`;

  function opt(id, label, hint, disabled) {
    return `<div class="opt"><div class="t"><b>${label}</b><span>${hint}</span></div>
      <button class="switch" role="switch" data-opt="${id}" aria-checked="false" aria-label="${label}" ${disabled ? "disabled" : ""}></button></div>`;
  }

  function paint() {
    $$(".mode").forEach((b) => { const on = b.dataset.mode === L.mode; b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); });
    $$("[data-level]").forEach((b) => b.classList.toggle("on", b.dataset.level === L.level));
    $$("[data-opt]").forEach((b) => b.setAttribute("aria-checked", !!L[b.dataset.opt] && !b.disabled));
    const labels = { other_species: "Other animals", save_clips: "Saving clips", blur_people: "Blurring people", sort_when_done: "Sorting" };
    const on = Object.keys(labels).filter((k) => L[k] && !($(`[data-opt=${k}]`) || {}).disabled).map((k) => labels[k]);
    $("#more-sum").textContent = [LEVELS.find((l) => l.id === L.level).label, ...on].join(" · ");
    const est = info && info.estimates ? info.estimates[L.mode] : null;
    $("#estimate").textContent = est != null ? `${fmtDuration(est).replace(/^./, (c) => c.toUpperCase())} on this ${web ? "server" : "computer"}` : "";
  }
  $$(".mode").forEach((b) => b.onclick = () => { L.mode = b.dataset.mode; paint(); });
  $$("[data-level]").forEach((b) => b.onclick = () => { L.level = b.dataset.level; paint(); });
  $$("[data-opt]").forEach((b) => b.onclick = () => { L[b.dataset.opt] = !L[b.dataset.opt]; paint(); });
  if (L.cameras_from_subfolders === undefined) L.cameras_from_subfolders = true;
  function paintCams() {
    if (!info) return;
    const subs = (info.subfolders || []).length && !web;
    const bySub = subs && L.cameras_from_subfolders;
    $("#subcams").setAttribute("aria-checked", !!L.cameras_from_subfolders);
    // camera name box: for everything (no subfolders / off), or only for files directly in the folder
    $("#cam-row").classList.toggle("hidden", bySub && !info.files_not_in_subfolder);
    $("#cam-label").textContent = bySub ? "Camera name for files not in a subfolder" : "Camera name";
  }
  $("#subcams").onclick = () => { L.cameras_from_subfolders = !L.cameras_from_subfolders; paintCams(); };
  $("#more").onclick = () => { more = !more; $("#more").setAttribute("aria-expanded", more); $("#more-body").classList.toggle("hidden", !more); };

  async function loadInfo() {
    const chips = $("#chips");
    const folder = web ? "" : $("#folder").value.trim();
    if (!web && !folder) { chips.innerHTML = ""; info = null; paint(); return; }
    chips.innerHTML = `<span class="muted">Looking at the ${web ? "files" : "folder"}…</span>`;
    try {
      info = await api("/api/folder-info", { json: { folder } });
      if (!info.ok) { chips.innerHTML = `<span class="chip warn">${esc(info.message)}</span>`; info = null; paint(); return; }
      const c = [];
      c.push(`<span class="chip">${info.videos} video${info.videos === 1 ? "" : "s"}</span>`);
      c.push(`<span class="chip">${info.photos} photo${info.photos === 1 ? "" : "s"}${info.photos ? ` · grouped into ${info.bursts} burst${info.bursts === 1 ? "" : "s"}` : ""}</span>`);
      if (!info.videos && !info.photos) c.push(`<span class="chip warn">No videos or photos found here</span>`);
      const subs = info.subfolders || [];
      if (subs.length) c.push(`<span class="chip">${subs.length} camera folder${subs.length === 1 ? "" : "s"}: ${esc(subs.slice(0, 6).join(", "))}${subs.length > 6 ? "…" : ""}</span>`);
      chips.innerHTML = c.join("");
      $("#sub-row").classList.toggle("hidden", !subs.length || web);
      $("#sub-hint").textContent = `Files in ${subs.slice(0, 3).join(", ")}${subs.length > 3 ? "…" : ""} are labelled with that folder's name as the camera. Turn off if the subfolders aren't cameras (e.g. a memory card's DCIM folder).`;
      paintCams();
      if (!$("#camera").value) $("#camera").value = web ? "Uploaded" : info.camera;
    } catch (e) { chips.innerHTML = `<span class="chip warn">${esc(e.message)}</span>`; info = null; }
    paint();
  }

  if (web) {
    const drop = $("#drop"), input = $("#files");
    drop.onclick = () => input.click();
    drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") input.click(); };
    drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
    drop.ondragleave = () => drop.classList.remove("over");
    drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); upload(e.dataTransfer.files); };
    input.onchange = () => upload(input.files);
    async function upload(files) {
      if (!files || !files.length) return;
      const fd = new FormData();
      [...files].forEach((f) => fd.append("files", f));
      drop.innerHTML = `${STATE.browser ? "Adding" : "Uploading"} ${files.length} file${files.length === 1 ? "" : "s"}…`;
      try { const r = await api("/api/upload", { method: "POST", body: fd }); drop.innerHTML = `${r.files.length} file${r.files.length === 1 ? "" : "s"} ready. Drop more to add them, or <u>choose files</u>.`; }
      catch (e) { drop.innerHTML = `Upload failed: ${esc(e.message)}. Try fewer or smaller files.`; }
      loadInfo();
    }
    loadInfo();
  } else {
    $("#browse").onclick = async () => {
      const r = await api("/api/pick", { json: { kind: "folder", initial: $("#folder").value } });
      if (r.path) { $("#folder").value = r.path; $("#camera").value = ""; loadInfo(); }
    };
    $("#folder").onchange = () => { $("#camera").value = ""; loadInfo(); };
    $("#pick-outdir").onclick = async () => {
      const r = await api("/api/pick", { json: { kind: "folder", initial: $("#outdir").value || $("#folder").value } });
      if (r.path) $("#outdir").value = r.path;
    };
    if (L.folder) loadInfo();
  }

  $("#start").onclick = async () => {
    const body = { ...L, camera: $("#camera").value.trim() };
    if (!web) { body.folder = $("#folder").value.trim(); body.out_dir = ($("#outdir") || {}).value || ""; }
    if (body.blur_people && !body.other_species) body.blur_people = false;
    $("#start").disabled = true;
    try { const r = await api("/api/scan", { json: body }); location.hash = `#/scanning/${r.id}`; }
    catch (e) { toast(e.message); $("#start").disabled = false; }
  };
  paint();
};

/* --------------------------------------------------------------------- scanning */
VIEWS.scanning = async function (id) {
  id = id || (STATE.running && STATE.running.id);
  if (!id) { location.hash = "#/results"; return; }
  let tech = false;
  const v = $("#view");
  v.innerHTML = `
  <header class="row spread" style="align-items:flex-end">
    <div><p class="crumb" id="crumb"></p><h1 id="title">Scanning…</h1></div>
    <div class="row"><button class="btn" id="pause">Pause</button><button class="btn danger" id="cancel">Cancel</button></div>
  </header>
  <section class="card" aria-label="Progress">
    <div class="row spread"><span id="count"></span><span style="color:var(--ink-2)" id="left"></span></div>
    <div class="bar"><div id="bar"></div></div>
    <p class="muted" style="margin:0" id="now"></p>
  </section>
  <div class="stats" id="stats"></div>
  <section class="card" style="gap:6px">
    <div class="row spread"><h2>What's happening</h2><button class="linkbtn" id="tech">Show technical log</button></div>
    <div id="feed"></div>
    <div class="techlog hidden" id="log"></div>
  </section>
  <div class="row" style="justify-content:flex-end"><a class="btn primary" id="see" href="#/results/${esc(id)}">See results so far</a></div>`;
  $("#tech").onclick = () => { tech = !tech; $("#tech").textContent = tech ? "Back to plain English" : "Show technical log"; $("#feed").classList.toggle("hidden", tech); $("#log").classList.toggle("hidden", !tech); };
  $("#pause").onclick = async () => { const j = await api(`/api/job/${id}/${$("#pause").dataset.paused ? "resume" : "pause"}`, { json: {} }); draw(j); };
  $("#cancel").onclick = async () => {
    if (await ask("Stop this scan?", "Everything checked so far is kept, and you can see it in Results.", "Stop scan", "Keep scanning", true))
      draw(await api(`/api/job/${id}/cancel`, { json: {} }));
  };

  const modeName = { quick: "Quick check", all: "Find every sighting", track: "Find and track" };
  const levelName = { strict: "Fewer false alarms", balanced: "Balanced", loose: "Catch more" };
  function draw(j) {
    const target = STATE.model ? STATE.model.target : "red";
    $("#crumb").textContent = `${j.camera} · ${modeName[j.mode]} · ${levelName[j.level]}`;
    const finished = ["done", "cancelled", "failed"].includes(j.status);
    $("#title").textContent = { done: "Finished", cancelled: "Scan stopped", failed: "The scan stopped" }[j.status] || (j.status === "paused" ? "Paused" : "Scanning your files…");
    $("#count").innerHTML = `<strong>${j.done}</strong> of ${j.total || "?"} files checked`;
    $("#left").textContent = finished ? "" : j.status === "paused" ? "Paused" : j.seconds_left != null ? `${fmtDuration(j.seconds_left).replace(/^./, (c) => c.toUpperCase())} left` : "Working out how long…";
    $("#bar").style.width = `${j.total ? (100 * (finished ? j.done : (j.progress ?? j.done)) / j.total) : 0}%`;
    $("#now").textContent = finished ? "" : j.current ? `Now checking ${j.current}` : "Starting…";
    const c = j.counts || {};
    const stats = [[c[target] || 0, `with ${friendly(target).toLowerCase()}s`, "#8A2433"], [c.empty || 0, "empty", ""], [c.check || 0, "need a quick look", "#8A5A00"]];
    Object.keys(c).filter((k) => ![target, "empty", "check", "error"].includes(k)).forEach((k) => stats.push([c[k], `with ${friendly(k).toLowerCase()}s`, "#3C6E9E"]));
    if (c.error) stats.push([c.error, "couldn't be opened", "#8A5A00"]);
    $("#stats").innerHTML = stats.map(([n, l, col]) => `<div class="stat"><b style="color:${col || "inherit"}">${n}</b><span>${l}</span></div>`).join("");
    const dot = { found: DOTS.target, other: DOTS.other, check: DOTS.check, warn: DOTS.check, empty: DOTS.empty, info: "#2F5D4A" };
    $("#feed").innerHTML = (j.feed || []).map((f) => `<div class="feed-item"><span class="dot" style="background:${dot[f.kind] || "#999"}"></span><div class="tx"><div>${esc(f.text)}</div>${f.sub ? `<div class="sub">${esc(f.sub)}</div>` : ""}</div><time>${esc(f.time)}</time></div>`).join("");
    const log = $("#log"); const atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 20;
    log.textContent = (j.log || []).join("\n"); if (atEnd) log.scrollTop = log.scrollHeight;
    $("#pause").textContent = j.status === "paused" ? "Resume" : "Pause";
    $("#pause").dataset.paused = j.status === "paused" ? "1" : "";
    $("#pause").classList.toggle("hidden", finished); $("#cancel").classList.toggle("hidden", finished);
    $("#see").textContent = finished ? "See results" : "See results so far";
    if (finished) { clearInterval(POLL); POLL = null; refreshState(); }
  }
  const tick = async () => { try { draw(await api(`/api/job/${id}`)); } catch (e) { clearInterval(POLL); $("#title").textContent = "This scan isn't running"; } };
  await tick();
  POLL = setInterval(tick, 1000);
};

/* --------------------------------------------------------------------- results */
let PLAY = null;   // playback state
function stopPlayback() { if (PLAY) { cancelAnimationFrame(PLAY.raf); clearInterval(PLAY.timer); PLAY = null; } }

function boxesAt(tracks, t, sampleFps) {
  const hold = 1.5 / Math.max(sampleFps || 4, 0.5), out = [];
  for (const tr of tracks) {
    const pts = tr.points;
    if (!pts.length || t < pts[0].t - hold || t > pts[pts.length - 1].t + hold) continue;
    let prev = null, next = null;
    for (const p of pts) { if (p.t <= t) prev = p; if (p.t >= t) { next = p; break; } }
    let box, conf;
    if (prev && next && next !== prev && next.t - prev.t <= 3 * hold) {
      const f = (t - prev.t) / (next.t - prev.t);
      box = prev.box.map((a, i) => a + (next.box[i] - a) * f); conf = prev.conf + (next.conf - prev.conf) * f;
    } else {
      const p = prev || next; if (Math.abs(p.t - t) > hold) continue; box = p.box; conf = p.conf;
    }
    out.push({ box, conf, name: tr.name, id: tr.id });
  }
  return out;
}

function boxStyle(name, conf, res) {
  if (name === res.target) return conf >= res.thresholds.confident ? { col: COLOURS.target, dash: [] } : { col: COLOURS.check, dash: [10, 6] };
  return { col: COLOURS.other, dash: [] };
}

function drawBoxes(canvas, media, natW, natH, boxes, res, highlight) {
  const r = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = r.width * dpr; canvas.height = r.height * dpr;
  const ctx = canvas.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, r.width, r.height);
  if (!natW || !natH) return;
  const s = Math.min(r.width / natW, r.height / natH), ox = (r.width - natW * s) / 2, oy = (r.height - natH * s) / 2;
  ctx.font = "700 12px Inter, 'Segoe UI', sans-serif"; ctx.textBaseline = "middle";
  for (const b of boxes) {
    if ((b.name || "").toLowerCase() === "person") continue;
    const { col, dash } = boxStyle(b.name, b.conf, res);
    const x = ox + b.box[0] * s, y = oy + b.box[1] * s, w = (b.box[2] - b.box[0]) * s, h = (b.box[3] - b.box[1]) * s;
    ctx.setLineDash(dash); ctx.lineWidth = highlight != null && b.id === highlight ? 4 : 3; ctx.strokeStyle = col; ctx.strokeRect(x, y, w, h); ctx.setLineDash([]);
    const label = `${friendly(b.name)}${b.id ? " #" + b.id : ""} · ${Math.round(b.conf * 100)}%`;
    const tw = ctx.measureText(label).width + 14, ly = y - 24 >= 0 ? y - 24 : y + h + 2;
    ctx.fillStyle = col; ctx.beginPath(); ctx.roundRect ? ctx.roundRect(x, ly, tw, 22, 4) : ctx.rect(x, ly, tw, 22); ctx.fill();
    ctx.fillStyle = "#17201B"; ctx.fillText(label, x + 7, ly + 11);
  }
}

function itemTone(f, target) {
  const st = f.final;
  if (st === target) return "target";
  if (st === "check") return "check";
  if (st === "empty") return "empty";
  if (st === "error") return "error";
  return "other";
}
// The question for a sighting, and its answer buttons.
function askAbout(x, target) {
  const n = friendly(x.name).toLowerCase();
  if (x.name === "animal") return {
    q: "Is there an animal in the box?",
    hint: "Found by MegaDetector, which spots any animal but can't tell which.",
    btns: `<button class="btn primary" data-v="is_target">Yes, a ${esc(friendly(target).toLowerCase())}</button>
      <button class="btn" data-v="yes">Yes, another animal</button><button class="btn" data-v="no">No</button><button class="btn" data-v="unsure">Not sure</button>` };
  const an = /^[aeiou]/.test(n) ? "an" : "a";
  return { q: `Is this ${an} ${esc(n)}?`, hint: "",
    btns: `<button class="btn primary" data-v="yes">Yes</button><button class="btn" data-v="no">No</button><button class="btn" data-v="unsure">Not sure</button>` };
}

function itemSub(f, res) {
  const sub = itemSub0(f, res);
  return f.warning ? `${sub} · ${f.warning}` : sub;
}
function itemSub0(f, res) {
  const st = f.final, target = res.target;
  if (st === "error") return f.error ? `Couldn't be read: ${f.error}` : "Couldn't be opened";
  if (st === "empty") return "Nothing found";
  const kept = f.sightings.filter((x) => x.review !== "no" && x.name.toLowerCase() !== "person");
  const best = Math.max(0, ...kept.map((x) => x.best_conf));
  const note = kept.map((x) => x.note).find(Boolean);
  if (st === "check" && kept.length && kept.every((x) => x.note === "too close to the lens"))
    return "Something right against the lens, probably not a squirrel · needs a look";
  if (st === "check") return `Possible ${friendly(target).toLowerCase()} · ${Math.round(best * 100)}%${note ? " · " + note : ""}`;
  const n = f.counts[st] || 1;
  const extras = [f.night ? "night" : "", f.stopped_early ? "stopped at first" : ""].filter(Boolean).join(" · ");
  return `${n} ${friendly(st).toLowerCase()}${n > 1 ? "s" : ""} · ${Math.round(best * 100)}% sure${extras ? " · " + extras : ""}`;
}

function summaryStrip(m) {
  if (!m) return "";
  const t = m.target_name.toLowerCase();
  const cell = (n, label, cls = "") => `<div class="sum ${cls}"><b>${n}</b><span>${esc(label)}</span></div>`;
  const sightings = Object.entries(m.sightings).map(([k, v]) => `${v} ${k.toLowerCase()} sighting${v === 1 ? "" : "s"}`).join(" · ");
  const took = m.took_text ? `Scan took ${m.took_text}${m.per_file_seconds ? ` (about ${m.per_file_seconds} s per file)` : ""}` : "";
  const span = m.first_seen ? `${t[0].toUpperCase() + t.slice(1)}s seen ${fmtWhen(m.first_seen)} to ${fmtWhen(m.last_seen)}` : "";
  return `<section class="summary" aria-label="Summary">
    ${cell(m.files, "files checked")}${cell(m.with_target, `with ${t}s`, "t")}
    ${Object.entries(m.other).map(([k, v]) => cell(v, `with ${k.toLowerCase()}s`)).join("")}
    ${cell(m.check, "need a look", "c")}${cell(m.empty, "empty")}${m.errors ? cell(m.errors, "couldn't open") : ""}
    <p class="muted">${[sightings, span, took].filter(Boolean).map(esc).join(" · ")}</p>
  </section>`;
}

// In the desktop window, files can't be downloaded like in a browser: save them with a Save dialog.
document.addEventListener("click", async (e) => {
  const a = e.target.closest && e.target.closest('a[href^="/api/export"], a[href^="/api/report"]');
  if (a && LOCAL) { e.preventDefault(); LOCAL.download(a.getAttribute("href")); return; }
  if (!a || !STATE || STATE.web) return;
  e.preventDefault();
  try {
    const r = await api("/api/save", { json: { href: a.getAttribute("href") } });
    if (r.path) toast(a.getAttribute("href").startsWith("/api/report") ? "Report saved and opened in your browser" : `Saved: ${r.path}`, 5000);
  } catch (err) { toast(err.message); }
});

VIEWS.results = async function (id) {
  const scans = STATE.scans;
  const v = $("#view");
  if (!scans.length) { v.innerHTML = `<header><h1>Results</h1><p class="lead">No scans yet. <a href="#/new">Start one</a>.</p></header>`; return; }
  id = id || scans[0].id;
  const res = await api(`/api/results/${id}`);
  const target = res.target, web = STATE.web;
  const files = res.files.map((f, i) => ({ ...f, idx: i }));
  const order = { [target]: 0, check: 1 };
  files.sort((a, b) => (order[a.final] ?? (a.final === "empty" ? 4 : a.final === "error" ? 3 : 2)) - (order[b.final] ?? (b.final === "empty" ? 4 : b.final === "error" ? 3 : 2)) || a.idx - b.idx);
  const nFound = files.filter((f) => f.final === target).length;
  const kinds = new Set(files.map((f) => f.kind));
  const noun = kinds.size === 1 ? (kinds.has("video") ? "videos" : "photos") : "files";
  const cats = [["all", "All"], [target, friendly(target)], ...[...new Set(files.map((f) => f.final))].filter((s) => ![target, "check", "empty", "error"].includes(s)).map((s) => [s, friendly(s)]), ["check", "Needs a look"], ["empty", "Empty"], ["error", "Couldn't open"]]
    .filter(([k]) => k === "all" || files.some((f) => f.final === k));
  let filter = nFound ? target : "all", sel = null, selSight = null;
  const tracking = res.settings.mode === "track";

  v.innerHTML = `
  <header class="row spread" style="align-items:flex-end">
    <div><p class="crumb">${esc(res.cameras && res.cameras.length > 1 ? `${res.cameras.length} cameras` : res.camera)} · scanned ${esc(fmtWhen(res.started))} · ${res.files.length} files ${tracking ? `· <span class="chip">Tracking on</span>` : ""} ${res.status === "running" ? `· <span class="chip warn">Still scanning</span>` : res.status === "cancelled" ? `· <span class="chip warn">Stopped early</span>` : ""}</p>
      <h1>${nFound ? `${friendly(target)}s in ${nFound} ${nFound === 1 ? noun.replace(/s$/, "") : noun}` : `No ${friendly(target).toLowerCase()}s found`}</h1></div>
    <div class="row">
      ${STATE.browser ? "" : `<button class="btn primary" id="sort" title="Copies files into ${esc(friendly(target))}, Needs a look and Empty folders. Originals stay where they are.">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M3 7h6l2 2h10v10H3z"/><path d="M12 12v5M9.5 14.5L12 17l2.5-2.5"/></svg>Sort ${noun}</button>
      <a class="btn" href="/api/report/${esc(id)}.html" target="_blank" rel="noopener" title="Totals, cameras, time of day, every file with something in it. Prints to PDF.">Report</a>`}
      <a class="btn" href="/api/export/${esc(id)}.csv">${STATE.browser ? "Download CSV" : "Export for ArcGIS (CSV)"}</a>
      ${STATE.browser ? "" : `<a class="btn" href="/api/export/${esc(id)}.geojson">GeoJSON</a>`}
      ${STATE.browser ? "" : web ? `<a class="btn" href="/api/export/${esc(id)}.zip">Download everything</a>` : `<button class="btn" id="open-clips">Open clips folder</button><button class="btn" id="open-train" title="Frames you answered Yes or No to, with labels, ready to upload to Roboflow">Training examples</button>`}
    </div>
  </header>
  ${res.cameras_missing && res.cameras_missing.length && !web ? `<div class="note">No map location yet for ${esc(res.cameras_missing.join(", "))}, so ${res.cameras_missing.length === 1 ? "its" : "their"} rows in the export have no coordinates. <a href="#/settings">Add ${res.cameras_missing.length === 1 ? "it" : "them"} in Settings → Camera locations</a>, then export again (no need to rescan).</div>` : ""}
  ${summaryStrip(res.summary)}
  <div class="row">
    <label for="scan-pick" class="muted">Scan</label>
    <select id="scan-pick" style="height:40px">${scans.map((s) => `<option value="${esc(s.id)}" ${s.id === id ? "selected" : ""}>${esc(s.camera)} · ${esc(fmtWhen(s.started))}</option>`).join("")}</select>
    ${scans.length > 1 && !STATE.browser ? `<span class="muted" style="margin-left:auto">All ${scans.length} scans in one file: <a href="/api/export-all.csv">CSV</a> · <a href="/api/export-all.geojson">GeoJSON</a></span>` : ""}
  </div>
  <div class="results">
    <section class="player" aria-label="Viewer">
      <div class="stage" id="stage"><div class="empty-msg">Choose a file from the list</div></div>
      <div class="controls" id="controls"></div>
    </section>
    <section class="list" aria-label="Files">
      <h2 style="margin-bottom:10px">Sightings</h2>
      <div class="filters" id="filters">${cats.map(([k, l]) => `<button data-f="${esc(k)}">${esc(l)} (${k === "all" ? files.length : files.filter((f) => f.final === k).length})</button>`).join("")}</div>
      <div id="items"></div>
    </section>
  </div>`;
  $("#scan-pick").onchange = (e) => { location.hash = `#/results/${e.target.value}`; };
  if ($("#sort")) $("#sort").onclick = async () => {
    const r = await api(`/api/sort/${id}`, { json: {} });
    toast(web ? `${r.copied} files sorted. Use “Download everything” to get the folders.` : `${r.copied} files copied into folders in ${r.folder}`, 6000);
    if (!web) api(`/api/open/${id}`, { json: { what: "sorted" } }).catch(() => {});
  };
  if ($("#open-train")) $("#open-train").onclick = () => api(`/api/open/${id}`, { json: { what: "training" } }).catch((e) => toast(e.message));
  if ($("#open-clips")) $("#open-clips").onclick = () => api(`/api/open/${id}`, { json: { what: "clips" } }).catch((e) => toast(e.message));

  function paintList() {
    const label = Object.fromEntries(cats);
    $$("#filters button").forEach((b) => {
      const k = b.dataset.f, n = k === "all" ? files.length : files.filter((f) => f.final === k).length;
      b.textContent = `${label[k]} (${n})`;            // counts follow your Yes / No answers
      b.classList.toggle("on", b.dataset.f === filter);
    });
    const shown = files.filter((f) => filter === "all" || f.final === filter);
    $("#items").innerHTML = shown.map((f) => `<button class="item ${sel === f.idx ? "on" : ""}" data-i="${f.idx}">
      <span class="dot" style="margin:0;width:10px;height:10px;background:${DOTS[itemTone(f, target)]}"></span>
      <span class="nm"><b>${esc(f.name)}</b><span>${esc(itemSub(f, res))}</span></span><time>${esc(f.datetime ? new Date(f.datetime).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "")}</time></button>`).join("") || `<p class="muted">Nothing here.</p>`;
    $$("#items .item").forEach((b) => b.onclick = () => show(+b.dataset.i));
  }
  $$("#filters button").forEach((b) => b.onclick = () => { filter = b.dataset.f; paintList(); });

  function show(idx, sightId) {
    stopPlayback();
    sel = idx; paintList();
    const f = files.find((x) => x.idx === idx);
    const stage = $("#stage"), ctl = $("#controls");
    const sights = f.sightings.filter((x) => x.name.toLowerCase() !== "person");
    selSight = sightId ? sights.find((x) => x.id === sightId) : (sights.find((x) => !x.confident && x.review == null) || sights[0]) || null;
    const fileLabel = `${f.name} · ${f.camera}`;
    if (f.final === "error") { stage.innerHTML = `<div class="empty-msg">${esc(f.name)} couldn't be opened.<br><span style="opacity:.7">${esc(f.error || "")}</span></div>`; ctl.innerHTML = ""; return; }
    const review = () => {
      if (!selSight) return "";
      const a = askAbout(selSight, target);
      const said = selSight.was && selSight.review === "yes" ? `Saved: ${friendly(selSight.name).toLowerCase()}`
        : { yes: "Saved: confirmed", no: STATE.browser ? "Saved: not one" : "Saved: not one (kept as a training example)", unsure: "Saved: not sure" }[selSight.review];
      return `<div class="review"><b>${a.q}</b>${a.btns}
        ${said ? `<span class="status-pill" role="status">${said}</span>` : ""}</div>`;
    };
    const sightButtons = sights.length > 1 ? `<div class="sightings">${sights.map((x) => `<button data-s="${esc(x.id)}" class="${selSight && x.id === selSight.id ? "on" : ""}">${esc(friendly(x.name))} #${x.track}${f.kind === "video" ? ` · ${fmtTime(x.start)}` : ""} · ${Math.round(x.best_conf * 100)}%${x.review ? " ✓" : ""}</button>`).join("")}</div>` : "";
    const wire = () => {
      $$(".review [data-v]", ctl).forEach((b) => b.onclick = async () => {
        const r = await api(`/api/review/${id}`, { json: { sighting: selSight.id, verdict: b.dataset.v } });
        if (b.dataset.v === "is_target" || selSight.was) { refreshState(); route(); return; }   // renamed: reload
        selSight.review = b.dataset.v; f.final = r.final; refreshState(); show(idx, selSight.id);
      });
      $$(".sightings [data-s]", ctl).forEach((b) => b.onclick = () => {
        const s = sights.find((x) => x.id === b.dataset.s); show(idx, s.id);
        if (f.kind === "video" && PLAY) PLAY.seek(Math.max(0, s.start - 0.5));
      });
    };
    const legend = `<div class="legend"><span><i style="background:#8A2433"></i>${esc(friendly(target))}</span><span><i style="background:#C98A00"></i>Needs a look</span>${Object.keys(f.counts).some((k) => k !== target) ? `<span><i style="background:#3C6E9E"></i>Other animals</span>` : ""}${f.kind === "video" ? "<span>Click a mark to jump there</span>" : ""}</div>`;

    if (f.kind === "photo") {
      stage.innerHTML = `<img class="frame" alt="${esc(f.name)}" src="${originalURL(id, idx)}"><canvas></canvas><span class="fname">${esc(fileLabel)}</span>`;
      const img = $("img", stage), cv = $("canvas", stage);
      const paint = () => drawBoxes(cv, img, img.naturalWidth, img.naturalHeight, sights.map((x) => ({ box: x.box, conf: x.best_conf, name: x.name, id: x.track })), res, selSight && selSight.track);
      img.onload = paint; img.onerror = () => { if (selSight && selSight.snapshot) { img.src = mediaURL(id, selSight.snapshot); img.onload = () => drawBoxes(cv, img, 1, 1, [], res); } };
      PLAY = { raf: 0, timer: 0 }; window.onresize = paint;
      ctl.innerHTML = `${legend}${sightButtons}${review()}`; wire(); return;
    }

    // videos: the browser plays the file itself; if it can't (some AVI files), show frames one by one
    stage.innerHTML = `<video preload="auto" playsinline src="${originalURL(id, idx)}"></video><img class="frame hidden" alt=""><canvas></canvas><span class="fname">${esc(fileLabel)}</span>`;
    const video = $("video", stage), frameImg = $("img", stage), cv = $("canvas", stage);
    const dur = f.duration || 0;
    const marks = sights.map((x) => {
      const col = x.name === target ? (x.confident || x.review === "yes" ? "#8A2433" : "#C98A00") : "#3C6E9E";
      const left = dur ? (100 * x.start / dur) : 0, w = dur ? Math.max(0.8, 100 * (x.end - x.start) / dur) : 1;
      return `<span class="mark" data-s="${esc(x.id)}" title="${esc(friendly(x.name))} #${x.track} at ${fmtTime(x.start)}" style="left:${left}%;width:${w}%;background:${col}"></span>`;
    }).join("");
    ctl.innerHTML = `<div class="row" style="gap:14px;flex-wrap:nowrap">
        <button class="playbtn" id="play" aria-label="Play"><svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2l10 6-10 6z" fill="currentColor"/></svg></button>
        <div class="timeline" id="tl"><div class="track"></div><div class="done" id="tl-done"></div>${marks}<span class="head" id="tl-head"></span></div>
        <span class="muted" id="clock" style="flex:none">0:00 / ${fmtTime(dur)}</span></div>
      ${legend}${f.stopped_early ? `<p class="muted" style="margin:0">Quick check stopped at the first sighting, so boxes only cover the start.</p>` : ""}${sightButtons}${review()}`;
    wire();
    const P = PLAY = { raf: 0, timer: 0, fallback: false, t: 0, playing: false };
    const natural = () => P.fallback ? [f.width, f.height] : [video.videoWidth || f.width, video.videoHeight || f.height];
    const now = () => P.fallback ? P.t : video.currentTime;
    const paint = () => {
      const t = now();
      const [w, h] = natural();
      drawBoxes(cv, video, w, h, boxesAt(f.tracks, t, f.sample_fps), res, selSight && selSight.track);
      $("#clock").textContent = `${fmtTime(t)} / ${fmtTime(dur)}`;
      const pc = dur ? Math.min(100, 100 * t / dur) : 0;
      $("#tl-done").style.width = pc + "%"; $("#tl-head").style.left = `calc(${pc}% - 1px)`;
    };
    const loop = () => { paint(); P.raf = requestAnimationFrame(loop); };
    const setIcon = () => { $("#play").innerHTML = P.playing ? `<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><rect x="3" y="2" width="3.5" height="12" fill="currentColor"/><rect x="9.5" y="2" width="3.5" height="12" fill="currentColor"/></svg>` : `<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2l10 6-10 6z" fill="currentColor"/></svg>`; $("#play").setAttribute("aria-label", P.playing ? "Pause" : "Play"); };
    const loadFrame = (t) => new Promise((ok) => {   // fetched off-screen, shown only once it has loaded
      const im = new Image();
      im.onload = () => { frameImg.src = im.src; ok(); };
      im.onerror = ok;                                 // couldn't get that frame: keep showing the last one
      im.src = `/api/frame/${id}/${idx}?t=${t.toFixed(2)}&w=960`;
    });
    P.seek = async (t) => { if (P.fallback) { P.t = Math.max(0, Math.min(dur, t)); await loadFrame(P.t); paint(); } else { video.currentTime = t; } };
    const startFallback = async () => {
      if (P.fallback) return;
      P.fallback = true; video.classList.add("hidden"); frameImg.classList.remove("hidden");
      await P.seek(selSight ? Math.max(0, selSight.start) : 0);
    };
    video.onerror = startFallback;
    video.onloadedmetadata = () => { if (!video.videoWidth) startFallback(); else if (selSight) video.currentTime = Math.max(0, selSight.start - 0.5); };
    setTimeout(() => { if (!P.fallback && video.readyState === 0) startFallback(); }, 4000);
    $("#play").onclick = () => {
      if (P.fallback) {
        P.playing = !P.playing; setIcon();
        clearInterval(P.timer);
        if (P.playing) {
          let busy = false;
          P.timer = setInterval(async () => {   // ~6 frames a second, fetched from the app
            if (busy) return; busy = true;
            P.t += 1 / 6; if (P.t >= dur) { P.t = dur; P.playing = false; clearInterval(P.timer); setIcon(); }
            await loadFrame(P.t); busy = false;
          }, 1000 / 6);
        }
      } else { if (video.paused) video.play(); else video.pause(); }
    };
    video.onplay = () => { P.playing = true; setIcon(); };
    video.onpause = () => { P.playing = false; setIcon(); };
    $("#tl").onclick = (e) => {
      const m = e.target.closest(".mark");
      if (m) { const s = sights.find((x) => x.id === m.dataset.s); show(idx, s.id); if (PLAY) PLAY.seek(Math.max(0, s.start - 0.5)); return; }
      const r = $("#tl").getBoundingClientRect(); P.seek(dur * (e.clientX - r.left) / r.width);
    };
    loop();
  }

  paintList();
  const first = files.find((f) => filter === "all" || f.final === filter);
  if (first) show(first.idx);
  if (res.status === "running") POLL = setInterval(async () => { const st = await api("/api/state"); if (!st.running) { clearInterval(POLL); route(); } }, 5000);
};

/* --------------------------------------------------------------------- review queue */
VIEWS.review = async function () {
  const v = $("#view");
  const cards = [], seen = new Set();
  for (const s of STATE.scans.slice(0, 20)) {          // newest scan first
    let res; try { res = await api(`/api/results/${s.id}`); } catch { continue; }
    const reviewedHere = new Set();
    res.files.forEach((f) => f.sightings.forEach((x) => { if (x.review != null) reviewedHere.add(f.file); }));
    res.files.forEach((f, idx) => f.sightings.forEach((x) => {
      const key = `${f.file}|${x.track}|${x.name}`;
      // the same video scanned twice: only ask once (newest scan), and not again once answered
      if (seen.has(key)) return;
      seen.add(key);
      if (!x.confident && x.review == null && x.name.toLowerCase() !== "person") cards.push({ scan: s, res, f, idx, x });
    }));
  }
  // Group by scan, newest first; a picker narrows it to one scan. Items stay until answered,
  // so a new scan doesn't wipe out what's still waiting from another one.
  const groups = [];
  cards.forEach((c, k) => {
    let g = groups.find((g) => g.scan.id === c.scan.id);
    if (!g) groups.push(g = { scan: c.scan, ks: [] });
    g.ks.push(k);
  });
  let pick = "all";
  try { pick = sessionStorage.getItem("reviewScan") || "all"; } catch { /* storage unavailable */ }
  if (!groups.some((g) => g.scan.id === pick)) pick = "all";      // that scan has nothing left
  const shown = groups.filter((g) => pick === "all" || g.scan.id === pick);
  const label = (sc) => `${sc.camera} · scanned ${fmtWhen(sc.started)}`;
  const card = (k) => { const c = cards[k]; return `<div class="qcard" data-k="${k}">
    ${c.x.snapshot ? `<img alt="Snapshot from ${esc(c.f.name)}" src="${esc(mediaURL(c.scan.id, c.x.snapshot))}">` : ""}
    <div class="body"><div><b>${esc(c.f.name)}</b><div class="muted">${esc(c.scan.camera)}${c.f.kind === "video" ? ` · at ${fmtTime(c.x.start)}` : ""} · ${Math.round(c.x.best_conf * 100)}% sure${c.x.note ? " · " + esc(c.x.note) : ""}</div></div>
      <div><b>${askAbout(c.x, c.res.target).q}</b>${askAbout(c.x, c.res.target).hint ? `<div class="muted">${askAbout(c.x, c.res.target).hint}</div>` : ""}</div>
      <div class="row">${askAbout(c.x, c.res.target).btns}
      <a class="linkbtn" href="#/results/${esc(c.scan.id)}">Open</a></div></div></div>`; };
  v.innerHTML = `<header><h1>Review queue</h1><p class="lead">${cards.length ? `${cards.length} possible sighting${cards.length === 1 ? "" : "s"} the model wasn't sure about. A quick yes or no for each one keeps your results right${STATE.browser ? "" : ", and saves examples for training the next model"}. They stay here until you answer them, even after new scans.` : "Nothing to review. Possible sightings the model isn't sure about will appear here."}</p></header>
  ${groups.length > 1 ? `<div class="row"><label for="rq-scan" class="muted">Show</label>
    <select id="rq-scan"><option value="all">All scans (${cards.length})</option>
    ${groups.map((g) => `<option value="${esc(g.scan.id)}" ${g.scan.id === pick ? "selected" : ""}>${esc(label(g.scan))} (${g.ks.length})</option>`).join("")}</select></div>` : ""}
  ${shown.map((g) => `<section class="qgroup"><h2>${esc(label(g.scan))} <span class="muted">· ${g.ks.length} to check</span></h2>
    <div class="qgrid">${g.ks.map(card).join("")}</div></section>`).join("")}`;
  const sel = $("#rq-scan");
  if (sel) sel.onchange = () => { try { sessionStorage.setItem("reviewScan", sel.value); } catch { /* ignore */ } VIEWS.review(); };
  $$(".qcard").forEach((el) => $$("[data-v]", el).forEach((b) => b.onclick = async () => {
    const c = cards[+el.dataset.k];
    await api(`/api/review/${c.scan.id}`, { json: { sighting: c.x.id, verdict: b.dataset.v } });
    el.style.opacity = .35; $$("button", el).forEach((x) => x.disabled = true);
    toast({ yes: "Saved as confirmed", no: STATE.browser ? "Saved as not one" : "Saved as not one, and kept as a training example", unsure: "Marked as not sure" }[b.dataset.v]);
    refreshState();
  }));
};

/* --------------------------------------------------------------------- help */
VIEWS.help = async function () {
  const b = STATE.browser, t = (STATE.model && STATE.model.target) ? friendly(STATE.model.target).toLowerCase() : "red squirrel";
  const sec = (title, body) => `<section class="card help"><h2>${title}</h2>${body}</section>`;
  $("#view").innerHTML = `<header><h1>Help</h1><p class="lead">How to get the most out of Squirrel Scanner.</p></header>
  ${sec("Checking footage", `<ol>
    <li>${b ? "On <b>New scan</b>, drop your videos or photos into the box, or click <i>choose files</i>." : "On <b>New scan</b>, choose the folder with your camera footage. Subfolders are treated as separate cameras, named after the folder."}</li>
    <li>Pick a scan type (below), then <b>Start scan</b>. You can pause or stop at any time; what's been checked so far is kept.</li>
    <li>When it finishes, open <b>Results</b>, then go through the <b>Review queue</b>.</li></ol>`)}
  ${sec("Scan types", `<dl>
    <dt>Quick check</dt><dd>Stops reading a video as soon as it's sure there's a ${t}. The fastest way to sort a big batch into "${t}" and "empty".</dd>
    <dt>Find every sighting</dt><dd>Reads every video to the end and lists each visit, with a snapshot of each.</dd>
    <dt>Find and track</dt><dd>As above, plus boxes that follow each animal when you play the video back. The slowest, and the best for looking through results.</dd></dl>`)}
  ${sec("How careful (under More options)", `<dl>
    <dt>Fewer false alarms</dt><dd>Only counts sightings the model is very sure about. Fewer mistakes, but more misses.</dd>
    <dt>Balanced</dt><dd>The default, and right for most footage.</dd>
    <dt>Catch more</dt><dd>Counts weaker detections too. Fewer misses, but more for you to check.</dd></dl>`)}
  ${sec("Reading the results", `<ul>
    <li><b>Dots in the list:</b> <span class="hdot" style="background:#8A2433"></span>${t}, <span class="hdot" style="background:#C98A00"></span>needs a look, <span class="hdot" style="background:#3C6E9E"></span>another animal, <span class="hdot" style="background:#A3ADA8"></span>empty.</li>
    <li><b>Boxes:</b> solid when the model is sure, dashed when it isn't. The percentage is how sure it is.</li>
    <li><b>Marks on the timeline</b> show when each animal was seen; click one to jump there.</li>
    <li><b>"One frame only":</b> seen in a single frame without being very sure, so it needs a person to check.</li>
    <li><b>"Too close to the lens":</b> something big and blurry right in front of the camera, such as a hand or face while the camera was being set up.</li>
    <li>Dates and times are read from inside the video, so they're when it was recorded${b ? "" : ", even after files have been copied"}.</li></ul>`)}
  ${sec("The review queue", `<p>Anything the model wasn't sure about waits here for a quick <b>Yes</b>, <b>No</b> or <b>Not sure</b>. Your answers correct the results${b ? "" : " and the exports, and are saved as labelled pictures in <i>Training examples</i> (inside the results folder), ready to help train the next model"}.</p>
    <p class="muted">${b ? "Answers last until you close this page." : "Items stay in the queue until you answer them, even after new scans. Use <i>Show</i> to see one scan at a time."}</p>`)}
  ${b ? sec("Keeping your results", `<p>Nothing is stored online. Use <b>Download CSV</b> on the Results page before you close the page; the CSV opens in Excel and can be added to a map.</p>
    <p>The desktop app also sorts files into folders, saves clips, makes a printable report, adds camera locations for ArcGIS and can find other wildlife.</p>`)
  : sec("Reports, exports and maps", `<ul>
    <li><b>Report:</b> a summary with every sighting and its snapshot. It opens in your web browser; use Print → Save as PDF to keep it.</li>
    <li><b>Export for ArcGIS (CSV)</b> and <b>GeoJSON:</b> one row per sighting with its date, time and camera location.</li>
    <li><b>Camera locations:</b> add each camera's coordinates in Settings. Exports pick them up straight away, with no need to rescan.</li>
    <li><b>Sort videos:</b> copies files into "${friendly(STATE.model ? STATE.model.target : "red")}", "Needs a look" and "Empty" folders. Your originals are never moved.</li></ul>`)}
  ${sec("If something goes wrong", `<ul>
    ${b ? `<li><b>"This browser can't play this video format":</b> browsers can't open AVI files. Use the desktop app for those.</li>
    <li><b>Slow scans:</b> Chrome or Edge are fastest. Quick check is quickest for large batches. Browsers slow a scan down while its tab is hidden, so keep it open on screen.</li>`
    : `<li><b>Slow scans:</b> Quick check is much faster than the other two. Bigger models are slower.</li>
    <li><b>A file "couldn't be fully checked":</b> the video is probably damaged near the end. Anything found before that point is kept.</li>
    <li><b>Show technical log</b> on the scanning page has details that help if you report a problem.</li>`}
    <li>Results come from an AI model: check anything important yourself before acting on it.</li></ul>`)}`;
};

/* --------------------------------------------------------------------- settings */
VIEWS.settings = async function () {
  const web = STATE.web;
  if (STATE.browser) {
    const m = STATE.model;
    $("#view").innerHTML = `<header><h1>About</h1></header>
    <section class="card"><h2>About this version</h2>
      <p class="lead">This version of Squirrel Scanner runs entirely in your web browser. Your videos and photos are checked on this computer and never uploaded.</p>
      <p class="lead">${m && !m.error ? `It uses the model <b>${esc(m.file)}</b>, which finds ${esc(m.classes.join(", ").toLowerCase())}. On this computer it runs on ${esc(m.engine)}${m.check === "failed" ? ", and its answers didn't match the desktop app's, so results may differ" : ""}.` : ""} Results stay until you close or reload this page; download the CSV to keep them.</p>
      <p class="lead">The desktop app does more: scanning whole folders where they are, saved clips, sorting, a printable report, ArcGIS exports with camera locations, and other wildlife with MegaDetector.</p>
      <p class="muted" style="margin:0">Squirrel Scanner · open source under the AGPL-3.0 licence.</p></section>`;
    return;
  }
  if (web) {
    const m = STATE.model;
    $("#view").innerHTML = `<header><h1>Settings</h1></header>
    <section class="card"><h2>About this online version</h2>
      <p class="lead">This is the online demo of Squirrel Scanner. It uses ${m && !m.error ? `the model <b>${esc(m.file)}</b>, which finds ${esc(m.classes.join(", ").toLowerCase())}` : "a model set by whoever runs it"}.</p>
      <p class="lead">Files you upload, and their results, are only visible in your own browser and are deleted after a day. For your own models, camera locations and scanning whole folders in place, use the desktop app.</p>
      <p class="muted" style="margin:0">Squirrel Scanner · open source under the AGPL-3.0 licence.</p></section>`;
    return;
  }
  const v = $("#view");
  const cams = Object.entries(STATE.cameras || {});
  const has = (c) => c && c.lat !== "" && c.lat != null && c.lon !== "" && c.lon != null;
  const missingSeen = (STATE.cameras_seen || []).filter((n) => !has((STATE.cameras || {})[n]));
  const main = STATE.models.filter((m) => m.role === "main"), extra = STATE.models.filter((m) => m.role === "extra");
  v.innerHTML = `<header><h1>Settings</h1></header>
  <section class="card"><h2>Model</h2>
    <p class="muted" style="margin:0">What the app uses to find squirrels. If you're sent a newer version, add it here and choose “Use this”.</p>
    <div>${main.map((m) => `<div class="model"><div class="t"><b>${esc(m.file)}</b><span class="muted">${m.error ? "Couldn't read: " + esc(m.error) : "Finds: " + esc(m.classes.join(", "))}${m.bundled ? " · comes with the app" : ""}</span></div>
      ${STATE.model && STATE.model.path === m.path ? `<span class="chip">In use</span>` : `<button class="btn" data-use="${esc(m.path)}">Use this</button>`}
      ${m.bundled ? "" : `<button class="btn danger" data-rm="${esc(m.path)}">Remove</button>`}</div>`).join("") || `<p class="muted">No model yet.</p>`}</div>
    <div class="row">${web ? `<input type="file" id="model-file" accept=".onnx"><button class="btn primary" id="model-up">Add model</button>` : `<button class="btn primary" id="model-pick">Add a model…</button>`}</div>
  </section>
  <section class="card"><h2>Other animals and people (optional)</h2>
    <p class="muted" style="margin:0">MegaDetector finds any animal, person or vehicle. With it, the app also reports other wildlife, and can blur people in saved images. It's slower, so it's only used when you switch it on for a scan.</p>
    <div>${extra.map((m) => `<div class="model"><div class="t"><b>${esc(m.file)}</b><span class="muted">Finds: ${esc(m.classes.join(", "))}${m.bundled ? " · comes with the app" : ""}</span></div>
      ${STATE.extra_model === m.path ? `<span class="chip">In use</span>` : `<button class="btn" data-xuse="${esc(m.path)}">Use this</button>`}${m.bundled ? "" : `<button class="btn danger" data-rm="${esc(m.path)}">Remove</button>`}</div>`).join("") || `<p class="muted" style="margin:0">Not included in this copy of the app. If you've been sent the MegaDetector file, add it here.</p>`}</div>
    <div class="row">${web ? `<input type="file" id="xmodel-file" accept=".onnx,.zip"><button class="btn" id="xmodel-up">Add MegaDetector</button>` : `<button class="btn" id="xmodel-pick">Add MegaDetector…</button>`}</div>
  </section>
  <section class="card"><h2>Camera locations</h2>
    <p class="muted" style="margin:0">Used when you export for ArcGIS: every sighting gets its camera's coordinates. The name must match the camera name in your scans (the folder name, unless you typed another). Coordinates are decimal degrees (WGS84), e.g. 50.6890 and -1.9660. In Google Maps, right-click the camera's spot and click the numbers to copy them. Changes apply to the next export; there's no need to rescan.</p>
    ${missingSeen.length ? `<p class="note" style="margin:0">Cameras in your scans with no location yet: <b>${esc(missingSeen.join(", "))}</b>. They're listed below; fill in their coordinates and save.</p>` : ""}
    <table class="cams"><thead><tr><th>Camera name</th><th>Latitude</th><th>Longitude</th><th>Note</th><th></th></tr></thead><tbody id="cams"></tbody></table>
    <div class="row"><button class="btn" id="cam-add">Add a camera</button><button class="btn primary" id="cam-save">Save locations</button></div>
  </section>
  <section class="card"><h2>About</h2><p class="muted" style="margin:0">Squirrel Scanner · open source under the AGPL-3.0 licence. Your files ${web ? "are only kept on the server for your own session" : "never leave this computer"}.</p></section>`;
  const rows = $("#cams");
  const addRow = (n = "", c = {}) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td><input type="text" value="${esc(n)}" placeholder="CAM03"></td><td><input type="text" inputmode="decimal" value="${esc(c.lat ?? "")}" placeholder="50.6890"></td><td><input type="text" inputmode="decimal" value="${esc(c.lon ?? "")}" placeholder="-1.9660"></td><td><input type="text" value="${esc(c.note || "")}" placeholder="e.g. feeder by the path"></td><td><button class="btn danger" aria-label="Remove camera">✕</button></td>`;
    $("button", tr).onclick = () => tr.remove();
    const [, lat, lon] = $$("input", tr);
    lat.addEventListener("paste", (e) => {   // pasting "50.6890, -1.9660" from Google Maps fills both boxes
      const txt = (e.clipboardData || window.clipboardData).getData("text");
      const m = txt.match(/(-?\d+(?:\.\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?)/);
      if (m) { e.preventDefault(); lat.value = m[1]; lon.value = m[2]; }
    });
    rows.appendChild(tr);
  };
  cams.forEach(([n, c]) => addRow(n, c));
  missingSeen.filter((n) => !(STATE.cameras || {})[n]).forEach((n) => addRow(n, {}));
  if (!rows.children.length) addRow();
  $("#cam-add").onclick = () => addRow();
  $("#cam-save").onclick = async () => {
    const out = {};
    $$("tr", rows).forEach((tr) => { const [n, la, lo, note] = $$("input", tr).map((i) => i.value.trim()); if (n) out[n] = { lat: la, lon: lo, note }; });
    try { await api("/api/settings", { json: { cameras: out } }); toast("Camera locations saved"); } catch (e) { toast(e.message); }
  };
  $$("[data-use]").forEach((b) => b.onclick = async () => { await api("/api/settings", { json: { active_model: b.dataset.use } }); route(); });
  $$("[data-xuse]").forEach((b) => b.onclick = async () => { await api("/api/settings", { json: { extra_model: b.dataset.xuse } }); route(); });
  $$("[data-rm]").forEach((b) => b.onclick = async () => { await api("/api/models/remove", { json: { path: b.dataset.rm } }); route(); });
  const addPath = async (role) => { const r = await api("/api/pick", { json: { kind: "model" } }); if (!r.path) return; try { await api("/api/models/add", { json: { path: r.path, role } }); toast("Model added"); route(); } catch (e) { toast(e.message); } };
  const addUpload = async (input, role) => { const f = $(input).files[0]; if (!f) return toast("Choose the model file first"); const fd = new FormData(); fd.append("file", f); fd.append("role", role); try { await api("/api/models/add", { method: "POST", body: fd }); toast("Model added"); route(); } catch (e) { toast(e.message); } };
  if (web) { $("#model-up").onclick = () => addUpload("#model-file", "main"); $("#xmodel-up").onclick = () => addUpload("#xmodel-file", "extra"); }
  else { $("#model-pick").onclick = () => addPath("main"); $("#xmodel-pick").onclick = () => addPath("extra"); }
};

route();
