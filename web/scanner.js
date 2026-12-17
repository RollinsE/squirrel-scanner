// Squirrel Scanner in the browser: the same detection, tracking and decision rules as the desktop
// app (app/engine), running the ONNX model with ONNX Runtime Web. Files never leave the computer.

export const LEVELS = {            // [confident, check]
  strict: [0.60, 0.45],
  balanced: [0.45, 0.30],
  loose: [0.30, 0.20],
};
const SAMPLE_FPS = { quick: 2, all: 4, track: 8 };
const DENSE_START_S = 1.5;         // the first 1.5 s of every video is checked more closely...
const DENSE_START_FPS = 10;        // ...because many visits are over in under a second
const ONE_FRAME_MIN = 0.70;        // a sighting seen in one frame only needs this to count
const NMS_IOU = 0.6;
const CLOSE_AREA = 0.08;           // a box this big (share of the picture)...
const CLOSE_SMEAR = 0.15;          // ...this much blurrier than the rest is something against the lens,
const CLOSE_SHARPNESS = 0.5;       // ...or this much if it also runs into the edge of the frame
const CLOSE_EDGE = 0.04;
const CLOSE_KEEP_CONF = 0.90;      // never dropped when the model is this sure

const FRIENDLY = { red: "Red squirrel", grey: "Grey squirrel", gray: "Grey squirrel", marten: "Pine marten", person: "Person" };
const COLOURS = { target: "#F07A40", check: "#F2C14E", other: "#5B9BD5" };
export const friendly = (n) => FRIENDLY[String(n).toLowerCase()] || (String(n).charAt(0).toUpperCase() + String(n).slice(1).replace(/_/g, " "));

// ---------------------------------------------------------------- model

/** Names and input size from an Ultralytics ONNX file's metadata (protobuf, read by hand). */
export function readModelInfo(buf) {
  const b = new Uint8Array(buf);
  let p = 0;
  const varint = () => { let x = 0, s = 0, c; do { c = b[p++]; x += (c & 0x7f) * 2 ** s; s += 7; } while (c & 0x80); return x; };
  const text = (a, z) => new TextDecoder().decode(b.subarray(a, z));
  const meta = {};
  while (p < b.length) {
    const key = varint(), field = Math.floor(key / 8), wire = key & 7;
    if (wire === 0) { varint(); continue; }
    if (wire === 1) { p += 8; continue; }
    if (wire === 5) { p += 4; continue; }
    if (wire !== 2) break;
    const len = varint(), end = p + len;
    if (field === 14) {              // metadata_props: { key = 1, value = 2 }
      let k = "", v = "";
      while (p < end) {
        const kk = varint(), l = varint();
        if ((kk >> 3) === 1) k = text(p, p + l); else if ((kk >> 3) === 2) v = text(p, p + l);
        p += l;
      }
      meta[k] = v;
    }
    p = end;
  }
  const names = {};
  for (const m of (meta.names || "").matchAll(/(\d+)\s*:\s*['"]([^'"]+)['"]/g)) names[+m[1]] = m[2];
  const sz = (meta.imgsz || "").match(/\d+/g);
  return {
    names: Object.keys(names).length ? names : { 0: "red" },
    imgsz: sz ? [+sz[0], +(sz[1] || sz[0])] : [640, 640],
    date: (meta.date || "").slice(0, 10),
    description: meta.description || "",
  };
}

export class Detector {
  /** run(data: Float32Array, dims) -> {data, dims}; ONNX Runtime Web in the page, or a test stand-in. */
  constructor(info, run) { this.info = info; this.run = run; this.names = info.names; [this.h, this.w] = info.imgsz; }

  static async load(buf, ort, checks = []) {
    const info = readModelInfo(buf);
    // The graphics card (WebGPU) is much faster, but on some cards it gives the model wrong answers.
    // Each engine is first run on pictures whose scores are known (from the desktop app's engine);
    // the first that gets them right is used. Otherwise the CPU (WebAssembly), which is exact but slower.
    const [h, w] = info.imgsz;
    let found = null;
    for (const ep of ["webgpu", "wasm"]) {
      try {
        const s = await ort.InferenceSession.create(buf, { executionProviders: [ep] });
        await s.run({ [s.inputNames[0]]: new ort.Tensor("float32", new Float32Array(3 * h * w), [1, 3, h, w]) });
        const det = new Detector({ ...info, backend: ep }, async (data, dims) => {
          const res = await s.run({ [s.inputNames[0]]: new ort.Tensor("float32", data, dims) });
          return { data: res[s.outputNames[0]].data, dims: res[s.outputNames[0]].dims };
        });
        det.info.check = await det.selfCheck(checks);
        if (found && found.release) await found.release();
        found = det; det.release = () => s.release();
        if (det.info.check !== "failed") break;
        console.warn(`Squirrel Scanner: ${ep} gave the wrong answers on the check pictures.`);
      } catch (e) { if (ep === "wasm" && !found) throw e; }
    }
    return found;
  }

  /** Run the model on the check pictures and compare with the scores they should get. */
  async selfCheck(checks) {
    if (!checks || !checks.length) return "skipped";
    const canvas = document.createElement("canvas");
    for (const c of checks) {
      const img = await createImageBitmap(await (await fetch(c.image)).blob(),
        { colorSpaceConversion: "none", premultiplyAlpha: "none" });
      const { data } = this.prepare(img, img.width, img.height, canvas);     // already model-sized
      const got = {};
      for (const d of this.decode(await this.run(data, [1, 3, this.h, this.w]), 0.05, 1, 0, 0, this.w, this.h))
        got[d.name] = Math.max(got[d.name] || 0, d.conf);
      for (const name of new Set([...Object.keys(got), ...Object.keys(c.scores)]))
        if (Math.abs((got[name] || 0) - (c.scores[name] || 0)) > 0.1) return "failed";
    }
    return "passed";
  }

  /** Letterbox a drawable (video frame, image) into the model's input, as Ultralytics does. */
  prepare(source, sw, sh, canvas) {
    const r = Math.min(this.h / sh, this.w / sw);
    const nw = Math.round(sw * r), nh = Math.round(sh * r);
    const left = (this.w - nw) / 2, top = (this.h - nh) / 2;
    canvas.width = this.w; canvas.height = this.h;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "rgb(114,114,114)";
    ctx.fillRect(0, 0, this.w, this.h);
    ctx.imageSmoothingQuality = "medium";
    ctx.drawImage(source, Math.round(left - 0.1), Math.round(top - 0.1), nw, nh);
    const px = ctx.getImageData(0, 0, this.w, this.h).data, n = this.w * this.h;
    const data = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {
      data[i] = px[4 * i] / 255; data[n + i] = px[4 * i + 1] / 255; data[2 * n + i] = px[4 * i + 2] / 255;
    }
    return { data, r, padx: left, pady: top };
  }

  async detect(source, sw, sh, conf, canvas) {
    const { data, r, padx, pady } = this.prepare(source, sw, sh, canvas);
    const out = await this.run(data, [1, 3, this.h, this.w]);
    return mergeSplitBoxes(this.decode(out, conf, r, padx, pady, sw, sh));
  }

  decode(out, conf, r, padx, pady, w, h) {
    const d = out.dims.length === 3 ? out.dims.slice(1) : out.dims, a = out.data;
    let cands = [];
    if (d[1] === 6 && d[0] !== 6) {                            // end-to-end: N x 6
      for (let i = 0; i < d[0]; i++) {
        const o = i * 6;
        if (a[o + 4] >= conf) cands.push({ box: [a[o], a[o + 1], a[o + 2], a[o + 3]], conf: a[o + 4], cls: Math.round(a[o + 5]) });
      }
    } else {                                                   // raw head: (4 + nc) x N, needs NMS
      const nc = Object.keys(this.names).length, ch = 4 + nc;
      const transposed = d[0] === ch, n = transposed ? d[1] : d[0];
      const at = (row, c) => transposed ? a[c * n + row] : a[row * ch + c];
      const raw = [];
      for (let i = 0; i < n; i++) {
        let best = -1, cls = 0;
        for (let c = 0; c < nc; c++) { const s = at(i, 4 + c); if (s > best) { best = s; cls = c; } }
        if (best < conf) continue;
        const cx = at(i, 0), cy = at(i, 1), bw = at(i, 2), bh = at(i, 3);
        raw.push({ box: [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], conf: best, cls });
      }
      for (const c of new Set(raw.map((x) => x.cls))) cands.push(...nms(raw.filter((x) => x.cls === c), NMS_IOU));
      cands.sort((x, y) => y.conf - x.conf);
    }
    const clip = (v, hi) => Math.min(Math.max(v, 0), hi);
    const dets = [];
    for (const c of cands) {
      const x1 = clip((c.box[0] - padx) / r, w), y1 = clip((c.box[1] - pady) / r, h);
      const x2 = clip((c.box[2] - padx) / r, w), y2 = clip((c.box[3] - pady) / r, h);
      if (x2 - x1 < 2 || y2 - y1 < 2) continue;
      dets.push({ box: [x1, y1, x2, y2], conf: c.conf, cls: c.cls, name: this.names[c.cls] ?? String(c.cls) });
    }
    return dets;
  }
}

function area(b) { return Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]); }
function overlap(a, b) {
  return Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
}
export function iou(a, b) { const i = overlap(a, b), u = area(a) + area(b) - i; return u > 0 ? i / u : 0; }

/** Greedy NMS; also drops a weaker box lying mostly inside a stronger one. */
function nms(dets, thr) {
  const order = [...dets].sort((x, y) => y.conf - x.conf), keep = [];
  while (order.length) {
    const d = order.shift();
    keep.push(d);
    for (let k = order.length - 1; k >= 0; k--) {
      const i = overlap(d.box, order[k].box);
      const u = area(d.box) + area(order[k].box) - i;
      if (i / (u + 1e-9) >= thr || i / (area(order[k].box) + 1e-9) >= 0.85) order.splice(k, 1);
    }
  }
  return keep;
}

/** Join the top and bottom halves of one stretched-out animal that got two boxes. */
function mergeSplitBoxes(dets) {
  const out = [...dets];
  for (let again = true; again;) {
    again = false;
    for (let i = 0; i < out.length && !again; i++) for (let j = i + 1; j < out.length && !again; j++) {
      const a = out[i], b = out[j];
      if (a.cls !== b.cls) continue;
      const [ax1, ay1, ax2, ay2] = a.box, [bx1, by1, bx2, by2] = b.box;
      const aw = ax2 - ax1, ah = ay2 - ay1, bw = bx2 - bx1, bh = by2 - by1;
      const xo = Math.min(ax2, bx2) - Math.max(ax1, bx1), yo = Math.min(ay2, by2) - Math.max(ay1, by1);
      const u = [Math.min(ax1, bx1), Math.min(ay1, by1), Math.max(ax2, bx2), Math.max(ay2, by2)];
      const uw = u[2] - u[0], uh = u[3] - u[1];
      if (xo >= 0.6 * Math.min(aw, bw) && yo >= -0.1 * Math.min(ah, bh) && yo < 0.5 * Math.min(ah, bh)
          && 2 * uw <= uh && uh <= 4 * uw && Math.min(a.conf, b.conf) < 0.5) {
        const k = a.conf >= b.conf ? a : b;
        out[i] = { ...k, conf: Math.max(a.conf, b.conf), box: u };
        out.splice(j, 1);
        again = true;
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------- tracking

function centreDistance(a, b) {
  const ax = (a[0] + a[2]) / 2, ay = (a[1] + a[3]) / 2, bx = (b[0] + b[2]) / 2, by = (b[1] + b[3]) / 2;
  const diag = Math.max(Math.hypot(a[2] - a[0], a[3] - a[1]), Math.hypot(b[2] - b[0], b[3] - b[1]), 1);
  return Math.hypot(ax - bx, ay - by) / diag;
}

class Tracker {
  constructor(maxGap) { this.maxGap = maxGap; this.active = []; this.done = []; this.next = 1; }
  update(t, dets) {
    const pairs = [];
    this.active.forEach((tr, ti) => dets.forEach((d, di) => {
      const last = tr.points[tr.points.length - 1].box, ov = iou(last, d.box), dist = centreDistance(last, d.box);
      if (ov >= 0.15 || dist <= 1.2) pairs.push([ov - 0.1 * dist, ti, di]);
    }));
    pairs.sort((x, y) => y[0] - x[0]);
    const usedT = new Set(), usedD = new Set(), seen = [];
    for (const [, ti, di] of pairs) {
      if (usedT.has(ti) || usedD.has(di)) continue;
      usedT.add(ti); usedD.add(di);
      this.active[ti].points.push(point(t, dets[di]));
      seen.push(this.active[ti]);
    }
    dets.forEach((d, di) => {
      if (usedD.has(di)) return;
      const tr = { id: this.next++, points: [point(t, d)] };
      this.active.push(tr); seen.push(tr);
    });
    this.active = this.active.filter((tr) => {
      if (seen.includes(tr) || t - tr.points[tr.points.length - 1].t <= this.maxGap) return true;
      this.done.push(tr); return false;
    });
    return seen;
  }
  close() { return [...this.done, ...this.active].sort((a, b) => a.points[0].t - b.points[0].t); }
}
const point = (t, d) => ({ t, box: d.box.map((v) => Math.round(v * 10) / 10), conf: d.conf, name: d.name, ...(d.blur ? { blur: true } : {}) });

/** Variance of the Laplacian of a grey image region: how much fine detail it has. */
function sharpness(g, W, x1, y1, x2, y2) {
  let n = 0, sum = 0, sq = 0;
  for (let y = Math.max(1, y1); y < y2 - 1; y++) for (let x = Math.max(1, x1); x < x2 - 1; x++) {
    const i = y * W + x, v = g[i - W] + g[i + W] + g[i - 1] + g[i + 1] - 4 * g[i];
    n++; sum += v; sq += v * v;
  }
  return n > 100 ? sq / n - (sum / n) ** 2 : 0;
}

/** Flag big, smeared boxes: a hand, glove or face against the lens rather than an animal. */
function markCloseUps(source, sw, sh, dets, canvas) {
  const big = dets.filter((d) => (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]) >= CLOSE_AREA * sw * sh);
  if (!big.length) return;
  const H = 360, W = Math.max(1, Math.round(sw * H / sh)), k = H / sh;
  canvas.width = W; canvas.height = H;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, W, H);
  const px = ctx.getImageData(0, 0, W, H).data, g = new Float32Array(W * H);
  for (let i = 0; i < W * H; i++) g[i] = 0.299 * px[4 * i] + 0.587 * px[4 * i + 1] + 0.114 * px[4 * i + 2];
  const whole = sharpness(g, W, 0, 0, W, H);
  for (const d of big) {
    const [x1, y1, x2, y2] = d.box.map((v) => Math.round(v * k));
    const inside = sharpness(g, W, x1, y1, Math.min(x2, W), Math.min(y2, H));
    const atEdge = Math.min(d.box[0], d.box[1], sw - d.box[2], sh - d.box[3]) < CLOSE_EDGE * Math.max(sw, sh);
    if (inside < CLOSE_SMEAR * whole || (atEdge && inside < CLOSE_SHARPNESS * whole)) d.blur = true;
  }
}

function summarise(tr) {
  const votes = {};
  for (const p of tr.points) votes[p.name] = (votes[p.name] || 0) + p.conf;
  const name = Object.keys(votes).sort((a, b) => votes[b] - votes[a])[0];
  const confs = tr.points.map((p) => p.conf);
  return { name, hits: tr.points.length, best: Math.max(...confs), mean: confs.reduce((s, c) => s + c, 0) / confs.length };
}

/** Is this track a sighting that counts, or one for a person to check (and why)? */
function verdict(tr, level) {
  const [confident, check] = LEVELS[level];
  const s = summarise(tr);
  const pts = tr.points.filter((p) => p.conf >= check);
  const use = pts.length ? pts : tr.points;
  if (2 * use.filter((p) => p.blur).length >= use.length)
    return [false, s.best < CLOSE_KEEP_CONF ? "too close to the lens" : "very close to the camera"];
  if (s.best < confident || s.mean < check) return [false, ""];
  if (s.hits === 1 && s.best < Math.max(ONE_FRAME_MIN, confident + 0.15)) return [false, "one frame only"];
  return [true, ""];
}

// ---------------------------------------------------------------- files

/** When the camera recorded the video, from the MP4 'mvhd' box (null if it isn't there). */
export async function recordingTime(file) {
  if (!/\.(mp4|mov|m4v)$/i.test(file.name)) return null;
  const read = async (pos, n) => new DataView(await file.slice(pos, pos + n).arrayBuffer());
  async function walk(start, end, path) {
    let pos = start;
    while (pos + 8 <= end) {
      const h = await read(pos, 16);
      let size = h.getUint32(0), hdr = 8;
      const kind = String.fromCharCode(h.getUint8(4), h.getUint8(5), h.getUint8(6), h.getUint8(7));
      if (size === 1) { size = Number(h.getBigUint64(8)); hdr = 16; } else if (size === 0) size = end - pos;
      if (size < hdr) return null;
      if (kind === path[0]) {
        if (path.length > 1) return walk(pos + hdr, pos + size, path.slice(1));
        const body = await read(pos + hdr, 20);
        const secs = body.getUint8(0) === 1 ? Number(body.getBigUint64(4)) : body.getUint32(4);
        if (!secs) return null;
        const d = new Date(Date.UTC(1904, 0, 1) + secs * 1000);    // camera local time, stored as is
        return d.getUTCFullYear() >= 2000 ? d : null;
      }
      pos += size;
    }
    return null;
  }
  try { return await walk(0, file.size, ["moov", "mvhd"]); } catch { return null; }
}

/** Wait for a media event. Browsers hold back videos in a tab that isn't showing, so only time
 * with the tab visible counts towards the limit; a real decoding error fails straight away. */
const waitFor = (el, ev, ms = 15000) => new Promise((ok, fail) => {
  let waited = 0;
  const done = (f) => { clearInterval(tick); el.removeEventListener(ev, h); el.removeEventListener("error", bad); f(); };
  const h = () => done(ok);
  const bad = () => done(() => {
    const m = el.error, why = { 2: "a network error", 3: "the video couldn't be decoded", 4: "this browser can't play this video format" };
    fail(new Error((m && why[m.code]) || "the browser couldn't open it") );
  });
  const tick = setInterval(() => {
    if (!document.hidden) waited += 250;
    if (waited >= ms) done(() => fail(new Error("timed out")));
  }, 250);
  el.addEventListener(ev, h); el.addEventListener("error", bad);
});

const isoLocal = (d) => d ? d.toISOString().slice(0, 19) : null;   // camera time, kept as written

/** Infrared night footage is (almost) black and white. */
function isNight(source, w, h, canvas) {
  canvas.width = 64; canvas.height = 36;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(source, 0, 0, 64, 36);
  const px = ctx.getImageData(0, 0, 64, 36).data;
  let sat = 0;
  for (let i = 0; i < px.length; i += 4) {
    const mx = Math.max(px[i], px[i + 1], px[i + 2]), mn = Math.min(px[i], px[i + 1], px[i + 2]);
    sat += mx ? 255 * (mx - mn) / mx : 0;
  }
  return sat / (64 * 36) < 18;
}

/** A picture of the moment a sighting was surest, with its boxes, for the review queue. */
function snapshot(frameCanvas, scale, boxes, target, confident) {
  const c = frameCanvas, ctx = c.getContext("2d");
  const lw = Math.max(2, Math.round(c.height / 300));
  ctx.font = `600 ${Math.max(14, Math.round(c.height / 22))}px sans-serif`;
  ctx.textBaseline = "bottom";
  for (const b of boxes) {
    const col = b.name !== target ? COLOURS.other : b.conf >= confident ? COLOURS.target : COLOURS.check;
    const [x1, y1, x2, y2] = b.box.map((v) => v * scale);
    ctx.lineWidth = lw; ctx.strokeStyle = col; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = `${friendly(b.name)} #${b.id} ${Math.round(b.conf * 100)}%`;
    const th = Math.max(18, Math.round(c.height / 17)), tw = ctx.measureText(label).width + 10;
    const ty = y1 - th > 0 ? y1 : y1 + th;
    ctx.fillStyle = col; ctx.fillRect(x1, ty - th, tw, th);
    ctx.fillStyle = "#141414"; ctx.fillText(label, x1 + 4, ty - 2);
  }
  return new Promise((ok) => c.toBlob((blob) => ok(blob ? URL.createObjectURL(blob) : null), "image/jpeg", 0.85));
}

function frameCopy(source, w, h) {
  const scale = Math.min(1, 960 / w), c = document.createElement("canvas");
  c.width = Math.round(w * scale); c.height = Math.round(h * scale);
  c.getContext("2d").drawImage(source, 0, 0, c.width, c.height);
  return { canvas: c, scale };
}

/**
 * Scan one video file. Frames are taken by seeking a hidden <video>. Returns the file's result in
 * the same shape as the desktop app's. onProgress(fraction) is called as it goes; shouldStop() cancels.
 */
export async function scanVideo(file, det, { mode, level, target, camera }, onProgress, shouldStop) {
  const [confident, check] = LEVELS[level];
  let video = null;
  const url = URL.createObjectURL(file);
  const rec = await recordingTime(file);
  const item = { name: file.name, file: file.name, kind: "video", camera, url, sightings: [], tracks: [], counts: {},
    datetime: isoLocal(rec), time_source: rec ? "camera" : "unknown", status: "empty" };
  try {
    for (let attempt = 1; ; attempt++) {              // a video that won't open is tried once more, on a fresh player
      video = document.createElement("video");
      video.muted = true; video.preload = "auto"; video.playsInline = true; video.src = url;
      try { await waitFor(video, "loadedmetadata", 30000); break; }
      catch (e) {
        video.removeAttribute("src"); video.load();
        if (attempt === 2) throw new Error(e.message === "timed out" ? "the video took too long to open" : e.message);
        await new Promise((r) => setTimeout(r, 1000));
      }
    }
    if (!video.videoWidth) throw new Error("this browser can't play this video format");
    const dur = video.duration, w = video.videoWidth, h = video.videoHeight;
    Object.assign(item, { duration: dur, width: w, height: h });
    const fps = SAMPLE_FPS[mode];
    item.sample_fps = fps;
    const times = [];
    for (let t = 0; t < Math.min(DENSE_START_S, dur); t += 1 / DENSE_START_FPS) times.push(t);
    for (let t = DENSE_START_S; t < dur; t += 1 / fps) times.push(t);
    const tracker = new Tracker(Math.max(1.5, 3 / fps));
    const canvas = document.createElement("canvas");
    const best = {};                       // track id -> {conf, frame, boxes}
    let nightVotes = 0, sampled = 0;
    for (const [k, t] of times.entries()) {
      if (shouldStop()) return null;
      video.currentTime = Math.min(t, Math.max(0, dur - 0.05));
      try { await waitFor(video, "seeked"); } catch { continue; }
      if (sampled++ < 3) nightVotes += isNight(video, w, h, canvas);
      const dets = await det.detect(video, w, h, check, canvas);
      markCloseUps(video, w, h, dets, canvas);
      const seen = tracker.update(t, dets);
      const live = {};
      for (const tr of seen) {
        const p = tr.points[tr.points.length - 1];
        if (p.conf >= check && !p.blur) live[p.name] = (live[p.name] || 0) + 1;
      }
      for (const [n, c] of Object.entries(live)) item.counts[n] = Math.max(item.counts[n] || 0, c);
      const boxes = seen.map((tr) => ({ ...tr.points[tr.points.length - 1], id: tr.id }));
      for (const tr of seen) {
        const p = tr.points[tr.points.length - 1];
        if (!best[tr.id] || p.conf > best[tr.id].conf) best[tr.id] = { conf: p.conf, frame: frameCopy(video, w, h), boxes };
      }
      onProgress((k + 1) / times.length, item.counts);
      if (mode === "quick" && seen.some((tr) => summarise(tr).name === target && verdict(tr, level)[0])) { item.stopped_early = true; break; }
    }
    item.night = nightVotes >= 2;
    for (const tr of tracker.close()) {
      const s = summarise(tr), [ok, why] = verdict(tr, level);
      if (why === "too close to the lens") continue;     // a hand, face or clothing during set-up: not a sighting
      item.tracks.push({ id: tr.id, name: s.name, points: tr.points });
      const b = best[tr.id];
      item.sightings.push({ id: `${file.name}#${tr.id}`, track: tr.id, name: s.name, start: tr.points[0].t,
        end: tr.points[tr.points.length - 1].t, best_conf: s.best, mean_conf: s.mean, confident: ok,
        ...(why ? { note: why } : {}), review: null,
        snapshot: b ? await snapshot(b.frame.canvas, b.frame.scale, b.boxes, target, confident) : null });
    }
    item.status = fileStatus(item, target);
  } catch (e) {
    item.status = "error"; item.error = e.message;
  } finally {
    if (video) { video.removeAttribute("src"); video.load(); }
  }
  return item;
}

export async function scanPhoto(file, det, { level, target, camera }) {
  const [confident, check] = LEVELS[level];
  const url = URL.createObjectURL(file);
  // a photo file's own date is usually when it was copied, not taken
  const item = { name: file.name, file: file.name, kind: "photo", camera, url, sightings: [], tracks: [], counts: {},
    datetime: null, time_source: "unknown", status: "empty" };
  try {
    const img = await createImageBitmap(file, { imageOrientation: "from-image" });
    Object.assign(item, { width: img.width, height: img.height });
    const canvas = document.createElement("canvas");
    const dets = await det.detect(img, img.width, img.height, check, canvas);
    markCloseUps(img, img.width, img.height, dets, canvas);
    item.night = isNight(img, img.width, img.height, canvas);
    const boxes = dets.filter((d) => !d.blur || d.conf >= CLOSE_KEEP_CONF).map((d, i) => ({ ...d, id: i + 1 }));   // against the lens: not a sighting
    for (const b of boxes) {
      item.counts[b.name] = (item.counts[b.name] || 0) + 1;
      item.tracks.push({ id: b.id, name: b.name, points: [point(0, b)] });
      const f = frameCopy(img, img.width, img.height);
      item.sightings.push({ id: `${file.name}#${b.id}`, track: b.id, name: b.name, start: 0, end: 0, box: b.box,
        best_conf: b.conf, mean_conf: b.conf, confident: b.conf >= confident && !b.blur,
        ...(b.blur ? { note: "too close to the lens" } : {}), review: null,
        snapshot: await snapshot(f.canvas, f.scale, boxes, target, confident) });
    }
    item.status = fileStatus(item, target);
  } catch (e) {
    item.status = "error"; item.error = "couldn't open this picture";
  }
  return item;
}

/** A file's result after review: confirmed sightings count, rejected ones don't. */
export function fileStatus(item, target) {
  if (item.status === "error") return "error";
  const kept = item.sightings.filter((x) => x.review !== "no").map((x) => [x.name, x.review === "yes" || x.confident]);
  const sure = kept.filter(([, ok]) => ok).map(([n]) => n);
  if (sure.includes(target)) return target;
  if (kept.some(([n]) => n === target)) return "check";
  if (sure.length) return sure[0];
  return kept.length ? "check" : "empty";
}

/** Boxes at time t, moved smoothly between checked frames (what playback draws). */
export function boxesAt(tracks, t, fps) {
  const hold = 1.5 / Math.max(fps || 4, 0.5), out = [];
  for (const tr of tracks) {
    const pts = tr.points;
    if (!pts.length || t < pts[0].t - hold || t > pts[pts.length - 1].t + hold) continue;
    let prev = null, next = null;
    for (const p of pts) { if (p.t <= t) prev = p; if (p.t >= t && !next) next = p; }
    let box, conf;
    if (prev && next && next !== prev && next.t - prev.t <= 3 * hold) {
      const f = (t - prev.t) / (next.t - prev.t);
      box = prev.box.map((v, i) => v + (next.box[i] - v) * f); conf = prev.conf + (next.conf - prev.conf) * f;
    } else {
      const p = prev || next;
      if (Math.abs(p.t - t) > hold) continue;
      box = p.box; conf = p.conf;
    }
    out.push({ id: tr.id, name: tr.name, box, conf });
  }
  return out;
}
