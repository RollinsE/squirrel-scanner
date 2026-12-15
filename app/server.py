"""Squirrel Scanner app: a small local web server behind the app's screens.

Runs in two ways:

* desktop (default): on the user's own computer; scans folders in place and can
  open folders in Explorer. The launcher shows it in its own window.
* web (`--web` or SQUIRREL_WEB=1): hosted online; people upload files, each
  browser gets its own space, and results come back as a download.
"""
from __future__ import annotations

import csv
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("OPENCV_LOG_LEVEL", "OFF")
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory

from .engine.detector import OnnxDetector, read_model_info, unpack_model_zip
from .report import _status_label, duration_text, report_html, scan_summary
from .engine.scanner import (LEVELS, PHOTO_EXTS, SAMPLE_FPS, VIDEO_EXTS, Controls, Scanner, ScanSettings, open_video,
                             estimate_seconds, final_status, folder_summary, friendly_name, sort_files)

APP_NAME = "Squirrel Scanner"
WEB = os.environ.get("SQUIRREL_WEB") == "1"
MAX_UPLOAD_MB = int(os.environ.get("SQUIRREL_MAX_UPLOAD_MB", "500"))


def resource_dir() -> Path:
    """Where bundled files live (inside the .exe when frozen)."""
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))


def data_dir() -> Path:
    if WEB:
        import tempfile                    # /tmp on the server; the Temp folder when tried on Windows
        d = Path(os.environ.get("SQUIRREL_DATA", Path(tempfile.gettempdir()) / "squirrel_scanner"))
    elif os.name == "nt":
        d = Path(os.environ.get("APPDATA", Path.home())) / "SquirrelScanner"
    else:
        d = Path.home() / ".squirrel_scanner"
    d.mkdir(parents=True, exist_ok=True)
    return d


STATIC = resource_dir() / "app" / "static"


# --------------------------------------------------------------------------- #
# Settings (remembered between sessions)
# --------------------------------------------------------------------------- #
DEFAULTS: Dict[str, Any] = {
    "last": {"mode": "track", "level": "balanced", "save_clips": True, "blur_people": True,
             "sort_when_done": False, "other_species": False, "folder": "", "out_dir": ""},
    "cameras": {},          # name -> {"lat": .., "lon": .., "note": ..}
    "models": [],           # [{"path", "role": "main"|"extra"}]
    "active_model": None,
    "extra_model": None,
    "scans": [],            # [{"id", "out_dir", "folder", "camera", "started", "mode"}]
    "speed": None,          # measured seconds per frame on this computer
}


class Store:
    def __init__(self, root: Path):
        self.root = root
        self.path = root / "settings.json"
        self.lock = threading.Lock()
        self.data = json.loads(json.dumps(DEFAULTS))
        if self.path.exists():
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                for k, v in saved.items():
                    if isinstance(v, dict) and isinstance(self.data.get(k), dict):
                        self.data[k].update(v)
                    else:
                        self.data[k] = v
            except Exception:
                pass

    def save(self) -> None:
        with self.lock:
            tmp = self.path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=1)
            os.replace(tmp, self.path)


# --------------------------------------------------------------------------- #
# Scan jobs
# --------------------------------------------------------------------------- #
class Job:
    def __init__(self, scan_id: str, settings: ScanSettings):
        self.id = scan_id
        self.settings = settings
        self.controls = Controls()
        self.status = "starting"
        self.total = 0
        self.done = 0
        self.current = ""
        self.started = time.time()
        self.elapsed = 0.0
        self.counts: Dict[str, int] = {}
        self.fraction = 0.0                      # how far through the current file
        self.feed: deque = deque(maxlen=300)
        self.log: deque = deque(maxlen=2000)
        self.error: Optional[str] = None
        self.thread: Optional[threading.Thread] = None

    def on_event(self, ev: Dict) -> None:
        t = ev["type"]
        if t == "start":
            self.total = ev["total"]; self.status = "running"
        elif t == "progress":
            self.current = ev["current"]; self.elapsed = ev["elapsed"]; self.fraction = 0.0
        elif t == "file_progress":
            self.fraction = ev["fraction"]
            self.elapsed = time.time() - self.started
        elif t == "file_done":
            self.done = ev["done"]; self.elapsed = ev["elapsed"]
            st = ev["item"]["status"]
            self.counts[st] = self.counts.get(st, 0) + 1
        elif t == "feed":
            self.feed.appendleft(ev)
        elif t == "log":
            self.log.append(f"{ev['time']} | {ev['level']} | {ev['msg']}")
        elif t == "end":
            self.status = ev["status"]

    def snapshot(self) -> Dict:
        left = None
        progress = self.done + (self.fraction if self.done < self.total else 0)
        if progress > 0.3 and self.status in ("running", "paused"):
            left = (self.elapsed / progress) * (self.total - progress)
        return {"id": self.id, "status": "paused" if self.controls.pause.is_set() and self.status == "running"
                else self.status, "total": self.total, "done": self.done, "current": self.current,
                "elapsed": round(self.elapsed, 1), "seconds_left": round(left, 0) if left is not None else None,
                "progress": round(progress, 3), "counts": self.counts, "feed": list(self.feed)[:60], "log": list(self.log)[-200:],
                "error": self.error, "camera": self.settings.camera, "mode": self.settings.mode,
                "level": self.settings.level, "folder": self.settings.folder}


class AppState:
    def __init__(self):
        self.store = Store(data_dir())
        self.jobs: Dict[str, Job] = {}            # scan id -> job (web: several, one per browser)
        self.owner: Dict[str, str] = {}           # scan id -> browser session (web)
        self.detectors: Dict[str, OnnxDetector] = {}
        self.det_lock = threading.Lock()
        self.bundled = bundled_models()

    # ------------------------------------------------------------- models
    def model_list(self) -> List[Dict]:
        seen, out = set(), []
        entries = [{"path": str(p), "role": "extra" if is_megadetector(p) else "main", "bundled": True}
                   for p in self.bundled] + self.store.data["models"]
        for m in entries:
            p = m["path"]
            if p in seen or not os.path.exists(p):
                continue
            seen.add(p)
            try:
                info = read_model_info(p)
            except Exception as e:
                info = {"file": os.path.basename(p), "names": {}, "error": str(e)}
            out.append({**m, "file": info.get("file"), "classes": [friendly_name(n) for n in info.get("names", {}).values()],
                        "names": list(info.get("names", {}).values()), "date": info.get("date", ""),
                        "error": info.get("error")})
        return out

    def active_model_path(self) -> Optional[str]:
        models = [m for m in self.model_list() if m["role"] == "main" and not m.get("error")]
        want = self.store.data.get("active_model")
        for m in models:
            if m["path"] == want:
                return want
        return models[0]["path"] if models else None

    def extra_model_path(self) -> Optional[str]:
        p = self.store.data.get("extra_model")
        if p and os.path.exists(p):
            return p
        built_in = [str(b) for b in self.bundled if is_megadetector(b)]   # shipped with the app
        return built_in[0] if built_in else None

    def detector(self, path: str) -> OnnxDetector:
        with self.det_lock:
            if path not in self.detectors:
                self.detectors[path] = OnnxDetector(path)
            return self.detectors[path]

    def speed(self) -> float:
        """Seconds per frame on this computer, measured once with the active model."""
        if self.store.data.get("speed"):
            return float(self.store.data["speed"])
        path = self.active_model_path()
        if not path:
            return 0.15
        import numpy as np
        det = self.detector(path)
        frame = np.full((720, 1280, 3), 90, np.uint8)
        det.detect(frame)
        t = time.time()
        for _ in range(3):
            det.detect(frame)
        sp = (time.time() - t) / 3
        self.store.data["speed"] = round(sp, 4)
        self.store.save()
        return sp


_STATE: Optional[AppState] = None


def S() -> AppState:
    """The app's state, created on first use (after --web has been read)."""
    global _STATE
    if _STATE is None:
        _STATE = AppState()
    return _STATE


app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


def session_id() -> str:
    return request.cookies.get("sid") or ""


@app.after_request
def _cookie(resp):
    if WEB and not request.cookies.get("sid"):
        resp.set_cookie("sid", uuid.uuid4().hex, httponly=True, samesite="Lax", max_age=7 * 24 * 3600)
    resp.headers["Cache-Control"] = "no-store" if request.path.startswith("/api/") else resp.headers.get("Cache-Control", "")
    return resp


def _scans_visible() -> List[Dict]:
    scans = S().store.data["scans"]
    if WEB:
        sid = session_id()
        scans = [s for s in scans if s.get("owner") == sid]
    return [s for s in scans if os.path.exists(os.path.join(s["out_dir"], "results.json"))]


def _scan(scan_id: str) -> Dict:
    for s in _scans_visible():
        if s["id"] == scan_id:
            return s
    abort(404)


_RESULTS_CACHE: Dict[str, Any] = {}


def bundled_models() -> List[Path]:
    """Models shipped in the app's models folder: .onnx files, plus any model .zip (MegaDetector as
    Microsoft publishes it), unpacked once into the app's own folder."""
    folder = resource_dir() / "models"
    if not folder.exists():
        return []
    found = sorted(folder.glob("*.onnx"))
    for z in sorted(folder.glob("*.zip")):
        dest = data_dir() / "models" / "from_zip"
        try:
            stem = z.stem.replace("camera_trap__detector__", "")
            target = dest / (stem + ".onnx")
            if not target.exists() or target.stat().st_mtime < z.stat().st_mtime:
                target = Path(unpack_model_zip(str(z), str(dest)))
            if target not in found:
                found.append(target)
        except Exception as e:
            print(f"could not unpack {z.name}: {e}", file=sys.stderr)
    return found


def is_megadetector(path) -> bool:
    n = os.path.basename(str(path)).lower()
    return "megadetector" in n or n.startswith(("md_v", "md-v")) or "mdv5" in n or "mdv6" in n


def _results(scan: Dict) -> Dict:
    """A scan's results (re-read only when the file has changed). Callers get their own copy."""
    p = os.path.join(scan["out_dir"], "results.json")
    st = os.stat(p)
    key = (st.st_mtime_ns, st.st_size)
    hit = _RESULTS_CACHE.get(p)
    if not hit or hit[0] != key:
        with open(p, "r", encoding="utf-8") as f:
            text = f.read()
        text = _fix_old_dates(p, text)
        st = os.stat(p)
        hit = ((st.st_mtime_ns, st.st_size), text)
        _RESULTS_CACHE[p] = hit
    return json.loads(hit[1])


def _fix_old_dates(path: str, text: str) -> str:
    """Older results files dated videos by the file's modified time (the copy or sync date). Re-read
    the camera's own recording time where the video is still there, once."""
    from .engine.scanner import video_time
    try:
        res = json.loads(text)
        if res.get("status") == "running":
            return text
        changed = False
        for f in res.get("files", []):
            if f.get("kind") == "video" and "time_source" not in f:
                dt, src = (None, "file date")
                if os.path.isfile(f.get("file", "")):
                    dt, src = video_time(Path(f["file"]))
                if src == "camera":
                    f["datetime"] = dt.isoformat(timespec="seconds")
                f["time_source"] = src
                changed = True
        if not changed:
            return text
        text = json.dumps(res, indent=1)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except Exception as e:  # never stop results opening over this
        print(f"could not update dates in {path}: {e}", file=sys.stderr)
    return text


def _write_results(scan: Dict, res: Dict) -> None:
    p = os.path.join(scan["out_dir"], "results.json")
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, p)


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/static/<path:name>")
def static_files(name):
    return send_from_directory(STATIC, name)


@app.get("/api/state")
def api_state():
    d = S().store.data
    path = S().active_model_path()
    model = None
    if path:
        try:
            info = read_model_info(path)
            model = {"path": path, "file": info["file"], "names": list(info["names"].values()),
                     "classes": [friendly_name(n) for n in info["names"].values()], "date": info.get("date", ""),
                     "target": "red" if "red" in info["names"].values() else list(info["names"].values())[0]}
        except Exception as e:
            model = {"path": path, "error": str(e)}
    running = [j.snapshot() for j in S().jobs.values() if j.status in ("starting", "running")
               and (not WEB or S().owner.get(j.id) == session_id())]
    review, seen = 0, set()
    for s in list(reversed(_scans_visible()))[:20]:      # newest first, as the review queue shows them
        try:
            for f in _results(s)["files"]:
                for x in f["sightings"]:
                    key = (f["file"], x.get("track"), x["name"])
                    if key in seen:
                        continue
                    seen.add(key)
                    if not x["confident"] and x.get("review") is None and x["name"].lower() != "person":
                        review += 1
        except Exception:
            pass
    seen_cams = set()
    for s in _scans_visible()[-50:]:
        try:
            seen_cams |= {f["camera"] for f in _results(s)["files"]}
        except Exception:
            pass
    return jsonify({"web": WEB, "model": model, "cameras_seen": sorted(seen_cams), "models": S().model_list(), "extra_model": S().extra_model_path(),
                    "last": d["last"], "cameras": d["cameras"], "scans": list(reversed(_scans_visible()))[:50],
                    "running": running[0] if running else None, "review_count": review,
                    "levels": LEVELS, "max_upload_mb": MAX_UPLOAD_MB})


# --------------------------------------------------------------------------- #
# Choosing what to scan
# --------------------------------------------------------------------------- #
def _dialog(kind: str, initial: str = "") -> str:
    """A native folder/file picker (desktop only)."""
    win = getattr(app, "window", None)       # pywebview window, when the launcher made one
    if win is not None:
        import webview
        if kind == "folder":
            r = win.create_file_dialog(webview.FOLDER_DIALOG, directory=initial or "")
        else:
            r = win.create_file_dialog(webview.OPEN_DIALOG, file_types=("Models (*.onnx;*.zip)",))
        return r[0] if r else ""
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
    try:
        if kind == "folder":
            return filedialog.askdirectory(initialdir=initial or None) or ""
        return filedialog.askopenfilename(filetypes=[("Model files", "*.onnx *.zip")]) or ""
    finally:
        root.destroy()


@app.post("/api/pick")
def api_pick():
    if WEB:
        abort(400)
    kind = (request.json or {}).get("kind", "folder")
    try:
        return jsonify({"path": _dialog(kind, (request.json or {}).get("initial", ""))})
    except Exception as e:
        return jsonify({"path": "", "error": str(e)})


@app.post("/api/folder-info")
def api_folder_info():
    folder = (request.json or {}).get("folder", "")
    if WEB:
        folder = _upload_dir()
    if not folder or not os.path.isdir(folder):
        return jsonify({"ok": False, "message": "That folder doesn't exist."})
    summ = folder_summary(folder)
    sp = S().speed()
    summ["estimates"] = {m: round(estimate_seconds(summ, m, sp)) for m in SAMPLE_FPS}
    summ["ok"] = True
    return jsonify(summ)


def _web_cleanup(max_age_h: float = 24.0) -> None:
    """Hosted version: delete uploads and results older than a day."""
    cutoff = time.time() - max_age_h * 3600
    for sub in ("uploads", "results"):
        root = data_dir() / sub
        if not root.exists():
            continue
        for p in root.iterdir():
            try:
                if p.stat().st_mtime < cutoff:
                    shutil.rmtree(p, ignore_errors=True)
            except OSError:
                pass
    d = S().store.data
    d["scans"] = [x for x in d["scans"] if os.path.exists(x["out_dir"])]
    S().store.save()


def _upload_dir() -> str:
    d = data_dir() / "uploads" / (session_id() or "anon")
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


@app.post("/api/upload")
def api_upload():
    if not WEB:
        abort(400)
    d = Path(_upload_dir())
    saved = 0
    for f in request.files.getlist("files"):
        name = Path(f.filename or "").name
        if Path(name).suffix.lower() in VIDEO_EXTS | PHOTO_EXTS:
            f.save(d / name)
            saved += 1
    return jsonify({"saved": saved, "files": sorted(p.name for p in d.iterdir())})


@app.post("/api/upload/clear")
def api_upload_clear():
    if not WEB:
        abort(400)
    shutil.rmtree(_upload_dir(), ignore_errors=True)
    return jsonify({"ok": True})


# --------------------------------------------------------------------------- #
# Running a scan
# --------------------------------------------------------------------------- #
@app.post("/api/scan")
def api_scan():
    body = request.json or {}
    if any(j.status in ("starting", "running") and (not WEB or S().owner.get(j.id) == session_id())
           for j in S().jobs.values()):
        return jsonify({"ok": False, "message": "A scan is already running."}), 409
    model_path = S().active_model_path()
    if not model_path:
        return jsonify({"ok": False, "message": "The squirrel-finding model is missing. Add it in Settings."}), 400
    folder = _upload_dir() if WEB else body.get("folder", "")
    if not os.path.isdir(folder):
        return jsonify({"ok": False, "message": "Choose a folder first."}), 400
    scan_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    camera = (body.get("camera") or Path(folder).name).strip() or "camera"
    if WEB:
        if not any(Path(folder).iterdir()):
            return jsonify({"ok": False, "message": "Add some videos or photos first."}), 400
        _web_cleanup()
        out_dir = str(data_dir() / "results" / scan_id)
        # the scan takes its uploads with it, so the next scan starts with an empty list
        inputs = Path(out_dir) / "input"
        inputs.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(folder, inputs)
        folder = str(inputs)
    else:
        base = body.get("out_dir") or os.path.join(folder, "Squirrel Scanner results")
        out_dir = os.path.join(base, f"{camera} {datetime.now().strftime('%Y-%m-%d %H%M')}")
    settings = ScanSettings(folder=folder, out_dir=out_dir, mode=body.get("mode", "track"),
                            level=body.get("level", "balanced"), save_clips=bool(body.get("save_clips", True)),
                            blur_people=bool(body.get("blur_people", True)),
                            sort_when_done=bool(body.get("sort_when_done", False)), camera=camera,
                            cameras_from_subfolders=bool(body.get("cameras_from_subfolders", True)))
    last = S().store.data["last"] if not WEB else {}
    last.update({k: body[k] for k in ("mode", "level", "save_clips", "blur_people", "sort_when_done",
                                       "other_species", "cameras_from_subfolders") if k in body})
    if not WEB:
        last["folder"] = folder
        last["out_dir"] = body.get("out_dir", "")
    S().store.data["scans"].append({"id": scan_id, "out_dir": out_dir, "folder": folder, "camera": camera,
                                      "started": datetime.now().isoformat(timespec="seconds"),
                                      "mode": settings.mode, "owner": session_id() if WEB else None})
    S().store.save()
    job = Job(scan_id, settings)
    S().jobs[scan_id] = job
    S().owner[scan_id] = session_id()
    extra = S().extra_model_path() if body.get("other_species") else None

    def work():
        try:
            det = S().detector(model_path)
            xdet = S().detector(extra) if extra else None
            Scanner(det, settings, report=job.on_event, controls=job.controls, extra_detector=xdet).run()
        except Exception as e:
            job.error = f"{type(e).__name__}: {e}"
            job.status = "failed"
            job.on_event({"type": "feed", "kind": "warn", "text": "The scan stopped because of a problem",
                          "sub": job.error, "time": datetime.now().strftime("%H:%M")})

    job.thread = threading.Thread(target=work, daemon=True)
    job.thread.start()
    return jsonify({"ok": True, "id": scan_id})


def _job(scan_id: str) -> Job:
    job = S().jobs.get(scan_id)
    if not job or (WEB and S().owner.get(scan_id) != session_id()):
        abort(404)
    return job


@app.get("/api/job/<scan_id>")
def api_job(scan_id):
    return jsonify(_job(scan_id).snapshot())


@app.post("/api/job/<scan_id>/<action>")
def api_job_action(scan_id, action):
    job = _job(scan_id)
    if action == "pause":
        job.controls.pause.set()
    elif action == "resume":
        job.controls.pause.clear()
    elif action == "cancel":
        job.controls.cancel.set(); job.controls.pause.clear()
    else:
        abort(400)
    return jsonify(job.snapshot())


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
@app.get("/api/results/<scan_id>")
def api_results(scan_id):
    scan = _scan(scan_id)
    res = _results(scan)
    for f in res["files"]:
        f["final"] = final_status(f, res["target"])
    res["id"] = scan_id
    cams = S().store.data["cameras"]
    res["cameras"] = sorted({f["camera"] for f in res["files"]})
    res["cameras_missing"] = [c for c in res["cameras"]
                              if c not in cams or cams[c].get("lat") in ("", None) or cams[c].get("lon") in ("", None)]
    res["friendly"] = {n: friendly_name(n) for n in res["model"]["names"].values()} if isinstance(
        res["model"]["names"], dict) else {}
    summ = scan_summary(res, cams)
    summ["took_text"] = duration_text(summ["wall_seconds"]) if summ["wall_seconds"] is not None else None
    for k in ("first_seen", "last_seen", "recorded_from", "recorded_to"):
        summ[k] = summ[k].isoformat(timespec="minutes") if summ[k] else None
    res["summary"] = summ
    return jsonify(res)


@app.get("/api/report/<scan_id>.html")
def api_report(scan_id):
    """The printable scan report (open in a browser; Print → Save as PDF)."""
    scan = _scan(scan_id)
    page = report_html(_results(scan), S().store.data["cameras"], STATIC / "logo.png", Path(scan["out_dir"]))
    name = f"{scan['camera']} {scan['started'][:10]} report.html"
    disp = "attachment" if request.args.get("download") else "inline"
    return Response(page, mimetype="text/html", headers={"Content-Disposition": f'{disp}; filename="{name}"'})


@app.post("/api/save")
def api_save():
    """Desktop: save an export or the report where the user chooses, then show it.
    (The app window can't download files the way a browser does.)"""
    if WEB:
        abort(400)
    href = (request.json or {}).get("href", "")
    if not href.startswith(("/api/export", "/api/report")):
        abort(400)
    r = app.test_client().get(href)
    if r.status_code != 200:
        abort(r.status_code)
    import re
    m = re.search(r'filename="([^"]+)"', r.headers.get("Content-Disposition", ""))
    name = re.sub(r'[<>:"/\\|?*]', "_", m.group(1) if m else "export")
    scan_id = re.match(r"/api/(?:export|report)/([^./]+)", href)
    start_dir = ""
    if scan_id:
        try:
            start_dir = _scan(scan_id.group(1))["out_dir"]
        except Exception:
            pass
    dest = _save_dialog(name, start_dir or str(Path.home() / "Documents"))
    if not dest:
        return jsonify({"path": ""})
    with open(dest, "wb") as f:
        f.write(r.data)
    try:
        if href.startswith("/api/report"):
            _open_path(dest)                                   # opens in the web browser, ready to print
        elif os.name == "nt":
            subprocess.Popen(["explorer", "/select,", os.path.normpath(dest)])
    except Exception:
        pass
    return jsonify({"path": dest})


def _save_dialog(name: str, initial_dir: str) -> str:
    win = getattr(app, "window", None)
    if win is not None:
        import webview
        r = win.create_file_dialog(webview.SAVE_DIALOG, directory=initial_dir, save_filename=name)
        if isinstance(r, (list, tuple)):
            r = r[0] if r else ""
        return r or ""
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
    try:
        return filedialog.asksaveasfilename(initialdir=initial_dir or None, initialfile=name,
                                            defaultextension=Path(name).suffix) or ""
    finally:
        root.destroy()


def _open_path(p: str) -> None:
    if os.name == "nt":
        os.startfile(p)   # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", p])
    else:
        subprocess.Popen(["xdg-open", p])


@app.get("/api/media/<scan_id>/<path:rel>")
def api_media(scan_id, rel):
    scan = _scan(scan_id)
    base = os.path.realpath(scan["out_dir"])
    p = os.path.realpath(os.path.join(base, rel))
    if not p.startswith(base + os.sep) or not os.path.isfile(p):
        abort(404)
    return send_file(p, conditional=True)


def _file_item(scan: Dict, idx: int) -> Dict:
    res = _results(scan)
    if idx < 0 or idx >= len(res["files"]):
        abort(404)
    return res["files"][idx]


@app.get("/api/original/<scan_id>/<int:idx>")
def api_original(scan_id, idx):
    """The original video or photo, for playback (supports seeking)."""
    item = _file_item(_scan(scan_id), idx)
    if not os.path.isfile(item["file"]):
        abort(404)
    return send_file(item["file"], conditional=True)


@app.get("/api/frame/<scan_id>/<int:idx>")
def api_frame(scan_id, idx):
    """One frame as a JPEG: playback for videos the browser can't play itself (e.g. some AVI files)."""
    item = _file_item(_scan(scan_id), idx)
    t = float(request.args.get("t", 0))
    width = int(request.args.get("w", 960))
    frame = read_frame_at(item["file"], t, item.get("fps") or 30.0)
    if frame is None:
        abort(404)
    h, w = frame.shape[:2]
    if w > width:
        frame = cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return Response(buf.tobytes(), mimetype="image/jpeg")


def read_frame_at(path: str, t: float, fps: float):
    """The frame at t seconds. Some AVI files can't be jumped into by time, so fall back to
    jumping by frame number, then to reading from the start (fine for short camera-trap clips)."""
    cap = open_video(path)
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if ok:
            return frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if ok:
            return frame
    finally:
        cap.release()
    cap = open_video(path)
    try:
        target, last, i = int(t * fps), None, 0
        while i <= target and i < 60 * 60:      # at most a minute of video at 60 frames a second
            ok, frame = cap.read()
            if ok:
                last = frame
            elif i > target:
                break
            i += 1
        return last
    finally:
        cap.release()


@app.post("/api/review/<scan_id>")
def api_review(scan_id):
    """Yes / No / Not sure on a sighting. Saves the frame as a training example for later."""
    scan = _scan(scan_id)
    body = request.json or {}
    sid, verdict = body.get("sighting"), body.get("verdict")
    if verdict not in ("yes", "no", "unsure", "is_target", None):
        abort(400)
    res = _results(scan)
    for f in res["files"]:
        for x in f["sightings"]:
            if x["id"] == sid:
                if verdict == "is_target":
                    # "It's a red squirrel": MegaDetector saw an animal the squirrel model missed.
                    _rename_sighting(f, x, res["target"])
                    verdict = "yes"
                elif x.get("was") and verdict != "yes":
                    _rename_sighting(f, x, x["was"])          # changed their mind: back to what it was
                    x.pop("was", None)
                x["review"] = verdict
                x["reviewed_at"] = datetime.now().isoformat(timespec="seconds")
                _save_training_example(scan, f, x, verdict, res)
                _write_results(scan, res)
                return jsonify({"ok": True, "final": final_status(f, res["target"])})
    abort(404)


def _rename_sighting(f: Dict, x: Dict, name: str) -> None:
    if x["name"] != name and "was" not in x:
        x["was"] = x["name"]
    x["name"] = name
    for tr in f.get("tracks", []):
        if tr.get("id") == x.get("track"):
            tr["name"] = name
            for p in tr.get("points", []):
                p["name"] = name
    counts = {}
    for y in f["sightings"]:
        if y.get("review") != "no":
            counts[y["name"]] = counts.get(y["name"], 0) + 1
    f["counts"] = {k: max(v, 1) for k, v in counts.items()} if counts else {}


def _save_training_example(scan: Dict, item: Dict, sight: Dict, verdict: Optional[str], res: Dict) -> None:
    """Confirmed and rejected frames, saved with YOLO labels so they can be uploaded to Roboflow as is.

    Training examples/confirmed/      frames you said Yes to: the squirrel's box is the label
    Training examples/false alarms/   frames you said No to: no box for the rejected detection
    Training examples/other animals/  other wildlife you confirmed: frames with no squirrel in them
    Each frame's label also includes the other animals in that frame that were confident (or
    confirmed), so a real squirrel elsewhere in the picture isn't taught as background.
    """
    root = Path(scan["out_dir"]) / "Training examples"
    stem = _safe_name(sight["id"])
    for sub in ("confirmed", "false alarms", "other animals"):   # an answer can be changed: remove old copy
        for ext in (".jpg", ".txt"):
            (root / sub / (stem + ext)).unlink(missing_ok=True)
    if verdict not in ("yes", "no"):
        return
    model_names = res["model"]["names"]
    model_names = set(map(str, model_names.values() if isinstance(model_names, dict) else model_names))
    if verdict == "no":
        sub = "false alarms"
    else:   # another animal (from MegaDetector): no squirrel in it, which is useful too
        sub = "confirmed" if sight["name"] in model_names else "other animals"
    folder = root / sub
    folder.mkdir(parents=True, exist_ok=True)
    try:
        t = 0.0
        if item["kind"] == "photo":
            data = np.fromfile(item["file"], dtype=np.uint8)
            frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        else:
            t = sight.get("snapshot_time", sight["start"])
            frame = read_frame_at(item["file"], t, item.get("fps") or 30.0)
        if frame is None:
            return
        h, w = frame.shape[:2]
        names = res["model"]["names"]
        ids = {str(v): int(k) for k, v in (names.items() if isinstance(names, dict) else enumerate(names))}
        lines = []
        for x in item["sightings"]:
            keep = x["id"] == sight["id"] and verdict == "yes" or \
                x["id"] != sight["id"] and x.get("review") != "no" and (x.get("review") == "yes" or x["confident"])
            if not keep or x["name"] not in ids:
                continue
            box = x.get("box") if item["kind"] == "photo" else _track_box_at(item, x.get("track"), t)
            if not box:
                continue
            x1, y1, x2, y2 = (max(0.0, min(float(v), lim)) for v, lim in zip(box, (w, h, w, h)))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            lines.append(f"{ids[x['name']]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                         f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        cv2.imwrite(str(folder / (stem + ".jpg")), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (folder / (stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        order = [n for n, _ in sorted(ids.items(), key=lambda kv: kv[1])]
        (root / "data.yaml").write_text(
            "# Upload this folder to Roboflow (YOLO format): images with their .txt labels.\n"
            f"nc: {len(order)}\nnames: [{', '.join(repr(n) for n in order)}]\n", encoding="utf-8")
    except Exception as e:   # never block the review answer itself, but say what went wrong
        print(f"Couldn't save training example {sight.get('id')}: {type(e).__name__}: {e}", file=sys.stderr)


def _track_box_at(item: Dict, track_id, t: float, tol: float = 0.3):
    """The track's box nearest to time t (within tol seconds)."""
    for tr in item.get("tracks", []):
        if tr["id"] != track_id or not tr["points"]:
            continue
        p = min(tr["points"], key=lambda p: abs(p["t"] - t))
        return p["box"] if abs(p["t"] - t) <= tol else None
    return None


def _safe_name(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(s))[:150]


@app.post("/api/sort/<scan_id>")
def api_sort(scan_id):
    scan = _scan(scan_id)
    n = sort_files(_results(scan), Path(scan["out_dir"]))
    return jsonify({"ok": True, "copied": n, "folder": os.path.join(scan["out_dir"], "Sorted")})


@app.post("/api/open/<scan_id>")
def api_open(scan_id):
    """Open a results folder in Explorer (desktop only)."""
    if WEB:
        abort(400)
    scan = _scan(scan_id)
    what = (request.json or {}).get("what", "")
    target = {"clips": "clips", "sorted": "Sorted", "training": "Training examples"}.get(what, "")
    p = os.path.join(scan["out_dir"], target)
    if not os.path.isdir(p):
        p = scan["out_dir"]
    if os.name == "nt":
        os.startfile(p)   # noqa: S606 (opens Explorer)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", p])
    else:
        subprocess.Popen(["xdg-open", p])
    return jsonify({"ok": True, "path": p})


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
EXPORT_FIELDS = ["file", "camera", "date_time", "seen_at", "kind", "result", "animal", "count", "confidence",
                 "status", "reviewed", "seen_from_s", "seen_to_s", "night", "latitude", "longitude", "time_source",
                 "snapshot"]


def export_rows(res: Dict, cameras: Dict[str, Dict]) -> List[Dict]:
    """One row per sighting (empty files get one row too), with camera coordinates for mapping."""
    rows = []
    for f in res["files"]:
        cam = cameras.get(f["camera"], {})
        base = {"file": f["name"], "camera": f["camera"], "date_time": f.get("datetime") or "", "kind": f["kind"],
                "night": "yes" if f.get("night") else "no", "time_source": f.get("time_source", ""),
                "result": _result_label(final_status(f, res["target"])),
                "latitude": cam.get("lat", ""), "longitude": cam.get("lon", "")}
        kept = [x for x in f["sightings"] if x.get("review") != "no" and x["name"].lower() != "person"]
        if not kept:
            rows.append({**base, "animal": "", "count": 0, "confidence": "", "reviewed": "", "status": "",
                         "seen_at": "", "seen_from_s": "", "seen_to_s": "", "snapshot": ""})
        for x in kept:
            rows.append({**base, "animal": friendly_name(x["name"]), "count": f["counts"].get(x["name"], 1),
                         "confidence": round(x["best_conf"], 3), "status": _status_label(x),
                         "seen_at": _seen_at(f.get("datetime"), x.get("start")),
                         "reviewed": {"yes": "confirmed", "unsure": "not sure"}.get(x.get("review"), ""),
                         "seen_from_s": x["start"], "seen_to_s": x["end"], "snapshot": x.get("snapshot") or ""})
    return rows


def _seen_at(dt: Optional[str], start: Optional[float]) -> str:
    """Recording time plus when the animal appears in the clip."""
    from datetime import timedelta
    try:
        return (datetime.fromisoformat(dt) + timedelta(seconds=float(start or 0))).isoformat(timespec="seconds")
    except (TypeError, ValueError):
        return ""


def _result_label(st: str) -> str:
    return {"check": "Needs a look", "empty": "Empty", "error": "Couldn't open"}.get(st, friendly_name(st))


@app.get("/api/export-all.<fmt>")
def api_export_all(fmt):
    """Every scan in one file: one row per sighting, with the scan's date, for mapping all cameras together."""
    rows = []
    for scan in _scans_visible():
        try:
            res = _results(scan)
        except Exception:
            continue
        for r in export_rows(res, S().store.data["cameras"]):
            rows.append({**r, "scan": scan["started"]})
    fields = EXPORT_FIELDS + ["scan"]
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
        return Response(buf.getvalue().encode("utf-8-sig"), mimetype="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="All scans sightings.csv"'})
    if fmt == "geojson":
        return Response(json.dumps(_geojson(rows), indent=1), mimetype="application/geo+json",
                        headers={"Content-Disposition": 'attachment; filename="All scans sightings.geojson"'})
    abort(404)


def _geojson(rows: List[Dict]) -> Dict:
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature",
         "geometry": ({"type": "Point", "coordinates": [float(r["longitude"]), float(r["latitude"])]}
                      if r["latitude"] != "" and r["longitude"] != "" else None),
         "properties": {k: v for k, v in r.items() if k not in ("latitude", "longitude")}} for r in rows]}


@app.get("/api/export/<scan_id>.<fmt>")
def api_export(scan_id, fmt):
    scan = _scan(scan_id)
    res = _results(scan)
    rows = export_rows(res, S().store.data["cameras"])
    stem = f"{scan['camera']} {scan['id'][:8]}"
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=EXPORT_FIELDS)
        w.writeheader(); w.writerows(rows)
        return Response(buf.getvalue().encode("utf-8-sig"), mimetype="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{stem} sightings.csv"'})
    if fmt == "geojson":
        data = json.dumps(_geojson(rows), indent=1)
        return Response(data, mimetype="application/geo+json",
                        headers={"Content-Disposition": f'attachment; filename="{stem} sightings.geojson"'})
    if fmt == "zip":
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            out = Path(scan["out_dir"])
            for p in out.rglob("*"):
                rel = p.relative_to(out)
                if p.is_file() and rel.parts[0] != "input":     # not the uploaded originals again
                    z.write(p, rel)
            csvbuf = io.StringIO()
            w = csv.DictWriter(csvbuf, fieldnames=EXPORT_FIELDS); w.writeheader(); w.writerows(rows)
            z.writestr("sightings.csv", csvbuf.getvalue())
        buf.seek(0)
        return send_file(buf, mimetype="application/zip", as_attachment=True, download_name=f"{stem} results.zip")
    abort(404)


# --------------------------------------------------------------------------- #
# Settings and models
# --------------------------------------------------------------------------- #
@app.post("/api/settings")
def api_settings():
    if WEB:
        abort(403)    # the hosted version's model and cameras are set by whoever runs it
    body = request.json or {}
    d = S().store.data
    if "cameras" in body:
        cams = {}
        for name, v in (body["cameras"] or {}).items():
            try:
                lat = float(v.get("lat")) if v.get("lat") not in (None, "") else ""
                lon = float(v.get("lon")) if v.get("lon") not in (None, "") else ""
            except (TypeError, ValueError):
                return jsonify({"ok": False, "message": f"Coordinates for {name} must be numbers, e.g. 50.6890 and -1.9660."}), 400
            if (lat != "" and not -90 <= lat <= 90) or (lon != "" and not -180 <= lon <= 180):
                return jsonify({"ok": False, "message": f"Coordinates for {name} look wrong: latitude must be -90 to 90 "
                                                        "and longitude -180 to 180 (are they swapped?)."}), 400
            cams[str(name).strip()] = {"lat": lat, "lon": lon, "note": v.get("note", "")}
        d["cameras"] = cams
    if "active_model" in body and body["active_model"] != d.get("active_model"):
        d["active_model"] = body["active_model"]
        d["speed"] = None          # re-measure speed for the new model
    if "extra_model" in body:
        d["extra_model"] = body["extra_model"]
    S().store.save()
    return jsonify({"ok": True})


@app.post("/api/models/add")
def api_models_add():
    """Add a model: a path on this computer (desktop) or an uploaded .onnx (web)."""
    body = request.get_json(silent=True) or {}
    role = request.form.get("role") or body.get("role") or "main"
    if request.files.get("file"):
        if WEB:
            abort(403)
        f = request.files["file"]
        d = data_dir() / "models"; d.mkdir(exist_ok=True)
        path = str(d / Path(f.filename).name)
        f.save(path)
    else:
        if WEB:
            abort(400)
        path = body.get("path", "")
    if path.lower().endswith(".zip") and os.path.isfile(path):
        # A model zip as Microsoft publishes MegaDetector: unpack it into the app's own folder.
        try:
            path = unpack_model_zip(path, str(data_dir() / "models"))
        except Exception:
            return jsonify({"ok": False, "message": "That zip doesn't contain a model the app can use."}), 400
    if not path.lower().endswith(".onnx") or not os.path.isfile(path):
        return jsonify({"ok": False, "message": "Choose a model file (it ends in .onnx, or the .zip MegaDetector comes in)."}), 400
    try:
        info = read_model_info(path)
    except Exception as e:
        return jsonify({"ok": False, "message": "That file isn't a model the app can use. Check you picked the right file."}), 400
    d = S().store.data
    d["models"] = [m for m in d["models"] if m["path"] != path] + [{"path": path, "role": role}]
    if role == "main":
        d["active_model"] = path
        d["speed"] = None
    else:
        d["extra_model"] = path
    S().store.save()
    return jsonify({"ok": True, "names": list(info["names"].values())})


@app.post("/api/models/remove")
def api_models_remove():
    if WEB:
        abort(403)
    path = (request.json or {}).get("path")
    d = S().store.data
    d["models"] = [m for m in d["models"] if m["path"] != path]
    for k in ("active_model", "extra_model"):
        if d.get(k) == path:
            d[k] = None
    S().store.save()
    return jsonify({"ok": True})


@app.post("/api/scans/forget")
def api_scans_forget():
    """Remove a scan from the list (its files stay on disk in desktop mode)."""
    sid = (request.json or {}).get("id")
    scan = _scan(sid)
    S().store.data["scans"] = [s for s in S().store.data["scans"] if s["id"] != sid]
    S().store.save()
    if WEB:
        shutil.rmtree(scan["out_dir"], ignore_errors=True)
    return jsonify({"ok": True})


def create_app() -> Flask:
    return app


def main(argv: Optional[List[str]] = None) -> None:
    import argparse
    global WEB
    p = argparse.ArgumentParser(description="Squirrel Scanner app server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8765")))
    p.add_argument("--web", action="store_true", help="hosted mode: uploads, one space per browser")
    a = p.parse_args(argv)
    if a.web:
        os.environ["SQUIRREL_WEB"] = "1"
        WEB = True
    serve(a.host, a.port)


def serve(host: str, port: int) -> None:
    try:
        from waitress import serve as wserve  # production-grade server, used in the .exe and online
        wserve(app, host=host, port=port, threads=8)
    except ImportError:
        app.run(host=host, port=port, threaded=True)


if __name__ == "__main__":
    main()
