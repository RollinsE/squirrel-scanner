"""Scan a folder of camera-trap videos and photos.

Three ways to scan (the "What do you need?" choice in the app):

* quick: stop at the first confident sighting of the target animal in each
  video and move on (fast sorting of lots of footage);
* all:   check each whole video and list every sighting, with snapshots;
* track: as "all", but sampled more often, keeping every box so playback can
  show boxes following each animal.

Detections are sorted into confident sightings and ones that need a look,
using two confidence levels set by "How careful should it be?". Results are
written to results.json after every file, so a crash or cancel keeps what
was done.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .detector import Detection, OnnxDetector
from .tracker import Tracker

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".mts", ".3gp", ".mpg", ".mpeg"}
PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Confidence levels for "How careful should it be?": (confident sighting, needs a look)
LEVELS = {
    "strict": (0.60, 0.45),     # Fewer false alarms
    "balanced": (0.45, 0.30),
    "loose": (0.30, 0.20),      # Catch more
}
# Frames checked per second of video for each scan type
SAMPLE_FPS = {"quick": 2.0, "all": 4.0, "track": 8.0}
DENSE_START_S = 1.5       # ...but the first 1.5 s of every video is checked at DENSE_START_FPS
DENSE_START_FPS = 10.0
MAX_BAD_FRAMES = 60       # give up on a video after this many damaged frames in a row
READ_TIMEOUT_S = 30.0     # skip a video whose decoder stops answering for this long
FILE_TIME_LIMIT_S = 300.0 # ... or that takes longer than this (or 60x its length, if more) in all
# A sighting seen in only one frame must be at least this sure to count without a look
# (or the level's own bar plus 0.15, if that is higher).
ONE_FRAME_MIN = 0.70
# MegaDetector boxes have their own bar, whatever the scan level: below this they are mostly shapes in
# the trees. Vehicles are ignored (at a feeder they can only be false alarms).
EXTRA_MIN_CONF = 0.40
EXTRA_IGNORE = {"vehicle"}
# "Too close to the lens": a box covering at least this share of the picture whose inside is far
# less sharp than the picture as a whole (a hand, glove, face or clothing during camera set-up).
# Very smeared counts anywhere; fairly soft only when the box runs into the edge of the frame,
# as things against the lens get cut off by it (a close animal in view is softer than bark, but
# not that soft, and sits inside the frame). Tracks the model is very sure about are never dropped.
CLOSE_AREA = 0.08
CLOSE_SMEAR = 0.15
CLOSE_SHARPNESS = 0.5
CLOSE_EDGE = 0.04
CLOSE_KEEP_CONF = 0.90

FRIENDLY = {"red": "Red squirrel", "grey": "Grey squirrel", "gray": "Grey squirrel", "marten": "Pine marten",
            "person": "Person", "animal": "Other animal", "vehicle": "Vehicle"}
PEOPLE = {"person", "people", "human"}


def friendly_name(name: str) -> str:
    return FRIENDLY.get(name.lower(), name.replace("_", " ").capitalize())


def _sharpness(grey: np.ndarray) -> float:
    return float(cv2.Laplacian(grey, cv2.CV_32F).var()) if grey.size >= 100 else 0.0


def mark_close_ups(frame: np.ndarray, dets: List[Dict]) -> None:
    """Flag big, smeared boxes: something right against the lens rather than an animal in view."""
    h, w = frame.shape[:2]
    big = [d for d in dets if (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) >= CLOSE_AREA * w * h]
    if not big:
        return
    s = 360.0 / h
    grey = cv2.cvtColor(cv2.resize(frame, (max(1, int(w * s)), 360), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)
    whole = _sharpness(grey)
    for d in big:
        x1, y1, x2, y2 = [int(round(v * s)) for v in d["box"]]
        inside = _sharpness(grey[max(0, y1):max(0, y2), max(0, x1):max(0, x2)])
        bx1, by1, bx2, by2 = d["box"]
        at_edge = min(bx1, by1, w - bx2, h - by2) < CLOSE_EDGE * max(w, h)
        if inside < CLOSE_SMEAR * whole or (at_edge and inside < CLOSE_SHARPNESS * whole):
            d["blur"] = True


# --------------------------------------------------------------------------- #
# Finding files
# --------------------------------------------------------------------------- #
def list_media(folder: str) -> Tuple[List[Path], List[Path]]:
    """Videos and photos under a folder (subfolders included), in name order."""
    vids, photos = [], []
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d.lower() != "squirrel scanner results")
        for f in sorted(files):
            ext = os.path.splitext(f)[1].lower()
            if ext in VIDEO_EXTS:
                vids.append(Path(root) / f)
            elif ext in PHOTO_EXTS:
                photos.append(Path(root) / f)
    return vids, photos


def photo_time(path: Path) -> Optional[datetime]:
    """When a photo was taken (EXIF), else the file's modified time."""
    try:
        from PIL import Image

        with Image.open(path) as im:
            exif = im.getexif()
            raw = exif.get_ifd(0x8769).get(36867) or exif.get(306)   # DateTimeOriginal, DateTime
            if raw:
                return datetime.strptime(str(raw).strip(), "%Y:%m:%d %H:%M:%S")
    except Exception:
        pass
    return file_time(path)


def _sane(dt: Optional[datetime]) -> Optional[datetime]:
    return dt if dt and 2000 <= dt.year <= datetime.now().year + 1 else None


def _mp4_time(f) -> Optional[datetime]:
    """Recording time from an MP4/MOV 'mvhd' box (walks the boxes, so big files are quick)."""
    import struct

    def walk(start: int, end: int, want: List[bytes]) -> Optional[datetime]:
        pos = start
        while pos + 8 <= end:
            f.seek(pos)
            head = f.read(16)
            if len(head) < 8:
                return None
            size, kind = struct.unpack(">I4s", head[:8])
            hdr = 8
            if size == 1:
                size, hdr = struct.unpack(">Q", head[8:16])[0], 16
            elif size == 0:
                size = end - pos
            if size < hdr:
                return None
            if kind == want[0]:
                if len(want) > 1:
                    return walk(pos + hdr, pos + size, want[1:])
                f.seek(pos + hdr)
                body = f.read(20)
                if body[:1] == b"\x01":
                    secs = struct.unpack(">Q", body[4:12])[0]
                else:
                    secs = struct.unpack(">I", body[4:8])[0]
                if secs == 0:
                    return None
                from datetime import timedelta
                return datetime(1904, 1, 1) + timedelta(seconds=secs)
            pos += size
        return None

    f.seek(0, 2)
    return walk(0, f.tell(), [b"moov", b"mvhd"])


def _avi_time(f) -> Optional[datetime]:
    """Recording time from an AVI: the standard IDIT chunk, or the Jeilin chip's 'strd' block
    (cheap trail cameras: year-2000, month, day, hour, minute, second as bytes after "CDVR")."""
    head = f.read(64 * 1024)
    i = head.find(b"IDIT")
    if i >= 0:
        import struct
        n = struct.unpack("<I", head[i + 4:i + 8])[0]
        text = head[i + 8:i + 8 + n].decode("ascii", "ignore").strip("\x00 \r\n")
        for fmt in ("%a %b %d %H:%M:%S %Y", "%Y:%m:%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"):
            try:
                return datetime.strptime(text, fmt)
            except ValueError:
                pass
    i = head.find(b"CDVR")
    if i >= 0:
        b = head[i + 4:i + 10]
        if len(b) == 6:
            try:
                return datetime(2000 + b[0], b[1], b[2], b[3], b[4], b[5])
            except ValueError:
                pass
    return None


def open_video(path) -> "cv2.VideoCapture":
    """Open a video with OpenCV's FFmpeg reader. On Windows OpenCV can otherwise fall back to
    Media Foundation, which is far slower and can loop at the end of some camera-trap files."""
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        cap = open_video(path)
    return cap


def video_backend(path) -> str:
    cap = open_video(path)
    try:
        return cap.getBackendName() if cap.isOpened() else "none"
    except Exception:
        return "unknown"
    finally:
        cap.release()


class FrameReader:
    """Reads a video on its own thread and hands over the frames to check.

    A damaged file can make the video decoder hang inside a single call. Reading on a separate
    thread means the scan can notice (no frame for READ_TIMEOUT_S), skip that file and carry on,
    and Cancel / Pause / closing the app still work."""

    def __init__(self, path: Path, n_frames: int, dense_step: int, dense_until: int, step: int):
        import queue
        self.q: "queue.Queue" = queue.Queue(maxsize=4)
        self.bad_total = 0
        self._stop = threading.Event()
        self._last = time.time()
        # Unknown length: stop after an hour's worth of frames rather than read forever.
        self._args = (str(path), n_frames or 30 * 3600, dense_step, dense_until, step)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _put(self, item) -> bool:
        import queue
        while not self._stop.is_set():
            try:
                self.q.put(item, timeout=0.25)
                return True
            except queue.Full:
                self._last = time.time()        # waiting for the detector is not being stuck
        return False

    def _run(self) -> None:
        path, total, dense_step, dense_until, step = self._args
        cap = None
        try:
            cap = open_video(path)
            frame_i, last, bad_run = 0, -10 ** 9, 0
            while frame_i < total + 2 and not self._stop.is_set():
                want = dense_step if frame_i < dense_until else step
                take = frame_i - last >= want
                if take:
                    ok, frame = cap.read()
                else:
                    ok, frame = cap.grab(), None
                self._last = time.time()
                if not ok:
                    # damaged frames (common in camera-trap files): skip them rather than give up
                    bad_run += 1; self.bad_total += 1; frame_i += 1
                    if bad_run > MAX_BAD_FRAMES or frame_i >= total:
                        break
                    continue
                bad_run = 0
                if take:
                    last = frame_i
                    if not self._put(("frame", frame_i, frame)):
                        return
                frame_i += 1
        except Exception:
            pass
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            self._put(("end",))

    def next(self, timeout: float):
        import queue
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def silent_for(self) -> float:
        return time.time() - self._last

    def stop(self) -> None:
        self._stop.set()


def video_time(path: Path) -> Tuple[Optional[datetime], str]:
    """When a video was recorded, from inside the file if the camera wrote it there; otherwise the
    file's modified time (which changes when files are copied or synced). Returns (time, source)."""
    try:
        with open(path, "rb") as f:
            ext = path.suffix.lower()
            dt = _mp4_time(f) if ext in (".mp4", ".mov", ".m4v", ".3gp") else _avi_time(f) if ext == ".avi" else None
        if _sane(dt):
            return dt, "camera"
    except Exception:
        pass
    return file_time(path), "file date"


def file_time(path: Path) -> Optional[datetime]:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime)
    except OSError:
        return None


def group_bursts(photos: Sequence[Path], gap_s: float = 10.0) -> Dict[str, int]:
    """Camera traps take photos in quick bursts; number each burst (per folder)."""
    stamped = sorted(((p.parent, photo_time(p) or datetime.min, p) for p in photos), key=lambda t: (str(t[0]), t[1]))
    bursts: Dict[str, int] = {}
    n, last_dir, last_t = 0, None, None
    for d, t, p in stamped:
        if d != last_dir or last_t is None or (t - last_t).total_seconds() > gap_s:
            n += 1
        bursts[str(p)] = n
        last_dir, last_t = d, t
    return bursts


def video_info(path: Path) -> Dict[str, Any]:
    cap = open_video(path)
    try:
        if not cap.isOpened():
            return {"ok": False}
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        if not fps or fps > 240:
            fps = 30.0
        return {"ok": True, "fps": float(fps), "frames": int(frames), "duration": float(frames / fps) if frames else 0.0,
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    finally:
        cap.release()


def folder_summary(folder: str) -> Dict[str, Any]:
    vids, photos = list_media(folder)
    bursts = group_bursts(photos) if photos else {}
    total_s = 0.0
    for v in vids[:400]:                    # enough for an estimate without opening thousands
        total_s += video_info(v).get("duration", 0.0)
    if len(vids) > 400:
        total_s *= len(vids) / 400
    subcams = sorted({p.relative_to(folder).parts[0] for p in vids + photos if len(p.relative_to(folder).parts) > 1})
    loose = sum(1 for p in vids + photos if len(p.relative_to(folder).parts) == 1)
    return {"folder": os.path.abspath(folder), "videos": len(vids), "photos": len(photos),
            "bursts": len(set(bursts.values())), "video_seconds": round(total_s, 1),
            "camera": Path(folder).name, "subfolders": subcams, "files_not_in_subfolder": loose}


def estimate_seconds(summary: Dict[str, Any], mode: str, seconds_per_frame: float) -> float:
    frames = summary["video_seconds"] * SAMPLE_FPS[mode]
    if mode == "quick":
        frames *= 0.6                       # stops early in videos with squirrels
    frames += summary["videos"] * DENSE_START_S * max(0.0, DENSE_START_FPS - SAMPLE_FPS[mode])   # busy first 1.5 s
    return (frames + summary["photos"]) * seconds_per_frame


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
COLOURS = {"target": (64, 122, 240), "check": (78, 193, 242), "other": (230, 160, 60), "people": (160, 160, 160)}


def _colour(name: str, conf: float, target: str, confident: float) -> Tuple[int, int, int]:
    if name.lower() in PEOPLE:
        return COLOURS["people"]
    if name == target:
        return COLOURS["target"] if conf >= confident else COLOURS["check"]
    return COLOURS["other"]


def draw_boxes(frame: np.ndarray, items: Sequence[Dict], target: str, confident: float) -> np.ndarray:
    """items: {"box", "conf", "name", optional "id"}."""
    out = frame.copy()
    h = out.shape[0]
    lw = max(2, h // 300)
    scale = max(0.6, h / 640)
    for it in items:
        x1, y1, x2, y2 = (int(v) for v in it["box"])
        col = _colour(it["name"], it["conf"], target, confident)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, lw)
        label = friendly_name(it["name"]) + (f" #{it['id']}" if it.get("id") else "") + f" {it['conf']:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, lw // 2))
        ty = y1 - 6 if y1 - th - 10 > 0 else y2 + th + 6
        cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 8, ty + 4), col, -1)
        cv2.putText(out, label, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), max(1, lw // 2), cv2.LINE_AA)
    return out


def blur_people(frame: np.ndarray, items: Sequence[Dict]) -> np.ndarray:
    out = frame
    for it in items:
        if it["name"].lower() in PEOPLE:
            x1, y1, x2, y2 = (int(v) for v in it["box"])
            if x2 > x1 and y2 > y1:
                roi = out[y1:y2, x1:x2]
                k = max(15, ((x2 - x1) // 4) | 1)
                out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    return out


def _save_jpeg(path: Path, frame: np.ndarray, max_w: int = 1280) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frame.shape[:2]
    if w > max_w:
        frame = cv2.resize(frame, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])


def is_night(frame: np.ndarray) -> bool:
    """Infrared night footage is (almost) black and white."""
    small = cv2.resize(frame, (64, 36))
    return float(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1].mean()) < 18


# --------------------------------------------------------------------------- #
# Settings, results
# --------------------------------------------------------------------------- #
@dataclass
class ScanSettings:
    folder: str
    out_dir: str
    mode: str = "track"                 # quick | all | track
    level: str = "balanced"             # strict | balanced | loose
    target: Optional[str] = None        # class name to look for; default "red" or the first class
    save_clips: bool = True
    blur_people: bool = True
    sort_when_done: bool = False
    camera: Optional[str] = None        # camera name (for files not in a subfolder)
    cameras_from_subfolders: bool = True   # CAM01\..., CAM02\...: each subfolder is its own camera
    files: Optional[List[str]] = None   # scan these files instead of the whole folder (web uploads)


@dataclass
class Controls:
    cancel: threading.Event = field(default_factory=threading.Event)
    pause: threading.Event = field(default_factory=threading.Event)

    def wait_if_paused(self) -> None:
        while self.pause.is_set() and not self.cancel.is_set():
            time.sleep(0.2)


def _now() -> str:
    return datetime.now().strftime("%H:%M")


def _secs(t: float) -> str:
    t = int(round(t))
    return f"{t // 60}:{t % 60:02d}"


class Scanner:
    """Runs one scan. `report(event)` receives progress, plain-English feed items and log lines."""

    def __init__(self, detector: OnnxDetector, settings: ScanSettings, *, report: Callable[[Dict], None],
                 controls: Optional[Controls] = None, extra_detector: Optional[OnnxDetector] = None):
        self.det = detector
        self.extra = extra_detector
        self.s = settings
        self.report = report
        self.ctl = controls or Controls()
        names = list(detector.names.values())
        self.target = settings.target or ("red" if "red" in names else names[0])
        self.confident, self.check = LEVELS.get(settings.level, LEVELS["balanced"])
        self.out = Path(settings.out_dir)
        self.results: Dict[str, Any] = {}

    # ------------------------------------------------------------------ helpers
    def log(self, level: str, msg: str) -> None:
        self.report({"type": "log", "level": level, "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "msg": msg})

    def feed(self, kind: str, text: str, sub: str = "") -> None:
        self.report({"type": "feed", "kind": kind, "text": text, "sub": sub, "time": _now()})

    def _detect(self, frame: np.ndarray) -> List[Dict]:
        dets = [d.to_dict() for d in self.det.detect(frame, conf=self.check)]
        mark_close_ups(frame, dets)
        if self.extra is not None:
            mine = [d["box"] for d in dets]
            for d in self.extra.detect(frame, conf=EXTRA_MIN_CONF):
                dd = d.to_dict()
                if dd["name"].lower() in EXTRA_IGNORE:
                    continue
                # the squirrel model's own boxes win where both models see the same animal
                if dd["name"] == "animal" and any(_iou(dd["box"], b) > 0.3 for b in mine):
                    continue
                dets.append(dd)
        return dets

    def _save_results(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        tmp = self.out / "results.json.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.results, f, indent=1)
        os.replace(tmp, self.out / "results.json")

    # ------------------------------------------------------------------ main
    def run(self) -> Dict[str, Any]:
        s = self.s
        if s.files:
            vids = [Path(f) for f in s.files if Path(f).suffix.lower() in VIDEO_EXTS]
            photos = [Path(f) for f in s.files if Path(f).suffix.lower() in PHOTO_EXTS]
        else:
            vids, photos = list_media(s.folder)
        camera = s.camera or Path(s.folder).name
        bursts = group_bursts(photos) if photos else {}
        self.results = {
            "app": "Squirrel Scanner", "version": 2,
            "folder": os.path.abspath(s.folder), "camera": camera,
            "started": datetime.now().isoformat(timespec="seconds"), "finished": None, "status": "running",
            "settings": asdict(s), "target": self.target,
            "model": {k: self.det.info[k] for k in ("file", "names", "imgsz", "date")},
            "extra_model": self.extra.info["file"] if self.extra else None,
            "thresholds": {"confident": self.confident, "check": self.check},
            "files": [],
        }
        total = len(vids) + len(photos)
        self.report({"type": "start", "total": total, "videos": len(vids), "photos": len(photos)})
        self.log("INFO", f"model={self.det.info['file']} provider={self.det.provider} target={self.target} "
                         f"mode={s.mode} level={s.level} confident>={self.confident} check>={self.check}")
        self.feed("info", f"Checking {_n(len(vids), 'video')} and {_n(len(photos), 'photo')}",
                  f"Looking for {friendly_name(self.target).lower()}s")
        if vids:
            self.log("INFO", f"video reader={video_backend(vids[0])}")
        done = 0
        active = 0.0
        t0 = time.time()
        for path in vids + photos:
            self.ctl.wait_if_paused()
            if self.ctl.cancel.is_set():
                break
            self.report({"type": "progress", "done": done, "total": total, "current": path.name,
                         "elapsed": time.time() - t0})
            cam = self.camera_for(path, camera)
            t_file = time.time()
            try:
                if path.suffix.lower() in VIDEO_EXTS:
                    item = self.scan_video(path, cam)
                else:
                    item = self.scan_photo(path, cam, bursts.get(str(path)))
            except Exception as e:   # one bad file never stops the scan
                item = self._error_item(path, cam, f"{type(e).__name__}: {e}")
            if item is None:          # cancelled part-way through a video
                break
            item["scan_seconds"] = round(time.time() - t_file, 2)
            active += item["scan_seconds"]
            if item.get("frames_checked"):
                self.log("INFO", f"timing file={path.name} seconds={item['scan_seconds']:.1f} "
                                 f"frames={item['frames_checked']} per_frame_ms="
                                 f"{1000 * item['scan_seconds'] / item['frames_checked']:.0f}")
            self.results["files"].append(item)
            self._announce(item)
            done += 1
            self.results["active_seconds"] = round(active, 1)
            self._save_results()
            self.report({"type": "file_done", "item": _brief(item), "done": done, "total": total,
                         "elapsed": time.time() - t0})
        cancelled = self.ctl.cancel.is_set()
        self.results["status"] = "cancelled" if cancelled else "done"
        self.results["finished"] = datetime.now().isoformat(timespec="seconds")
        self._save_results()
        took = time.time() - t0
        took_txt = f"{int(took // 3600)} h {int(took % 3600 // 60):02d} min" if took >= 3600 else \
            f"{int(took // 60)} min {int(took % 60):02d} s" if took >= 60 else f"{took:.0f} s"
        self.feed("info", "Scan stopped" if cancelled else "Scan finished",
                  f"{_n(done, 'file')} checked in {took_txt}" + (f", about {active / done:.0f} s each" if done else ""))
        self.log("INFO", f"scan finished files={done} seconds={took:.0f} scanning_seconds={active:.0f}")
        if s.sort_when_done and not cancelled:
            n = sort_files(self.results, self.out)
            self.feed("info", "Files sorted into folders", f"{n} files copied. The originals stay where they were.")
        self.report({"type": "end", "status": self.results["status"], "done": done, "total": total})
        return self.results

    def camera_for(self, path: Path, default: str) -> str:
        """Files in a subfolder of the chosen folder belong to the camera named after that subfolder."""
        if self.s.cameras_from_subfolders and not self.s.files:
            try:
                parts = path.relative_to(self.s.folder).parts
            except ValueError:
                return default
            if len(parts) > 1:
                return parts[0]
        return default

    def _announce(self, item: Dict) -> None:
        name = item["name"]
        st = item["status"]
        if st == "error":
            self.feed("warn", f"Couldn't open {name}: skipped",
                      "The file may be damaged. It's listed in your results so you can check it.")
            self.log("WARN", f"could not read file={name} reason={item.get('error')}")
        elif st == "empty":
            self.feed("empty", f"Nothing found in {name}",
                      "Probably wind, light or moving branches" if item["kind"] == "video" else "")
        elif st == "check" and all(x["confident"] or x.get("note") == "too close to the lens" for x in item["sightings"]):
            self.feed("check", f"Something against the lens in {name}",
                      "Probably a hand or clothing while the camera was set up: added to your review queue")
        elif st == "check":
            best = max((x["best_conf"] for x in item["sightings"]), default=0)
            self.feed("check", f"Possible {friendly_name(self.target).lower()} in {name}",
                      f"Only {best:.0%} sure: added to your review queue")
        else:
            label = friendly_name(st)
            sights = [x for x in item["sightings"] if x["name"] == st and x["confident"]]
            n = item["counts"].get(st, 1)
            when = ", ".join(_secs(x["start"]) for x in sights[:3]) if item["kind"] == "video" else ""
            best = max((x["best_conf"] for x in sights), default=0)
            many = f"{n} at once, " if n > 1 else ""
            sub = (f"{many}seen at {when} · {best:.0%} sure" if when else f"{many}{best:.0%} sure")
            if item.get("night"):
                sub += " · night"
            if item.get("stopped_early"):
                sub += " · stopped at first sighting"
            self.feed("found" if st == self.target else "other", f"{label} found in {name}", sub)
        for x in item.get("sightings", []):
            self.log("INFO", f"detection file={name} class={x['name']} conf={x['best_conf']:.2f} "
                             f"t={_secs(x['start'])}-{_secs(x['end'])} track={x.get('track')} confident={x['confident']}")

    def _error_item(self, path: Path, camera: str, err: str) -> Dict:
        return {"file": str(path), "name": path.name, "kind": "video" if path.suffix.lower() in VIDEO_EXTS else "photo",
                "camera": camera, "datetime": _iso(file_time(path)), "status": "error", "error": err,
                "sightings": [], "tracks": [], "counts": {}, "clips": []}

    # ------------------------------------------------------------------ videos
    def scan_video(self, path: Path, camera: str) -> Optional[Dict]:
        info = video_info(path)
        if not info.get("ok"):
            return self._error_item(path, camera, "could not open video")
        fps, mode = info["fps"], self.s.mode
        step = max(1, int(round(fps / SAMPLE_FPS[mode])))
        # Camera traps trigger on movement, so the animal is often only on screen for the first
        # half-second or so. Check that opening stretch far more often in every scan type.
        dense_step = max(1, int(round(fps / DENSE_START_FPS)))
        dense_until = int(DENSE_START_S * fps)
        # Every detection starts a track (min_hits=1): one confident frame is a sighting,
        # one unsure frame goes to "Needs a look".
        tracker = Tracker(max_gap_s=max(1.5, 3 * step / fps), min_hits=1)
        reader = FrameReader(path, info["frames"], dense_step, dense_until, step)
        t_start, paused_s = time.time(), 0.0
        cut_short = ""
        limit_s = max(FILE_TIME_LIMIT_S, 60 * (info["duration"] or 0))
        sampled, night_votes, frame_i = 0, 0, 0
        best_frames: Dict[int, Tuple[float, float, np.ndarray, List[Dict]]] = {}   # track id -> (conf, t, frame, items)
        counts: Dict[str, int] = {}
        stopped_early = False
        try:
            while True:
                if self.ctl.cancel.is_set():
                    return None
                tp = time.time()
                self.ctl.wait_if_paused()
                paused_s += time.time() - tp
                if time.time() - t_start - paused_s > limit_s:
                    cut_short = f"took over {limit_s:.0f} s"
                    break
                got = reader.next(timeout=0.5)
                if got is None:                                   # nothing yet: is the decoder stuck?
                    if reader.silent_for() > READ_TIMEOUT_S:
                        cut_short = f"the video reader stopped responding"
                        break
                    continue
                if got[0] == "end":
                    break
                _, frame_i, frame = got
                t = frame_i / fps
                sampled += 1
                if info["frames"] and sampled % 8 == 0:
                    self.report({"type": "file_progress", "fraction": min(1.0, frame_i / info["frames"])})
                if sampled <= 3:
                    night_votes += is_night(frame)
                dets = self._detect(frame)
                seen = tracker.update(t, dets)
                live: Dict[str, int] = {}
                items = []
                for tr in seen:
                    p = tr.points[-1]
                    items.append({"box": p["box"], "conf": p["conf"], "name": p["name"], "id": tr.id})
                    if p["conf"] >= self.check and not p.get("blur"):
                        live[p["name"]] = live.get(p["name"], 0) + 1
                for n, c in live.items():
                    counts[n] = max(counts.get(n, 0), c)
                for tr in seen:
                    p = tr.points[-1]
                    if tr.id not in best_frames or p["conf"] > best_frames[tr.id][0]:
                        best_frames[tr.id] = (p["conf"], t, frame, items)
                if mode == "quick" and any(
                        tr.majority_name() == self.target and self.track_verdict(tr)[0] for tr in seen):
                    stopped_early = True
                    break
        finally:
            reader.stop()
        bad_total = reader.bad_total
        if cut_short:
            # Keep what was checked: often only the last moments of a file won't read.
            read_to = frame_i / fps
            self.log("WARN", f"file={path.name} {cut_short} at {read_to:.1f}s of {info['duration']:.1f}s; "
                             f"kept the part already checked")
            if sampled == 0:
                return self._error_item(path, camera, f"couldn't be read ({cut_short})")
        if bad_total:
            self.log("WARN", f"file={path.name} skipped {bad_total} damaged frame(s)")
        tracks = tracker.close()
        rec_time, time_src = video_time(path)
        item = {"file": str(path), "name": path.name, "kind": "video", "camera": camera,
                "datetime": _iso(rec_time), "time_source": time_src,
                **({"warning": f"only the first {frame_i / fps:.1f} s of {info['duration']:.1f} s could be read"}
                   if cut_short else {}),
                "duration": round(info["duration"], 2), "fps": fps, "frames_checked": sampled,
                "width": info["width"], "height": info["height"], "sample_fps": round(fps / step, 2),
                "night": night_votes >= 2, "stopped_early": stopped_early, "counts": counts,
                "sightings": [], "tracks": [], "clips": []}
        stem = f"{_safe(camera)}__{_safe(path.stem)}"
        for tr in tracks:
            confident, why = self.track_verdict(tr)
            if why == "too close to the lens":     # a hand, face or clothing during set-up: not a sighting
                self.log("INFO", f"file={path.name} ignored track {tr.id} ({tr.name}, {tr.best_conf:.0%}): {why}")
                continue
            sight = {"id": f"{stem}__t{tr.id}", "track": tr.id, "name": tr.name, "start": round(tr.start, 2),
                     "end": round(tr.end, 2), "best_conf": round(tr.best_conf, 4), "mean_conf": round(tr.mean_conf, 4),
                     "confident": bool(confident), "review": None, "snapshot": None}
            if why:
                sight["note"] = why
            if tr.id in best_frames:
                conf, t, frame, items = best_frames[tr.id]
                snap = self.out / "snapshots" / f"{stem}__t{tr.id}.jpg"
                img = blur_people(frame.copy(), items) if self.s.blur_people else frame
                _save_jpeg(snap, draw_boxes(img, [i for i in items if i["name"].lower() not in PEOPLE],
                                            self.target, self.confident))
                sight["snapshot"] = str(snap.relative_to(self.out)).replace("\\", "/")
                sight["snapshot_time"] = round(t, 2)
            item["sightings"].append(sight)
            if mode != "quick" or True:   # keep boxes for playback (few in quick mode)
                item["tracks"].append({"id": tr.id, "name": tr.name,
                                       "points": [{"t": p["t"], "box": p["box"], "conf": p["conf"]} for p in tr.points]})
        item["status"] = self._status(item["sightings"])
        if self.s.save_clips and item["sightings"] and mode != "quick":
            item["clips"] = self._write_clips(path, item, stem)
        return item

    def track_verdict(self, tr) -> Tuple[bool, str]:
        """Is this track a confident sighting? If not, why it needs a look ("" if just unsure)."""
        pts = [p for p in tr.points if p["conf"] >= self.check] or tr.points
        if sum(1 for p in pts if p.get("blur")) * 2 >= len(pts):
            return False, "too close to the lens" if tr.best_conf < CLOSE_KEEP_CONF else "very close to the camera"
        if tr.best_conf < self.confident or tr.mean_conf < self.check:
            return False, ""
        if tr.hits == 1 and tr.best_conf < max(ONE_FRAME_MIN, self.confident + 0.15):
            return False, "one frame only"
        return True, ""

    def _status(self, sightings: List[Dict]) -> str:
        names = [x["name"] for x in sightings if x["confident"] and x["name"].lower() not in PEOPLE]
        if self.target in names:
            return self.target
        others = [n for n in names if n != self.target]
        if any(x["name"] == self.target for x in sightings):
            return "check"
        if others:
            return max(set(others), key=others.count)
        return "check" if any(x["name"].lower() not in PEOPLE for x in sightings) else "empty"

    def _write_clips(self, path: Path, item: Dict, stem: str) -> List[Dict]:
        """One short annotated clip per visit (overlapping sightings merged), max 30 s each."""
        spans = sorted((max(0.0, x["start"] - 1.0), min(item["duration"] or x["end"] + 1, x["end"] + 1.0))
                       for x in item["sightings"] if x["name"].lower() not in PEOPLE)
        visits: List[List[float]] = []
        for a, b in spans:
            if visits and a <= visits[-1][1] + 1.0:
                visits[-1][1] = max(visits[-1][1], b)
            else:
                visits.append([a, b])
        clips = []
        cap = open_video(path)
        try:
            fps = item["fps"]
            for k, (a, b) in enumerate(visits, 1):
                b = min(b, a + 30.0)
                dst = self.out / "clips" / f"{stem}__visit{k}.mp4"
                dst.parent.mkdir(parents=True, exist_ok=True)
                writer = _video_writer(dst, fps, item["width"], item["height"])
                if writer is None:
                    break
                cap.set(cv2.CAP_PROP_POS_MSEC, a * 1000)
                t = a
                while t <= b:
                    if self.ctl.cancel.is_set():
                        break
                    ok, frame = cap.read()
                    if not ok:
                        break
                    t = (cap.get(cv2.CAP_PROP_POS_MSEC) or t * 1000) / 1000
                    boxes = boxes_at(item["tracks"], t, item.get("sample_fps", 4))
                    if self.s.blur_people:
                        frame = blur_people(frame, boxes)
                    writer.write(draw_boxes(frame, [x for x in boxes if x["name"].lower() not in PEOPLE],
                                            self.target, self.confident))
                writer.release()
                clips.append({"path": str(dst.relative_to(self.out)).replace("\\", "/"), "start": round(a, 2),
                              "end": round(b, 2)})
        finally:
            cap.release()
        return clips

    # ------------------------------------------------------------------ photos
    def scan_photo(self, path: Path, camera: str, burst: Optional[int]) -> Dict:
        frame = _imread(path)
        if frame is None:
            return self._error_item(path, camera, "could not open photo")
        dets = self._detect(frame)
        h, w = frame.shape[:2]
        item = {"file": str(path), "name": path.name, "kind": "photo", "camera": camera,
                "datetime": _iso(photo_time(path)), "width": w, "height": h, "burst": burst,
                "night": is_night(frame), "sightings": [], "tracks": [], "clips": [], "counts": {}}
        stem = f"{_safe(camera)}__{_safe(path.stem)}"
        items = []
        dets = [d for d in dets if not d.get("blur") or d["conf"] >= CLOSE_KEEP_CONF]   # against the lens: not a sighting
        for k, d in enumerate(sorted(dets, key=lambda d: -d["conf"]), 1):
            confident = d["conf"] >= self.confident and not d.get("blur")
            items.append({**d, "id": k})
            item["sightings"].append({"id": f"{stem}__d{k}", "track": k, "name": d["name"], "start": 0, "end": 0,
                                      "best_conf": d["conf"], "mean_conf": d["conf"], "confident": confident,
                                      "review": None, "box": d["box"], "snapshot": None,
                                      **({"note": "too close to the lens"} if d.get("blur") else {})})
            if d["conf"] >= self.check and d["name"].lower() not in PEOPLE:
                item["counts"][d["name"]] = item["counts"].get(d["name"], 0) + 1
        if items:
            snap = self.out / "snapshots" / f"{stem}.jpg"
            img = blur_people(frame.copy(), items) if self.s.blur_people else frame
            _save_jpeg(snap, draw_boxes(img, [i for i in items if i["name"].lower() not in PEOPLE],
                                        self.target, self.confident))
            for x in item["sightings"]:
                x["snapshot"] = str(snap.relative_to(self.out)).replace("\\", "/")
        item["status"] = self._status(item["sightings"])
        return item


# --------------------------------------------------------------------------- #
# Playback, sorting, export helpers
# --------------------------------------------------------------------------- #
def boxes_at(tracks: Sequence[Dict], t: float, sample_fps: float = 4.0) -> List[Dict]:
    """Boxes at time t, moved smoothly between the sampled frames (what playback draws)."""
    out = []
    hold = 1.5 / max(sample_fps, 0.5)
    for tr in tracks:
        pts = tr["points"]
        if not pts or t < pts[0]["t"] - hold or t > pts[-1]["t"] + hold:
            continue
        prev = max((p for p in pts if p["t"] <= t), key=lambda p: p["t"], default=None)
        nxt = min((p for p in pts if p["t"] >= t), key=lambda p: p["t"], default=None)
        if prev and nxt and nxt["t"] - prev["t"] <= 3 * hold and nxt is not prev:
            f = (t - prev["t"]) / (nxt["t"] - prev["t"])
            box = [a + (b - a) * f for a, b in zip(prev["box"], nxt["box"])]
            conf = prev["conf"] + (nxt["conf"] - prev["conf"]) * f
        else:
            p = prev or nxt
            if abs(p["t"] - t) > hold:
                continue
            box, conf = p["box"], p["conf"]
        out.append({"box": box, "conf": conf, "name": tr["name"], "id": tr["id"]})
    return out


def final_status(item: Dict, target: str) -> str:
    """Status after the user's review: a confirmed possible sighting counts; rejected ones don't."""
    if item["status"] == "error":
        return "error"
    kept = []
    for x in item["sightings"]:
        if x.get("review") == "no":
            continue
        if x.get("review") == "yes":
            kept.append((x["name"], True))
        else:
            kept.append((x["name"], x["confident"]))
    names = [n for n, ok in kept if ok and n.lower() not in PEOPLE]
    if target in names:
        return target
    if any(n == target for n, _ in kept):
        return "check"
    if names:
        return max(set(names), key=names.count)
    return "check" if any(n.lower() not in PEOPLE for n, _ in kept) else "empty"


SORT_FOLDERS = {"check": "Needs a look", "empty": "Empty", "error": "Couldn't open"}


def sort_files(results: Dict, out_dir: Path) -> int:
    """Copy each file into a folder named after what was found. Originals stay put."""
    base = Path(out_dir) / "Sorted"
    n = 0
    for item in results["files"]:
        st = final_status(item, results["target"])
        folder = base / SORT_FOLDERS.get(st, friendly_name(st))
        folder.mkdir(parents=True, exist_ok=True)
        src = Path(item["file"])
        dst = folder / (f"{_safe(item['camera'])}__{src.name}" if (folder / src.name).exists() else src.name)
        try:
            if not dst.exists():
                shutil.copy2(src, dst)
            n += 1
        except OSError:
            pass
    return n


def _video_writer(dst: Path, fps: float, w: int, h: int):
    for code in ("avc1", "mp4v"):
        wr = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*code), fps, (w, h))
        if wr.isOpened():
            return wr
        wr.release()
    return None


def _imread(path: Path) -> Optional[np.ndarray]:
    data = np.fromfile(str(path), dtype=np.uint8)   # works with non-ASCII Windows paths
    if data.size == 0:
        return None
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)      # applies the photo's rotation tag
    return img


def _iou(a, b) -> float:
    from .tracker import iou
    return iou(tuple(a), tuple(b))


def _iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat(timespec="seconds") if dt else None


def _safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(s))[:80]


def _n(k: int, word: str) -> str:
    return f"{k} {word}{'' if k == 1 else 's'}"


def _brief(item: Dict) -> Dict:
    return {k: item.get(k) for k in ("name", "kind", "status", "counts", "night", "stopped_early")}
