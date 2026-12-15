"""Run an exported YOLO model (.onnx) with ONNX Runtime.

No PyTorch or Ultralytics needed, which keeps the app small and fast on
ordinary laptops. Handles both kinds of Ultralytics ONNX output:

* raw head, shape (1, 4 + classes, N): boxes as centre/size plus a score per
  class, needing non-maximum suppression (NMS);
* end-to-end, shape (1, N, 6): x1, y1, x2, y2, score, class, already filtered.

Class names, input size and the model's own description are read from the
metadata Ultralytics writes into the file.
"""
from __future__ import annotations

import ast
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class Detection:
    cls: int
    name: str
    conf: float
    box: Tuple[float, float, float, float]   # x1, y1, x2, y2 in original image pixels

    def to_dict(self) -> Dict:
        return {"cls": self.cls, "name": self.name, "conf": round(float(self.conf), 4),
                "box": [round(float(v), 1) for v in self.box]}


def _parse_meta_value(value: str):
    try:
        return ast.literal_eval(value)
    except Exception:
        return value


_INFO_CACHE: Dict = {}


def read_model_info(path: str) -> Dict:
    """Names, input size and description from an Ultralytics ONNX file, without running it.
    Loading a model takes a while, so the answer is kept until the file changes."""
    import onnxruntime as ort

    st = os.stat(path)
    key = (os.path.abspath(path), st.st_mtime_ns, st.st_size)
    if key not in _INFO_CACHE:
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        _INFO_CACHE[key] = _model_info(sess, path)
    return dict(_INFO_CACHE[key])


def _model_info(sess, path: str) -> Dict:
    meta = {k: _parse_meta_value(v) for k, v in sess.get_modelmeta().custom_metadata_map.items()}
    names = meta.get("names")
    if isinstance(names, dict):
        names = {int(k): str(v) for k, v in names.items()}
    elif isinstance(names, (list, tuple)):
        names = {i: str(n) for i, n in enumerate(names)}
    inp = sess.get_inputs()[0]
    shape = inp.shape
    imgsz = meta.get("imgsz")
    if isinstance(imgsz, (list, tuple)) and len(imgsz) == 2:
        h, w = int(imgsz[0]), int(imgsz[1])
    elif isinstance(shape[2], int) and isinstance(shape[3], int):
        h, w = shape[2], shape[3]
    else:
        h = w = 640
    out = sess.get_outputs()[0].shape
    # YOLOv5-style export (e.g. MegaDetector v5): (1, N, 5 + classes) with an objectness score,
    # and no class names inside the file.
    fmt = "ultralytics"
    if not names and len(out) == 3 and isinstance(out[2], int) and out[2] > 5 and \
            (not isinstance(out[1], int) or out[1] > out[2]):
        fmt = "yolov5"
    sidecar = os.path.splitext(path)[0] + ".json"   # optional names (and size) file next to the model
    if os.path.exists(sidecar) and (not names or not meta.get("imgsz")):
        try:
            import json
            with open(sidecar, "r", encoding="utf-8") as f:
                side = json.load(f)
            n = side.get("names")
            if not names and n:
                names = {int(k): str(v) for k, v in (n.items() if isinstance(n, dict) else enumerate(n))}
            sz = side.get("imgsz")
            if not meta.get("imgsz") and not (isinstance(shape[2], int) and isinstance(shape[3], int)) \
                    and isinstance(sz, list) and len(sz) == 2:
                h, w = int(sz[0]), int(sz[1])
        except Exception:
            pass
    if not names:
        if fmt == "yolov5":
            nc = out[2] - 5
            base = os.path.basename(path).lower()
            if nc == 3 and ("md" in base or "megadetector" in base):   # MegaDetector v5
                names = {0: "animal", 1: "person", 2: "vehicle"}
            else:
                names = {i: f"class {i}" for i in range(nc)}
        else:   # fall back to counting class channels in a raw head
            nc = (out[1] - 4) if len(out) == 3 and isinstance(out[1], int) and out[1] > 4 else 1
            base = os.path.basename(path).lower()
            if ("mdv" in base or "megadetector" in base) and nc in (1, 3):   # MegaDetector v6
                names = {0: "animal", 1: "person", 2: "vehicle"}
            else:
                names = {i: f"class {i}" for i in range(nc)}
    return {
        "path": os.path.abspath(path),
        "file": os.path.basename(path),
        "names": names,
        "imgsz": [h, w],
        "description": str(meta.get("description", "")),
        "date": str(meta.get("date", "")),
        "version": str(meta.get("version", "")),
        "end2end": bool(fmt == "ultralytics" and len(out) == 3 and isinstance(out[2], int) and out[2] == 6),
        "format": fmt,
    }


def unpack_model_zip(zip_path: str, dest_dir: str) -> str:
    """Unpack a model zip as published by Microsoft's Sparrow model zoo (model.onnx, labels.txt,
    manifest.toml) into dest_dir as <zip name>.onnx plus a <zip name>.json with its class names
    (and image size, if the manifest gives one). Returns the .onnx path."""
    import json, re, zipfile
    stem = re.sub(r"^camera_trap__detector__", "", os.path.splitext(os.path.basename(zip_path))[0])
    os.makedirs(dest_dir, exist_ok=True)
    out = os.path.join(dest_dir, stem + ".onnx")
    with zipfile.ZipFile(zip_path) as z:
        members = z.namelist()
        onnx = [m for m in members if m.lower().endswith(".onnx")]
        if not onnx:
            raise ValueError("no model inside the zip")
        with z.open(sorted(onnx, key=len)[0]) as src, open(out, "wb") as dst:
            dst.write(src.read())
        side = {}
        lab = [m for m in members if os.path.basename(m).lower() in ("labels.txt", "classes.txt")]
        if lab:
            names = []
            for line in z.read(lab[0]).decode("utf-8", "ignore").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                m = re.match(r"^\s*\d+\s*[:,\t ]\s*(.+)$", line)      # "0: animal", "0 animal", "0,animal"
                names.append((m.group(1) if m else line).strip().strip('"'))
            if names:
                side["names"] = names
        man = [m for m in members if os.path.basename(m).lower() == "manifest.toml"]
        if man:
            text = z.read(man[0]).decode("utf-8", "ignore")
            side["manifest"] = text
            size = re.search(r"(?:input_size|imgsz|image_size|input_shape)\s*=\s*\[?\s*(\d+)\s*(?:,\s*(\d+))?", text)
            if size:
                h = int(size.group(1)); w = int(size.group(2) or h)
                side["imgsz"] = [h, w]
    with open(out[:-5] + ".json", "w", encoding="utf-8") as f:
        json.dump(side, f, indent=1)
    return out


def _providers() -> List[str]:
    import onnxruntime as ort

    available = ort.get_available_providers()
    # DirectML (Windows graphics cards) when the onnxruntime-directml package is installed.
    preferred = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if p in available]
    return preferred + ["CPUExecutionProvider"]


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> List[int]:
    """Indices kept by greedy non-maximum suppression (boxes as x1, y1, x2, y2)."""
    order = scores.argsort()[::-1]
    keep: List[int] = []
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    while order.size:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest]); yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest]); yy2 = np.minimum(y2[i], y2[rest])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        inside = inter / (areas[rest] + 1e-9)       # how much of the weaker box lies within this one
        order = rest[(iou < iou_thr) & (inside < 0.85)]
    return keep


def merge_split_boxes(dets: List["Detection"]) -> List["Detection"]:
    """Join two boxes of the same class that cover two halves of one animal.

    With an unusual pose (e.g. a squirrel stretched head-down along a trunk) the model can give
    the head and body one box and the tail another. They hardly overlap, so NMS keeps both.
    Two boxes are joined only when one sits directly above the other (lined up across most of the
    narrower box's width), they touch or overlap a little, together they make the tall, thin shape
    of one stretched-out animal (at least twice as tall as wide), and at least one of them is a weak
    detection (under 50%). Side-by-side boxes are never joined.
    """
    out = list(dets)
    merged = True
    while merged:
        merged = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                a, b = out[i], out[j]
                if a.cls != b.cls:
                    continue
                ax1, ay1, ax2, ay2 = a.box; bx1, by1, bx2, by2 = b.box
                aw, ah, bw, bh = ax2 - ax1, ay2 - ay1, bx2 - bx1, by2 - by1
                xo = min(ax2, bx2) - max(ax1, bx1)        # overlap across
                yo = min(ay2, by2) - max(ay1, by1)        # overlap up and down
                ux1, uy1, ux2, uy2 = min(ax1, bx1), min(ay1, by1), max(ax2, bx2), max(ay2, by2)
                uw, uh = ux2 - ux1, uy2 - uy1
                # Only top-and-bottom halves of one tall, stretched-out animal. Boxes side by side are
                # never joined: two squirrels sitting next to each other at a feeder look just like that.
                # ...and at least one half is a weak detection: two real squirrels are usually both confident.
                stacked = xo >= 0.6 * min(aw, bw) and yo >= -0.1 * min(ah, bh) and yo < 0.5 * min(ah, bh) \
                    and 2.0 * uw <= uh <= 4.0 * uw and min(a.conf, b.conf) < 0.5
                if stacked:
                    keep = a if a.conf >= b.conf else b
                    out[i] = Detection(keep.cls, keep.name, max(a.conf, b.conf), (ux1, uy1, ux2, uy2))
                    del out[j]
                    merged = True
                    break
            if merged:
                break
    return out


def letterbox(img: np.ndarray, size: Tuple[int, int]) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resize keeping the shape, pad to size with grey (as Ultralytics does)."""
    h, w = img.shape[:2]
    th, tw = size
    r = min(th / h, tw / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nh, nw) != (h, w) else img
    top, left = (th - nh) / 2, (tw - nw) / 2
    out = cv2.copyMakeBorder(resized, int(round(top - 0.1)), int(round(th - nh - top + 0.1)),
                             int(round(left - 0.1)), int(round(tw - nw - left + 0.1)),
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, r, (left, top)


class OnnxDetector:
    """A YOLO detector exported to ONNX. `detect(frame_bgr)` returns Detections."""

    def __init__(self, path: str, *, iou: float = 0.6, threads: Optional[int] = None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(path, sess_options=opts, providers=_providers())
        self.info = _model_info(self.sess, path)
        self.names: Dict[int, str] = self.info["names"]
        self.size = tuple(self.info["imgsz"])
        self.input_name = self.sess.get_inputs()[0].name
        self.iou = iou
        self.provider = self.sess.get_providers()[0]

    def class_id(self, name: str) -> Optional[int]:
        for i, n in self.names.items():
            if n.lower() == name.lower():
                return i
        return None

    def detect(self, frame_bgr: np.ndarray, conf: float = 0.25) -> List[Detection]:
        img, r, (padx, pady) = letterbox(frame_bgr, self.size)
        blob = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.sess.run(None, {self.input_name: blob})[0]
        return self._decode(out, conf, r, padx, pady, frame_bgr.shape[:2])

    def _decode(self, out: np.ndarray, conf: float, r: float, padx: float, pady: float,
                shape: Tuple[int, int]) -> List[Detection]:
        out = np.asarray(out)
        if out.ndim == 3:
            out = out[0]
        if self.info.get("format") == "yolov5":                 # N x (5 + nc), objectness * class score
            if not len(out):
                return []
            obj = out[:, 4:5]
            cls_scores = out[:, 5:] * obj
            classes = cls_scores.argmax(1)
            scores = cls_scores[np.arange(len(out)), classes]
            m = scores >= conf
            pred, scores, classes = out[m], scores[m], classes[m]
            cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
            boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
            keep: List[int] = []
            for c in np.unique(classes):
                idx = np.where(classes == c)[0]
                keep += [int(idx[k]) for k in nms(boxes[idx], scores[idx], self.iou)]
            keep.sort(key=lambda i: -scores[i])
            boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
        elif out.shape[-1] == 6 and out.shape[0] != 6:        # end-to-end: N x 6
            rows = out[out[:, 4] >= conf]
            boxes, scores, classes = rows[:, :4].copy(), rows[:, 4], rows[:, 5].astype(int)
        else:                                                   # raw head: (4 + nc) x N
            channels = 4 + len(self.names)
            pred = out.T if out.shape[0] == channels else out   # rows = candidates
            if not len(pred):
                return []
            cls_scores = pred[:, 4:]
            classes = cls_scores.argmax(1)
            scores = cls_scores[np.arange(len(pred)), classes]
            m = scores >= conf
            pred, scores, classes = pred[m], scores[m], classes[m]
            cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
            boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
            keep: List[int] = []
            for c in np.unique(classes):                        # NMS per class
                idx = np.where(classes == c)[0]
                keep += [int(idx[k]) for k in nms(boxes[idx], scores[idx], self.iou)]
            keep.sort(key=lambda i: -scores[i])
            boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
        h, w = shape
        dets: List[Detection] = []
        for b, s, c in zip(boxes, scores, classes):
            x1 = float(np.clip((b[0] - padx) / r, 0, w)); y1 = float(np.clip((b[1] - pady) / r, 0, h))
            x2 = float(np.clip((b[2] - padx) / r, 0, w)); y2 = float(np.clip((b[3] - pady) / r, 0, h))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            dets.append(Detection(int(c), self.names.get(int(c), str(int(c))), float(s), (x1, y1, x2, y2)))
        return merge_split_boxes(dets)
