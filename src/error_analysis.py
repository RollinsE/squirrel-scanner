"""What does the model get wrong for one class (red squirrels by default)?

Runs the model over the test images at a chosen confidence and compares every
prediction with the labels:

* hit          - a red squirrel found as red
* missed       - a red squirrel with no box at all
* confused     - a red squirrel boxed as another class (e.g. grey)
* false alarm  - a red box where there is no red squirrel
                 (either on another animal, or on background)

Red squirrels are also grouped by how big they look *to the model* (after the
image is shrunk to the training size): small < 32 px, medium < 96 px, large.
That shows whether distant squirrels are the problem.

Example images of each mistake are saved with the boxes drawn and a zoomed-in
panel, so small, distant squirrels can actually be seen.
"""

from __future__ import annotations

import json
import os
import shutil
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from src.logger import component_stage, log_stage
from src.progress import progress

IOU_MATCH = 0.5
POOR_BOX_MIN = 0.1   # some overlap: the model found the squirrel, but its box doesn't line up
SIZE_BUCKETS = (("small", 32 ** 2), ("medium", 96 ** 2), ("large", float("inf")))
GALLERY_LIMITS = {"missed": 40, "poor_box": 30, "confused": 20, "false_alarm": 20}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

Box = Tuple[float, float, float, float]


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
def iou(a: Box, b: Box) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def size_bucket(box: Box, image_wh: Tuple[int, int], imgsz: int) -> str:
    """Size of a box as the model sees it, after the long side is scaled to imgsz."""
    scale = imgsz / max(image_wh)
    area = (box[2] - box[0]) * scale * (box[3] - box[1]) * scale
    for name, limit in SIZE_BUCKETS:
        if area < limit:
            return name
    return "large"


def match_image(
    gts: Sequence[Tuple[int, Box]],
    preds: Sequence[Tuple[int, float, Box]],
    focus: int,
    iou_thr: float = IOU_MATCH,
) -> Dict[str, List[Dict[str, Any]]]:
    """Pure function: sort one image's focus-class labels and predictions into outcomes."""
    out: Dict[str, List[Dict[str, Any]]] = {"hit": [], "poor_box": [], "missed": [], "confused": [],
                                            "false_alarm": []}
    order = sorted(range(len(preds)), key=lambda i: -preds[i][1])
    used: set = set()

    focus_gts = [(i, g) for i, g in enumerate(gts) if g[0] == focus]
    unmatched: List[Tuple[int, Box]] = []
    for gi, (_, gbox) in focus_gts:
        best, best_iou = None, iou_thr
        for pi in order:
            if pi in used or preds[pi][0] != focus:
                continue
            v = iou(gbox, preds[pi][2])
            if v >= best_iou:
                best, best_iou = pi, v
        if best is None:
            unmatched.append((gi, gbox))
        else:
            used.add(best)
            out["hit"].append({"gt": gbox, "pred": preds[best][2], "conf": preds[best][1]})

    # Found, but the box doesn't line up (e.g. label includes a long tail the model left out, or the
    # model's box swallows nearby foliage). Not a miss and not a false alarm: reported on its own.
    still: List[Tuple[int, Box]] = []
    for gi, gbox in unmatched:
        best, best_iou = None, POOR_BOX_MIN
        for pi in order:
            if pi in used or preds[pi][0] != focus:
                continue
            v = iou(gbox, preds[pi][2])
            if v >= best_iou:
                best, best_iou = pi, v
        if best is None:
            still.append((gi, gbox))
        else:
            used.add(best)
            out["poor_box"].append({"gt": gbox, "pred": preds[best][2], "conf": preds[best][1], "iou": best_iou})
    unmatched = still

    for gi, gbox in unmatched:
        other = max(((pi, iou(gbox, preds[pi][2])) for pi in order if preds[pi][0] != focus),
                    key=lambda t: t[1], default=(None, 0.0))
        if other[0] is not None and other[1] >= iou_thr:
            p = preds[other[0]]
            out["confused"].append({"gt": gbox, "pred": p[2], "pred_cls": p[0], "conf": p[1]})
        else:
            out["missed"].append({"gt": gbox})

    for pi in order:
        cls, conf, pbox = preds[pi]
        if cls != focus or pi in used:
            continue
        on_other = max((iou(pbox, g[1]) for g in gts if g[0] != focus), default=0.0)
        out["false_alarm"].append({"pred": pbox, "conf": conf,
                                   "on": "another animal" if on_other >= iou_thr else "background"})
    return out


def read_labels(label_path: str, wh: Tuple[int, int]) -> List[Tuple[int, Box]]:
    w, h = wh
    boxes: List[Tuple[int, Box]] = []
    if not os.path.isfile(label_path):
        return boxes
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            c, xc, yc, bw, bh = int(float(parts[0])), *map(float, parts[1:5])
            boxes.append((c, ((xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h)))
    return boxes


# --------------------------------------------------------------------------- #
# Pictures
# --------------------------------------------------------------------------- #
def _font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow
        return ImageFont.load_default()


def save_case_image(image_path: str, dst: str, title: str, focus_box: Box,
                    labelled: Sequence[Tuple[str, Box, str]]) -> None:
    """Full frame with boxes, plus a zoomed panel around the case's box when it is small in the frame."""
    from PIL import Image, ImageDraw, ImageOps

    with Image.open(image_path) as im:
        # Honour the photo's rotation tag, as Ultralytics and Roboflow do; otherwise a
        # camera image tagged "rotate 180" is drawn upright with its boxes in the wrong place.
        im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    draw = ImageDraw.Draw(im)
    lw = max(2, round(max(w, h) / 400))
    # Boxes only: captions on the photo hid the squirrel or overlapped each other. What each box
    # is goes in the title instead (green = label, red = model with its confidence).
    for _, box, colour in labelled:
        draw.rectangle(box, outline=colour, width=lw)
    model_boxes = [text for text, _, colour in labelled if colour == "#ff5544"]

    bw, bh = focus_box[2] - focus_box[0], focus_box[3] - focus_box[1]
    half = max(bw, bh, 40) * 1.6
    cx, cy = (focus_box[0] + focus_box[2]) / 2, (focus_box[1] + focus_box[3]) / 2
    crop = im.crop((int(max(0, cx - half)), int(max(0, cy - half)), int(min(w, cx + half)), int(min(h, cy + half))))

    # The zoomed panel only helps when the squirrel is small in the frame; for a large one the
    # "zoom" would be nearly the whole photo again, so show the photo once, bigger.
    zoomed = crop.width * crop.height < 0.5 * w * h
    H = 360 if zoomed else 480
    full = im.resize((max(1, w * H // h), H))
    zoom = crop.resize((max(1, crop.width * H // max(1, crop.height)), H)) if zoomed else None
    lines = title.split("   ")
    if model_boxes and len(lines) > 1:
        lines[1] += f" ({', '.join(model_boxes)})"
    bar = 10 + 20 * len(lines)
    canvas = Image.new("RGB", (full.width + (zoom.width + 8 if zoom else 0), H + bar), (20, 20, 20))
    canvas.paste(full, (0, bar))
    d = ImageDraw.Draw(canvas)
    if zoom:
        canvas.paste(zoom, (full.width + 8, bar))
        d.rectangle((full.width + 8, bar, full.width + 98, bar + 22), fill=(20, 20, 20))
        d.text((full.width + 14, bar + 3), "zoomed in", fill=(255, 255, 255), font=_font(15))
    for i, line in enumerate(lines):
        d.text((8, 6 + 20 * i), line, fill=(255, 255, 255) if i == 0 else (190, 190, 190), font=_font(16))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    canvas.save(dst, quality=88)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def _split_images(data_yaml: str, split: str) -> List[str]:
    with open(data_yaml, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    root = data.get("path") or os.path.dirname(data_yaml)
    rel = data.get(split) or data.get("val")
    folder = rel if os.path.isabs(rel) else os.path.join(root, rel)
    return sorted(os.path.join(folder, n) for n in os.listdir(folder)
                  if os.path.splitext(n)[1].lower() in IMAGE_EXTS)


def _label_path(image_path: str) -> str:
    folder, name = os.path.split(image_path)
    return os.path.join(os.path.dirname(folder), "labels", os.path.splitext(name)[0] + ".txt")


def analyse_errors(
    *,
    weights: str,
    data_yaml: str,
    split: str,
    focus_class: str,
    conf: float,
    imgsz: int,
    device: str,
    out_dir: str,
    LOG,
    tag: str,
) -> Dict[str, Any]:
    """Run the model over a split and report/collect its mistakes for focus_class."""
    cache = os.path.join(out_dir, "error_analysis.json")
    st = os.stat(weights)
    key = {"version": 5, "weights_mtime": int(st.st_mtime), "weights_size": st.st_size, "split": split,
           "focus_class": focus_class, "conf": round(conf, 3), "imgsz": imgsz}
    try:
        with open(cache, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("key") == key:
            return cached
    except Exception:
        pass

    with open(data_yaml, "r", encoding="utf-8") as f:
        names = (yaml.safe_load(f) or {}).get("names") or []
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=int)]
    names = [str(n) for n in names]
    if focus_class not in names:
        return {}
    focus = names.index(focus_class)

    from ultralytics import YOLO

    images = _split_images(data_yaml, split)
    model = YOLO(weights)
    counts = {"hit": 0, "poor_box": 0, "missed": 0, "confused": 0, "false_alarm": 0}
    by_size = {name: {"total": 0, "found": 0} for name, _ in SIZE_BUCKETS}
    confused_as: Dict[str, int] = {}
    alarms_on: Dict[str, int] = {"another animal": 0, "background": 0}
    saved = {k: 0 for k in GALLERY_LIMITS}
    gallery_dir = os.path.join(out_dir, "error_analysis")
    for kind in GALLERY_LIMITS:   # clear pictures from any earlier analysis so folders never mix runs
        shutil.rmtree(os.path.join(gallery_dir, kind), ignore_errors=True)

    with component_stage(LOG, f"{tag}:ErrorAnalysis", split=split, focus_class=focus_class, conf=conf):
        # One image at a time: given a list, Ultralytics loads every image into memory first,
        # which can exhaust Colab's RAM with large camera-trap frames.
        for img_path in progress(images, f"Checking {focus_class} on {split}"):
            r = model.predict(source=img_path, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
            h, w = r.orig_shape[:2]
            gts = read_labels(_label_path(img_path), (w, h))
            preds = []
            if r.boxes is not None and len(r.boxes):
                for xyxy, c, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                    preds.append((int(c), float(p), tuple(xyxy)))
            m = match_image(gts, preds, focus)

            for case in m["hit"] + m["poor_box"]:
                by_size[size_bucket(case["gt"], (w, h), imgsz)]["found"] += 1
            for kind in ("hit", "poor_box", "missed", "confused"):
                for case in m[kind]:
                    by_size[size_bucket(case["gt"], (w, h), imgsz)]["total"] += 1
            for kind in counts:
                counts[kind] += len(m[kind])
            for case in m["confused"]:
                other = names[case["pred_cls"]]
                confused_as[other] = confused_as.get(other, 0) + 1
            for case in m["false_alarm"]:
                alarms_on[case["on"]] += 1

            # Gallery: one picture per case, up to the limits.
            stem = os.path.splitext(os.path.basename(img_path))[0]
            for kind in ("missed", "poor_box", "confused", "false_alarm"):
                for k, case in enumerate(m[kind]):
                    if saved[kind] >= GALLERY_LIMITS[kind]:
                        break
                    if kind == "missed":
                        size = size_bucket(case["gt"], (w, h), imgsz)
                        near = max(((pc, pp, pb, iou(case["gt"], pb)) for pc, pp, pb in preds),
                                   key=lambda t: t[3], default=None)
                        if near is None or near[3] <= 0:
                            why = "nothing detected here"
                        else:
                            why = (f"model's box overlaps the label only {near[3]:.0%} "
                                   f"(needs {IOU_MATCH:.0%})")
                        title = f"MISSED {focus_class} ({size}): {why}   green = label, red = model"
                        boxes = [(f"{focus_class} (label, missed)", case["gt"], "#33dd55")]
                        boxes += [(f"{names[g[0]]} (label)", g[1], "#33dd55") for g in gts if g[1] != case["gt"]]
                        boxes += [(f"{names[pc]} {pp:.2f}", pb, "#ff5544") for pc, pp, pb in preds]
                        focus_box = case["gt"]
                    elif kind == "poor_box":
                        size = size_bucket(case["gt"], (w, h), imgsz)
                        title = (f"FOUND {focus_class} ({size}), but the boxes don't line up: overlap {case['iou']:.0%} "
                                 f"(scoring needs {IOU_MATCH:.0%})   green = label, red = model")
                        boxes = [(f"{focus_class} (label)", case["gt"], "#33dd55"),
                                 (f"{focus_class} {case['conf']:.2f}", case["pred"], "#ff5544")]
                        boxes += [(f"{names[g[0]]} (label)", g[1], "#33dd55") for g in gts if g[1] != case["gt"]]
                        focus_box = case["gt"]
                    elif kind == "confused":
                        size = size_bucket(case["gt"], (w, h), imgsz)
                        title = f"{focus_class} called {names[case['pred_cls']]} ({size})   green = label, red = model"
                        boxes = [(f"{focus_class} (label)", case["gt"], "#33dd55"),
                                 (f"{names[case['pred_cls']]} {case['conf']:.2f}", case["pred"], "#ff5544")]
                        boxes += [(f"{names[g[0]]} (label)", g[1], "#33dd55") for g in gts if g[1] != case["gt"]]
                        focus_box = case["gt"]
                    else:
                        title = f"FALSE ALARM: {focus_class} {case['conf']:.2f} on {case['on']}   green = label, red = model"
                        boxes = [(f"{focus_class} {case['conf']:.2f}", case["pred"], "#ff5544")]
                        boxes += [(f"{names[g[0]]} (label)", g[1], "#33dd55") for g in gts]
                        focus_box = case["pred"]
                    save_case_image(img_path, os.path.join(gallery_dir, kind, f"{saved[kind]:03d}_{stem}_{k}.jpg"),
                                    title, focus_box, boxes)
                    saved[kind] += 1

        total = counts["hit"] + counts["poor_box"] + counts["missed"] + counts["confused"]
        size_table = {name: {**v, "recall": round(v["found"] / v["total"], 3) if v["total"] else None}
                      for name, v in by_size.items()}
        result = {
            "key": key,
            "focus_class": focus_class,
            "split": split,
            "confidence": conf,
            "images": len(images),
            "labelled": total,
            "found": counts["hit"],
            "recall": round(counts["hit"] / total, 3) if total else None,
            "found_box_mismatch": counts["poor_box"],
            "found_any_box": counts["hit"] + counts["poor_box"],
            "recall_any_box": round((counts["hit"] + counts["poor_box"]) / total, 3) if total else None,
            "missed": counts["missed"],
            "called_another_class": counts["confused"],
            "called_as": confused_as,
            "false_alarms": counts["false_alarm"],
            "false_alarms_on": alarms_on,
            "by_size": size_table,
            "size_note": "Size as the model sees it after shrinking to the training size: small < 32 px, "
                         "medium < 96 px across (square-root of area).",
            "gallery_dir": gallery_dir,
        }
        os.makedirs(out_dir, exist_ok=True)
        with open(cache, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4)
        log_stage(LOG, "METRICS", tag, focus_class=focus_class, conf=conf, recall=result["recall"],
                  recall_any_box=result["recall_any_box"], found_box_mismatch=counts["poor_box"],
                  missed=counts["missed"], called_another_class=counts["confused"],
                  false_alarms=counts["false_alarm"],
                  **{f"recall_{n}": v["recall"] for n, v in size_table.items()})
        return result
