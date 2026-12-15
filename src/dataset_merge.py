"""Merge several YOLO detection datasets (e.g. Roboflow exports) into one.

Labels are remapped into one canonical class list and copied into a fresh YOLO
dataset with its own data.yaml. Along the way the merge:

* drops classes you no longer want (``drop_classes``); their images are kept as
  background ("null") images, so they still teach the model what is *not* a target
* removes exact duplicate images, and stops the same image appearing in both the
  training split and the valid/test splits (which would inflate scores)
* finds training images that are the same photo as a valid/test image (e.g. the
  same picture exported by two datasets at different sizes) and optionally removes
  them; frames of the same camera scene with the animal moved are reported, not removed
* counts boxes per class and background images per split
* skips the whole copy when the inputs and options are unchanged since last time
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import yaml

from src.logger import component_stage, log_stage
from src.progress import progress

MERGE_VERSION = 6
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ALIASES: Mapping[str, Tuple[str, ...]] = {
    "train": ("train",),
    "valid": ("valid", "val"),
    "test": ("test",),
}
# Evaluation splits are copied first so that when an image appears in both an
# evaluation split and train, the training copy is the one that gets dropped.
SPLIT_ORDER = ("test", "valid", "train")
NEAR_DUPLICATE_MAX_BITS = 5  # of 64 in the difference hash

DEFAULT_CLASS_ALIASES: Mapping[str, str] = {
    "red": "red",
    "red squirrel": "red",
    "red squirrels": "red",
    "redsquirrel": "red",
    "redsquirrels": "red",
    "grey": "grey",
    "gray": "grey",
    "grey squirrel": "grey",
    "grey squirrels": "grey",
    "gray squirrel": "grey",
    "gray squirrels": "grey",
    "greysquirrel": "grey",
    "greysquirrels": "grey",
    "marten": "marten",
    "martens": "marten",
    "pine marten": "marten",
    "pine martens": "marten",
    "rat": "rat",
    "rats": "rat",
}


# --------------------------------------------------------------------------- #
# Names and CLI parsing
# --------------------------------------------------------------------------- #
def _normalize_name(name: Any) -> str:
    text = str(name).strip().lower()
    text = text.replace("-", " ").replace("_", " ")
    return re.sub(r"\s+", " ", text)


def _safe_slug(text: str) -> str:
    text = str(text).strip().lower()
    text = re.sub(r"[^a-zA-Z0-9._-]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("._-")
    return text or "dataset"


def parse_csv_list(value: Optional[str]) -> Optional[List[str]]:
    if value is None:
        return None
    items = [x.strip() for x in value.split(",") if x.strip()]
    return items or None


def parse_class_map(value: Optional[str]) -> Dict[str, str]:
    """Parse class aliases from CLI text, e.g. ``red squirrels=red,grey squirrels=grey``
    (``:`` and ``;`` also work as separators)."""
    if not value:
        return {}
    mapping: Dict[str, str] = {}
    for chunk in (c.strip() for c in re.split(r"[;,]", value)):
        if not chunk:
            continue
        if "=" in chunk:
            src, dst = chunk.split("=", 1)
        elif ":" in chunk:
            src, dst = chunk.split(":", 1)
        else:
            raise ValueError(
                "Invalid --class_map entry. Use 'source=target' pairs, e.g. "
                "'red squirrels=red,grey squirrels=grey'."
            )
        mapping[_normalize_name(src)] = _safe_slug(dst)
    return mapping


def canonical_class_name(name: Any, class_map: Optional[Mapping[str, str]] = None) -> str:
    norm = _normalize_name(name)
    merged: Dict[str, str] = dict(DEFAULT_CLASS_ALIASES)
    if class_map:
        merged.update({_normalize_name(k): _safe_slug(v) for k, v in class_map.items()})
    if norm in merged:
        return merged[norm]
    compact = norm.replace(" ", "")
    if compact in merged:
        return merged[compact]
    return _safe_slug(norm)


def _unique(items: Iterable[str]) -> List[str]:
    seen: set = set()
    return [x for x in items if not (x in seen or seen.add(x))]


# --------------------------------------------------------------------------- #
# Reading source datasets
# --------------------------------------------------------------------------- #
def _read_yaml(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Expected data.yaml at: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML object in {path}")
    return data


def _extract_names(data: Mapping[str, Any], yaml_path: Path) -> List[str]:
    names = data.get("names")
    if isinstance(names, dict):
        keys = sorted(names, key=lambda x: int(x) if str(x).isdigit() else str(x))
        return [str(names[k]) for k in keys]
    if isinstance(names, list):
        return [str(x) for x in names]
    raise ValueError(f"data.yaml has no usable 'names' list/dict: {yaml_path}")


def _find_existing_split_dir(root: Path, split: str, kind: str) -> Optional[Path]:
    for alias in SPLIT_ALIASES.get(split, (split,)):
        candidate = root / alias / kind
        if candidate.is_dir():
            return candidate
    return None


def _iter_images(images_dir: Path) -> Iterable[Path]:
    for p in sorted(images_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p


def _ensure_dataset_root(path: str) -> Path:
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root is not a directory: {path}")
    if not (root / "data.yaml").is_file():
        raise FileNotFoundError(f"Expected data.yaml at: {root / 'data.yaml'}")
    return root


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dataset_fingerprint(root: str) -> str:
    """Cheap fingerprint of a YOLO dataset: file names and sizes of images and labels."""
    base = Path(root)
    h = hashlib.sha1()
    for split in ("train", "valid", "val", "test"):
        for kind in ("images", "labels"):
            d = base / split / kind
            if not d.is_dir():
                continue
            for p in sorted(d.iterdir()):
                if p.is_file():
                    h.update(f"{split}/{kind}/{p.name}:{p.stat().st_size}\n".encode())
    yaml_path = base / "data.yaml"
    if yaml_path.is_file():
        h.update(yaml_path.read_bytes())
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
def remap_label_lines(
    text: str,
    source_to_target_id: Mapping[int, int],
    dropped_source_ids: Iterable[int] = (),
) -> Tuple[List[str], Dict[str, int]]:
    """Pure function: remap the class ids in a YOLO label file.

    Returns the new lines and counters: ``dropped`` (classes deliberately
    removed), ``unmapped`` (ids not in the source class list) and ``bad``.
    """
    dropped_ids = set(dropped_source_ids)
    out: List[str] = []
    counts = {"dropped": 0, "unmapped": 0, "bad": 0}
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        try:
            source_id = int(float(parts[0]))
        except Exception:
            counts["bad"] += 1
            continue
        if source_id in dropped_ids:
            counts["dropped"] += 1
            continue
        target_id = source_to_target_id.get(source_id)
        if target_id is None:
            counts["unmapped"] += 1
            continue
        parts[0] = str(target_id)
        out.append(" ".join(parts))
    return out, counts


# --------------------------------------------------------------------------- #
# Near-duplicate detection
# --------------------------------------------------------------------------- #
# A coarse 64-bit hash finds candidate pairs quickly. On camera-trap footage the
# fixed background dominates that hash, so frames from the same camera match even
# when the animal has moved. Candidates are therefore confirmed as the *same photo*
# only if contrast-normalised 64x64 thumbnails are almost identical AND the labels
# match. Normalising stops dark, low-contrast night (infrared) frames from looking
# identical. Measured on 14 real same-camera pairs with the animal moved: mean
# difference 1.1-11 with 0.3-9% strongly changed pixels; a re-saved, resized copy
# of one photo: mean 0.2-0.4 with none.
SAME_PHOTO_MAX_MEAN_DIFF = 0.8
SAME_PHOTO_MAX_STRONG_FRACTION = 0.001   # share of pixels differing by more than 30 (normalised)
SAME_PHOTO_MIN_BOX_IOU = 0.7
THUMB = 64


def _image_signature(path: Path) -> Optional[Tuple[int, bytes]]:
    """(64-bit difference hash, 64x64 greyscale thumbnail) of an image."""
    try:
        from PIL import Image

        with Image.open(path) as im:
            grey = im.convert("L")
            px = list(grey.resize((9, 8)).tobytes())  # 72 grey values, row by row
            thumb = grey.resize((THUMB, THUMB)).tobytes()
    except Exception:
        return None
    bits = 0
    for row in range(8):
        for col in range(8):
            bits = (bits << 1) | (1 if px[row * 9 + col] > px[row * 9 + col + 1] else 0)
    return bits, thumb


def pixels_match(a: bytes, b: bytes) -> bool:
    """Pure function: are two thumbnails the same picture (allowing re-saving/resizing)?"""
    import numpy as np

    x = np.frombuffer(a, dtype=np.uint8).astype(np.float32)
    y = np.frombuffer(b, dtype=np.uint8).astype(np.float32)
    if x.shape != y.shape:
        return False

    def norm(v):  # same contrast for every image, so dark night frames are compared fairly
        return np.clip((v - v.mean()) / (v.std() or 1.0) * 48 + 128, 0, 255)

    d = np.abs(norm(x) - norm(y))
    return float(d.mean()) <= SAME_PHOTO_MAX_MEAN_DIFF and float((d > 30).mean()) <= SAME_PHOTO_MAX_STRONG_FRACTION


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def labels_match(a_lines: Sequence[str], b_lines: Sequence[str], min_iou: float = SAME_PHOTO_MIN_BOX_IOU) -> bool:
    """Pure function: same number of boxes, and each pairs with a same-class box of IoU >= min_iou."""
    def parse(lines):
        out = []
        for ln in lines:
            parts = ln.split()
            if len(parts) >= 5:
                out.append((int(parts[0]), [float(v) for v in parts[1:5]]))
        return out

    a, b = parse(a_lines), parse(b_lines)
    if len(a) != len(b):
        return False
    unused = list(b)
    for cls, box in a:
        best, best_iou = None, 0.0
        for cand in unused:
            if cand[0] == cls:
                v = _iou(box, cand[1])
                if v > best_iou:
                    best, best_iou = cand, v
        if best is None or best_iou < min_iou:
            return False
        unused.remove(best)
    return True


def find_near_duplicates(
    train: Sequence[Tuple[str, int]],
    evaluation: Sequence[Tuple[str, int]],
    max_bits: int = NEAR_DUPLICATE_MAX_BITS,
    max_examples: int = 25,
) -> Dict[str, Any]:
    """Pairs of (train image, eval image) whose 64-bit hashes differ by <= max_bits.

    Returns counts, every train image involved (``train_names``) and examples
    spread evenly across all matches rather than just the first few.
    """
    if not train or not evaluation:
        return {"pairs": 0, "train_images_involved": 0, "train_names": [], "examples": [], "hits": {}}
    import numpy as np

    t_names = [n for n, _ in train]
    e_names = [n for n, _ in evaluation]
    t = np.array([h for _, h in train], dtype=np.uint64)
    e = np.array([h for _, h in evaluation], dtype=np.uint64)
    popcount = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    pairs = 0
    involved: Dict[int, Tuple[int, int]] = {}   # train index -> (closest eval index, distance)
    hits_by_train: Dict[int, List[Tuple[int, int]]] = {}
    step = 512
    for start in progress(range(0, len(t), step), "Comparing train with valid/test", unit="batch"):
        chunk = t[start:start + step]
        x = (chunk[:, None] ^ e[None, :]).view(np.uint8).reshape(len(chunk), len(e), 8)
        dist = popcount[x].sum(axis=2, dtype=np.int32)
        hits = np.argwhere(dist <= max_bits)
        pairs += len(hits)
        for i, j in hits:
            ti, d = start + int(i), int(dist[i, j])
            if ti not in involved or d < involved[ti][1]:
                involved[ti] = (int(j), d)
            lst = hits_by_train.setdefault(ti, [])
            if len(lst) < 50:
                lst.append((int(j), d))
    order = sorted(involved)
    stride = max(1, len(order) // max_examples) if order else 1
    examples = [{"train": t_names[ti], "eval": e_names[involved[ti][0]], "hash_distance": involved[ti][1]}
                for ti in order[::stride][:max_examples]]
    hits = {t_names[ti]: [e_names[j] for j, _ in sorted(hits_by_train[ti], key=lambda h: h[1])]
            for ti in order}
    return {"pairs": int(pairs), "train_images_involved": len(involved),
            "train_names": [t_names[ti] for ti in order], "examples": examples, "hits": hits}


def classify_near_duplicates(
    hits: Mapping[str, Sequence[str]],
    labels: Mapping[str, Sequence[str]],
    thumbs: Mapping[str, bytes],
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Pure function: split hash matches into (same photo, similar scene) pairs.

    Same photo = pixels match AND labels match, for at least one candidate.
    Similar scene = anything else (e.g. the same camera with the animal moved).
    """
    same: List[Tuple[str, str]] = []
    similar: List[Tuple[str, str]] = []
    for train_name, candidates in hits.items():
        twin = next((e for e in candidates
                     if train_name in thumbs and e in thumbs
                     and pixels_match(thumbs[train_name], thumbs[e])
                     and labels_match(labels.get(train_name, []), labels.get(e, []))), None)
        if twin is not None:
            same.append((train_name, twin))
        elif candidates:
            similar.append((train_name, candidates[0]))
    return same, similar


def _save_example_pairs(out_root: Path, examples: Sequence[Mapping[str, Any]], limit: int = 12,
                        subfolder: str = "") -> None:
    """Side-by-side pictures (train | valid/test) so a person can check the matches."""
    try:
        from PIL import Image
    except Exception:
        return
    folder = out_root / "near_duplicate_examples" / subfolder if subfolder else out_root / "near_duplicate_examples"
    folder.mkdir(parents=True, exist_ok=True)
    for k, ex in enumerate(examples[:limit]):
        try:
            with Image.open(out_root / ex["train"]) as a, Image.open(out_root / ex["eval"]) as b:
                a, b = a.convert("RGB"), b.convert("RGB")
                h = 320
                a = a.resize((max(1, a.width * h // a.height), h))
                b = b.resize((max(1, b.width * h // b.height), h))
                pair = Image.new("RGB", (a.width + b.width + 10, h), (255, 255, 255))
                pair.paste(a, (0, 0))
                pair.paste(b, (a.width + 10, 0))
                pair.save(folder / f"pair_{k:02d}.jpg", quality=85)
        except Exception:
            continue


def _spread(items: Sequence[Any], n: int) -> List[Any]:
    """Up to n items spread evenly across the list (not just the first n)."""
    if len(items) <= n:
        return list(items)
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def _split_stats_from_files(split_dir: Path, targets: Sequence[str]) -> Dict[str, Any]:
    st: Dict[str, Any] = {"images": 0, "background_images": 0, "boxes": {c: 0 for c in targets}}
    for img in _iter_images(split_dir / "images"):
        st["images"] += 1
        label = split_dir / "labels" / f"{img.stem}.txt"
        lines = [ln for ln in label.read_text(encoding="utf-8").splitlines() if ln.strip()] if label.is_file() else []
        if not lines:
            st["background_images"] += 1
        for ln in lines:
            st["boxes"][targets[int(ln.split()[0])]] += 1
    return st


# --------------------------------------------------------------------------- #
# Merge
# --------------------------------------------------------------------------- #
def _inputs_fingerprint(roots: Sequence[Path], options: Mapping[str, Any]) -> str:
    h = hashlib.sha1(json.dumps(options, sort_keys=True).encode())
    for root in roots:
        h.update(str(root).encode())
        h.update(dataset_fingerprint(str(root)).encode())
    return h.hexdigest()[:16]


def _check_output_location(roots: Sequence[Path], out_root: Path) -> None:
    for root in roots:
        if out_root == root:
            raise ValueError(f"Merged dataset output cannot overwrite a source dataset: {out_root}")
        if out_root in root.parents:
            raise ValueError(f"Merged dataset output cannot be a parent of a source dataset: {out_root}")
        if root in out_root.parents:
            raise ValueError(f"Merged dataset output cannot be inside a source dataset: {out_root}")


def copy_image_upright(src: Path, dst: Path) -> bool:
    """Copy an image, applying its EXIF rotation tag to the pixels. Returns True if rotated.

    Roboflow shows (and its labels follow) a photo rotated by its tag. Ultralytics
    honours the tag too, but many other tools don't, so the merged copy is stored
    already rotated, with no tag, and the boxes line up in every viewer.
    """
    try:
        from PIL import Image, ImageOps

        with Image.open(src) as im:
            orientation = im.getexif().get(0x0112, 1)
            if orientation in (2, 3, 4, 5, 6, 7, 8):
                fmt = im.format
                fixed = ImageOps.exif_transpose(im)
                if fmt == "JPEG":
                    fixed.convert("RGB").save(dst, "JPEG", quality=95)
                else:
                    fixed.save(dst, fmt)
                return True
    except Exception:
        pass
    shutil.copy2(src, dst)
    return False


def merge_yolo_detection_datasets(
    *,
    dataset_roots: Sequence[str],
    output_dir: str,
    target_classes: Optional[Sequence[str]] = None,
    class_map: Optional[Mapping[str, str]] = None,
    drop_classes: Optional[Sequence[str]] = None,
    near_duplicate_check: bool = True,
    near_duplicates: str = "report",
    reuse_if_unchanged: bool = True,
    run_dir: Optional[str] = None,
    LOG=None,
) -> str:
    """Merge YOLO detection datasets into one class-consistent dataset and return its root."""
    if not dataset_roots:
        raise ValueError("At least one dataset root is required.")
    near_duplicates = "off" if not near_duplicate_check else near_duplicates
    if near_duplicates not in ("report", "remove", "off"):
        raise ValueError("near_duplicates must be report, remove or off")

    roots = [_ensure_dataset_root(p) for p in dataset_roots]
    if len({str(r) for r in roots}) != len(roots):
        raise ValueError("The same dataset was given more than once.")
    out_root = Path(output_dir).expanduser().resolve()
    _check_output_location(roots, out_root)

    user_map = dict(class_map or {})
    drop = _unique(canonical_class_name(c, user_map) for c in (drop_classes or []))
    if target_classes:
        targets = _unique(canonical_class_name(c, user_map) for c in target_classes)
    else:
        discovered: List[str] = []
        for root in roots:
            for name in _extract_names(_read_yaml(root / "data.yaml"), root / "data.yaml"):
                discovered.append(canonical_class_name(name, user_map))
        targets = [c for c in _unique(discovered) if c not in drop]
    overlap = set(targets) & set(drop)
    if overlap:
        raise ValueError(f"Classes cannot be both kept and dropped: {', '.join(sorted(overlap))}")
    if not targets:
        raise ValueError("Could not determine any target classes to write into merged data.yaml.")
    target_id = {name: i for i, name in enumerate(targets)}

    # Every source class must be either kept or explicitly dropped.
    unknown: List[str] = []
    for root in roots:
        for name in _extract_names(_read_yaml(root / "data.yaml"), root / "data.yaml"):
            c = canonical_class_name(name, user_map)
            if c not in target_id and c not in drop:
                unknown.append(f"'{name}' (as '{c}') in {root.name}")
    if unknown:
        raise ValueError(
            "Some source classes are neither kept nor dropped: " + "; ".join(unknown[:8])
            + f". Kept classes: {','.join(targets)}. Fix with --class_map 'source name=target', "
            "add it to --target_classes, or remove it with --drop_classes (its images stay as background)."
        )

    options = {
        "version": MERGE_VERSION,
        "targets": targets,
        "drop": drop,
        "class_map": user_map,
        "near_duplicates": near_duplicates,
    }
    fingerprint = _inputs_fingerprint(roots, options)
    report_path = out_root / "merge_report.json"

    if reuse_if_unchanged and report_path.is_file() and (out_root / "data.yaml").is_file():
        try:
            previous = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            previous = {}
        if previous.get("inputs_fingerprint") == fingerprint:
            if LOG is not None:
                log_stage(LOG, "INFO", "DatasetMerge", message="Inputs unchanged; reusing merged dataset",
                          output_dir=str(out_root))
            _copy_report_to_run(report_path, run_dir)
            return str(out_root)

    ctx = (component_stage(LOG, "DatasetMerge", dataset_count=len(roots), output_dir=str(out_root),
                           target_classes=targets, drop_classes=drop)
           if LOG is not None else nullcontext())
    with ctx:
        if out_root.exists():
            shutil.rmtree(out_root)
        for split in SPLIT_ORDER:
            (out_root / split / "images").mkdir(parents=True, exist_ok=True)
            (out_root / split / "labels").mkdir(parents=True, exist_ok=True)

        split_stats = {s: {"images": 0, "background_images": 0,
                           "boxes": {c: 0 for c in targets}} for s in SPLIT_ORDER}
        counters = {"duplicates_skipped": 0, "rotation_tag_applied": 0, "cross_split_duplicates_removed_from_train": 0,
                    "cross_split_duplicates_valid_vs_test": 0, "missing_label_files": 0,
                    "bad_label_lines": 0, "unmapped_label_lines": 0, "dropped_label_lines": 0}
        seen_hash: Dict[str, str] = {}          # md5 -> split it was kept in
        dhashes: Dict[str, List[Tuple[str, int]]] = {s: [] for s in SPLIT_ORDER}
        thumbs: Dict[str, bytes] = {}
        labels_by_rel: Dict[str, List[str]] = {}
        sources: List[Dict[str, Any]] = []
        name_of = {v: k for k, v in target_id.items()}

        for root in roots:
            names = _extract_names(_read_yaml(root / "data.yaml"), root / "data.yaml")
            mapping: Dict[str, Optional[str]] = {}
            for n in names:
                c = canonical_class_name(n, user_map)
                mapping[n] = c if c in target_id else None
            sources.append({"root": str(root), "source_names": names,
                            "source_to_target_class": mapping, "splits": {}})

        for split in SPLIT_ORDER:
            for ds_idx, root in enumerate(roots):
                names = sources[ds_idx]["source_names"]
                src_to_tgt = {i: target_id[c] for i, n in enumerate(names)
                              if (c := canonical_class_name(n, user_map)) in target_id}
                dropped_ids = [i for i in range(len(names)) if i not in src_to_tgt]
                images_dir = _find_existing_split_dir(root, split, "images")
                labels_dir = _find_existing_split_dir(root, split, "labels")
                if images_dir is None:
                    sources[ds_idx]["splits"][split] = {"images": 0, "status": "missing"}
                    continue

                kept = 0
                slug = _safe_slug(root.name)
                images = list(_iter_images(images_dir))
                for img in progress(images, f"Merging {split:5s} · {root.name[:30]}"):
                    digest = _file_md5(img)
                    if digest in seen_hash:
                        first = seen_hash[digest]
                        if first == split:
                            counters["duplicates_skipped"] += 1
                        elif split == "train":
                            counters["cross_split_duplicates_removed_from_train"] += 1
                        else:
                            counters["cross_split_duplicates_valid_vs_test"] += 1
                        continue
                    seen_hash[digest] = split

                    stem = f"d{ds_idx:02d}_{slug}_{_safe_slug(img.stem)}"
                    dst_img = out_root / split / "images" / f"{stem}{img.suffix.lower()}"
                    if copy_image_upright(img, dst_img):
                        counters["rotation_tag_applied"] += 1

                    src_label = labels_dir / f"{img.stem}.txt" if labels_dir else None
                    if src_label is not None and src_label.is_file():
                        text = src_label.read_text(encoding="utf-8", errors="ignore")
                    else:
                        text = ""
                        counters["missing_label_files"] += 1
                    lines, c = remap_label_lines(text, src_to_tgt, dropped_ids)
                    counters["bad_label_lines"] += c["bad"]
                    counters["unmapped_label_lines"] += c["unmapped"]
                    counters["dropped_label_lines"] += c["dropped"]
                    (out_root / split / "labels" / f"{stem}.txt").write_text(
                        "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

                    st = split_stats[split]
                    st["images"] += 1
                    if not lines:
                        st["background_images"] += 1
                    for line in lines:
                        st["boxes"][name_of[int(line.split()[0])]] += 1
                    if near_duplicates != "off":
                        sig = _image_signature(dst_img)
                        if sig is not None:
                            rel = f"{split}/images/{dst_img.name}"
                            dhashes[split].append((rel, sig[0]))
                            thumbs[rel] = sig[1]
                            labels_by_rel[rel] = lines
                    kept += 1
                sources[ds_idx]["splits"][split] = {"images": kept, "status": "ok"}

        near: Dict[str, Any] = {"skipped": True}
        removed_near = 0
        if near_duplicates != "off":
            found = find_near_duplicates(dhashes["train"], dhashes["valid"] + dhashes["test"])
            same, similar = classify_near_duplicates(found["hits"], labels_by_rel, thumbs)
            del thumbs
            same_ex = [{"train": t, "eval": e} for t, e in _spread(same, 12)]
            similar_ex = [{"train": t, "eval": e} for t, e in _spread(similar, 12)]
            _save_example_pairs(out_root, same_ex, subfolder="same_photo")
            _save_example_pairs(out_root, similar_ex, subfolder="similar_scene")
            if near_duplicates == "remove" and same:
                for rel, _ in same:
                    img = out_root / rel
                    img.unlink(missing_ok=True)
                    (out_root / "train" / "labels" / f"{img.stem}.txt").unlink(missing_ok=True)
                removed_near = len(same)
                split_stats["train"] = _split_stats_from_files(out_root / "train", targets)
            near = {
                "action": near_duplicates,
                "same_photo": {"train_images": len(same), "examples": same_ex},
                "similar_scene": {"train_images": len(similar), "examples": similar_ex},
            }
        counters["near_duplicates_removed_from_train"] = removed_near

        for st in split_stats.values():
            st["background_percent"] = round(100.0 * st["background_images"] / st["images"], 1) if st["images"] else 0.0

        has_test = split_stats["test"]["images"] > 0
        data_yaml = {
            "path": str(out_root),
            "train": "train/images",
            "val": "valid/images",
            "nc": len(targets),
            "names": targets,
        }
        if has_test:
            data_yaml["test"] = "test/images"
        with (out_root / "data.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(data_yaml, f, sort_keys=False)

        report = {
            "version": MERGE_VERSION,
            "inputs_fingerprint": fingerprint,
            "output_dir": str(out_root),
            "target_classes": targets,
            "dropped_classes": drop,
            "splits": split_stats,
            **counters,
            "near_duplicates_train_vs_eval": near,
            "source_datasets": sources,
        }
        report_path.write_text(json.dumps(report, indent=4), encoding="utf-8")
        _copy_report_to_run(report_path, run_dir)

        if LOG is not None:
            _log_merge_summary(LOG, report)
        return str(out_root)


def _copy_report_to_run(report_path: Path, run_dir: Optional[str]) -> None:
    if run_dir:
        artifacts = Path(run_dir) / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        shutil.copy2(report_path, artifacts / "dataset_merge_report.json")


def _log_merge_summary(LOG, report: Mapping[str, Any]) -> None:
    splits = report["splits"]
    for split in ("train", "valid", "test"):
        st = splits[split]
        log_stage(LOG, "INFO", "DatasetMerge", split=split, images=st["images"],
                  background_percent=st["background_percent"],
                  boxes=",".join(f"{k}:{v}" for k, v in st["boxes"].items()))
    for cls, n in splits["train"]["boxes"].items():
        if n == 0:
            log_stage(LOG, "WARN", "DatasetMerge", message=f"No training boxes for class '{cls}'")
    if splits["test"]["images"] == 0:
        log_stage(LOG, "WARN", "DatasetMerge",
                  message="No test split. Final scores will come from the validation split, "
                          "which also guides training, so they will be a little optimistic.")
    if report.get("rotation_tag_applied"):
        log_stage(LOG, "INFO", "DatasetMerge",
                  message="Photos with a rotation tag were saved already rotated, so their boxes line up "
                          "in every viewer (labels unchanged)", count=report["rotation_tag_applied"])
    if report["cross_split_duplicates_removed_from_train"]:
        log_stage(LOG, "WARN", "DatasetMerge",
                  message="Images found in both train and valid/test were removed from train",
                  count=report["cross_split_duplicates_removed_from_train"])
    near = report.get("near_duplicates_train_vs_eval") or {}
    same_n = (near.get("same_photo") or {}).get("train_images", 0)
    similar_n = (near.get("similar_scene") or {}).get("train_images", 0)
    if report.get("near_duplicates_removed_from_train"):
        log_stage(LOG, "INFO", "DatasetMerge",
                  message="Removed training images that are the same photo as a valid/test image",
                  count=report["near_duplicates_removed_from_train"])
    elif same_n:
        log_stage(LOG, "WARN", "DatasetMerge",
                  message="Training images that are the same photo as a valid/test image were kept; "
                          "test scores will be optimistic. Use --near_duplicates remove.",
                  count=same_n)
    if similar_n:
        log_stage(LOG, "INFO", "DatasetMerge",
                  message="Training images from the same camera scene as a valid/test image (animal "
                          "moved; kept). See near_duplicate_examples/similar_scene.",
                  count=similar_n)
    log_stage(LOG, "RESULT", "DatasetMerge", output_dir=report["output_dir"],
              duplicates_skipped=report["duplicates_skipped"],
              dropped_label_lines=report["dropped_label_lines"])
