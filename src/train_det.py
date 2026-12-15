"""Train one or more Ultralytics detectors and pick a champion.

Each model resumes or extends itself from its own checkpoint (see
``train_det_ultra``), so re-running the same command after a disconnect simply
carries on: finished models are skipped in seconds, the interrupted one resumes.

After training, every model's best.pt is evaluated once on the test split (or the
validation split if there is no test split), with per-class results. The champion
is the model with the best mAP50-95 for ``focus_class`` (red squirrels by
default), because that is the class the scanner looks for.
"""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

import yaml

from src.dataset_merge import dataset_fingerprint
from src.error_analysis import analyse_errors
from src.logger import component_stage, log_stage
from src.train_det_ultra import train_ultralytics_detector
from src.validate_dataset import (
    auto_fix_yolo_detection_dataset,
    clear_yolo_label_caches,
    validate_yolo_detection_dataset,
)

DEFAULT_MODEL = "yolo26n"


# --------------------------------------------------------------------------- #
# CLI helpers
# --------------------------------------------------------------------------- #
def parse_model_list(value: Optional[str]) -> List[str]:
    """Parse a comma-separated model list from the CLI."""
    if value is None:
        return [DEFAULT_MODEL]
    models = [m.strip() for m in value.split(",") if m.strip()]
    if not models:
        raise ValueError("--models must contain at least one model name or weight path.")
    return models


def parse_model_batches(value: Optional[str]) -> Dict[str, int]:
    """Parse per-model batch overrides, e.g. 'yolo26n=16,rtdetr-l=4'."""
    if not value:
        return {}
    out: Dict[str, int] = {}
    for chunk in (c.strip() for c in re.split(r"[;,]", value)):
        if not chunk:
            continue
        if "=" not in chunk and ":" not in chunk:
            raise ValueError("Invalid --model_batches entry. Use model=batch, e.g. yolo26n=16,rtdetr-l=4")
        key, raw = chunk.split("=" if "=" in chunk else ":", 1)
        if not key.strip():
            raise ValueError("Invalid --model_batches entry with empty model name.")
        out[_model_tag(key)] = int(raw.strip())
    return out


def parse_train_args(value: Optional[str]) -> Dict[str, Any]:
    """Extra Ultralytics training settings, e.g. 'hsv_v=0.6,degrees=5,cos_lr=true'.

    Values are read as YAML, so numbers and true/false come through typed.
    """
    if not value:
        return {}
    out: Dict[str, Any] = {}
    for chunk in (c.strip() for c in value.split(",")):
        if not chunk:
            continue
        if "=" not in chunk:
            raise ValueError(f"Invalid --train_args entry '{chunk}'. Use key=value pairs.")
        key, raw = chunk.split("=", 1)
        key = key.strip()
        if key in {"data", "epochs", "project", "name", "resume", "exist_ok", "model"}:
            raise ValueError(f"'{key}' is managed by the pipeline and cannot be set in --train_args.")
        out[key] = yaml.safe_load(raw.strip())
    return out


def _model_tag(model_name: str) -> str:
    base = os.path.basename(str(model_name).strip())
    for suffix in (".pt", ".yaml", ".yml"):
        if base.lower().endswith(suffix):
            base = base[: -len(suffix)]
            break
    tag = re.sub(r"[^a-zA-Z0-9._-]+", "-", base).strip(".-_").lower()
    if not tag:
        raise ValueError(f"Could not derive a detector tag from model name: {model_name}")
    return tag


def _pretrained_from_model_name(model_name: str) -> str:
    value = str(model_name).strip()
    if value.lower().endswith((".pt", ".yaml", ".yml")) or os.path.exists(value):
        return value
    return f"{value}.pt"


def _batch_for_model(
    *,
    tag: str,
    model_name: str,
    model_batches: Mapping[str, int],
    default_batch: int,
    batch_yolo11: Optional[int] = None,
    batch_yolo26: Optional[int] = None,
    batch_rtdetr: Optional[int] = None,
) -> int:
    for key in (_model_tag(model_name), tag):
        if key in model_batches:
            return int(model_batches[key])
    family = {"yolo11": batch_yolo11, "yolo26": batch_yolo26, "rtdetr": batch_rtdetr}
    for prefix, value in family.items():
        if tag.startswith(prefix) and value:
            return int(value)
    return int(default_batch)


def _build_detector_specs(
    *,
    models: Sequence[str],
    model_batches: Mapping[str, int],
    default_batch: int,
    batch_yolo11: Optional[int] = None,
    batch_yolo26: Optional[int] = None,
    batch_rtdetr: Optional[int] = None,
) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    seen: set = set()
    for name in models:
        tag = _model_tag(name)
        if tag in seen:
            raise ValueError(f"Duplicate model tag after normalization: {tag}")
        seen.add(tag)
        specs.append({
            "tag": tag,
            "pretrained": _pretrained_from_model_name(name),
            "batch": _batch_for_model(tag=tag, model_name=name, model_batches=model_batches,
                                      default_batch=default_batch, batch_yolo11=batch_yolo11,
                                      batch_yolo26=batch_yolo26, batch_rtdetr=batch_rtdetr),
        })
    return specs


# --------------------------------------------------------------------------- #
# Evaluation and champion choice
# --------------------------------------------------------------------------- #
def _eval_split(data_yaml: str) -> str:
    with open(data_yaml, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return "test" if data.get("test") else "val"


def _r(x: Any) -> Optional[float]:
    try:
        return round(float(x), 4)
    except Exception:
        return None


def evaluate_detector(
    *,
    weights: str,
    data_yaml: str,
    out_dir: str,
    imgsz: int,
    batch: int,
    device: str,
    LOG,
    tag: str,
) -> Dict[str, Any]:
    """Evaluate best.pt once per checkpoint version, with per-class metrics."""
    cache_path = os.path.join(out_dir, "final_eval.json")
    split = _eval_split(data_yaml)
    st = os.stat(weights)
    key = {"weights_mtime": int(st.st_mtime), "weights_size": st.st_size, "split": split,
           "data_fingerprint": dataset_fingerprint(os.path.dirname(data_yaml))}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("key") == key:
            return cached
    except Exception:
        pass

    from ultralytics import YOLO

    metrics = YOLO(weights).val(data=data_yaml, split=split, imgsz=imgsz, batch=batch, device=device,
                                plots=True, project=out_dir, name=f"final_eval_{split}", exist_ok=True,
                                verbose=False)
    names = metrics.names if isinstance(metrics.names, dict) else dict(enumerate(metrics.names))
    per_class: Dict[str, Dict[str, Optional[float]]] = {}
    for i, cls_idx in enumerate(getattr(metrics, "ap_class_index", [])):
        p, r, ap50, ap = metrics.box.class_result(i)
        per_class[str(names[int(cls_idx)])] = {"precision": _r(p), "recall": _r(r),
                                               "map50": _r(ap50), "map50_95": _r(ap)}
    result = {
        "key": key,
        "split": split,
        "weights": weights,
        "thresholds": confidence_table(metrics, names),
        "overall": {"precision": _r(metrics.box.mp), "recall": _r(metrics.box.mr),
                    "map50": _r(metrics.box.map50), "map50_95": _r(metrics.box.map)},
        "per_class": per_class,
        "plots_dir": os.path.join(out_dir, f"final_eval_{split}"),
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)
    for cls, m in per_class.items():
        log_stage(LOG, "METRICS", tag, split=split, cls=cls, precision=m["precision"],
                  recall=m["recall"], map50=m["map50"], map50_95=m["map50_95"])
    return result


def confidence_table(metrics: Any, names: Mapping[int, str]) -> Dict[str, Any]:
    """Precision and recall per class at a range of confidence thresholds, plus the
    threshold with the best F1. Used to choose the app's sensitivity presets."""
    try:
        import numpy as np

        box = metrics.box
        px = np.asarray(box.px)
        p_curve, r_curve, f1_curve = (np.asarray(c) for c in (box.p_curve, box.r_curve, box.f1_curve))
    except Exception:
        return {}
    out: Dict[str, Any] = {}
    for row, cls_idx in enumerate(getattr(metrics, "ap_class_index", [])):
        if row >= len(p_curve):
            break
        table = []
        for conf in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            i = int(np.argmin(np.abs(px - conf)))
            table.append({"conf": conf, "precision": _r(p_curve[row][i]), "recall": _r(r_curve[row][i])})
        best = int(np.argmax(f1_curve[row]))
        out[str(names[int(cls_idx)])] = {
            "by_confidence": table,
            "best_f1_confidence": _r(px[best]),
            "best_f1": _r(f1_curve[row][best]),
        }
    return out


def run_error_analysis(
    *,
    weights: str,
    data_yaml: str,
    evaluation: Mapping[str, Any],
    focus_class: Optional[str],
    conf: Optional[float],
    imgsz: int,
    device: str,
    out_dir: str,
    LOG,
    tag: str,
) -> Dict[str, Any]:
    """Mistakes for the focus class. Never fails the run: problems are logged and skipped."""
    if not focus_class:
        return {}
    if conf is None:  # the confidence at which the reported precision/recall were measured
        conf = ((evaluation.get("thresholds") or {}).get(focus_class) or {}).get("best_f1_confidence") or 0.25
    try:
        return analyse_errors(weights=weights, data_yaml=data_yaml, split=evaluation.get("split", "val"),
                              focus_class=focus_class, conf=float(conf), imgsz=imgsz, device=device,
                              out_dir=out_dir, LOG=LOG, tag=tag)
    except Exception as e:
        log_stage(LOG, "WARN", tag, message="Error analysis failed; training results are unaffected",
                  error=str(e)[:300])
        return {}


def export_model(weights: str, formats: Sequence[str], imgsz: int, LOG, tag: str) -> Dict[str, Optional[str]]:
    """Export a trained .pt to faster inference formats (ONNX, OpenVINO, ...).

    Exports sit next to the .pt and are only redone when the .pt is newer.
    A failed export is logged and skipped; it never fails the training run.
    """
    stem, folder = os.path.splitext(os.path.basename(weights))[0], os.path.dirname(weights)
    expected = {"onnx": os.path.join(folder, f"{stem}.onnx"),
                "openvino": os.path.join(folder, f"{stem}_openvino_model")}
    out: Dict[str, Optional[str]] = {}
    for fmt in formats:
        target = expected.get(fmt)
        if target and os.path.exists(target) and os.path.getmtime(target) >= os.path.getmtime(weights):
            out[fmt] = target
            continue
        try:
            from ultralytics import YOLO

            out[fmt] = str(YOLO(weights).export(format=fmt, imgsz=imgsz))
            log_stage(LOG, "INFO", tag, message="Exported model", format=fmt, path=out[fmt])
        except Exception as e:
            out[fmt] = None
            log_stage(LOG, "WARN", tag, message="Export failed; the .pt model is unaffected",
                      format=fmt, error=str(e)[:300])
    return out


def champion_score(evaluation: Mapping[str, Any], focus_class: Optional[str]) -> float:
    """Pure function: the focus class's mAP50-95, or overall mAP50-95 if it is missing."""
    if focus_class:
        m = (evaluation.get("per_class") or {}).get(focus_class) or {}
        if m.get("map50_95") is not None:
            return float(m["map50_95"])
    return float((evaluation.get("overall") or {}).get("map50_95") or 0.0)


def _export_champion(run_dir: str, tag: str, weights: str) -> str:
    """Copy the champion to a clearly named file, ready to load in the desktop app."""
    run_name = os.path.basename(os.path.abspath(run_dir))
    dst = os.path.join(run_dir, "artifacts", "model_export", f"{tag}_{run_name}.pt")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    src_st = os.stat(weights)
    if not (os.path.isfile(dst) and os.path.getsize(dst) == src_st.st_size
            and int(os.path.getmtime(dst)) == int(src_st.st_mtime)):
        shutil.copy2(weights, dst)
    return dst


def _cuda_cleanup() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# Main entry
# --------------------------------------------------------------------------- #
def train_detectors(
    *,
    raw_dataset: str,
    run_dir: str,
    epochs: int,
    imgsz: int,
    ultra_device: str,
    LOG,
    models: Optional[Sequence[str]] = None,
    model_batches: Optional[Mapping[str, int]] = None,
    default_batch: int = 16,
    batch_yolo11: Optional[int] = None,
    batch_yolo26: Optional[int] = None,
    batch_rtdetr: Optional[int] = None,
    num_workers: int = 2,
    optimizer: str = "auto",
    lr: Optional[float] = None,
    weight_decay: Optional[float] = None,
    momentum: Optional[float] = None,
    patience: Optional[int] = None,
    cache: Optional[str] = None,
    init_weights: Optional[str] = None,
    extra_train_args: Optional[Mapping[str, Any]] = None,
    focus_class: Optional[str] = "red",
    export_formats: Sequence[str] = ("onnx", "openvino"),
    analysis_conf: Optional[float] = None,
    motion_blur: float = 0.0,
    grayscale: float = 0.01,
    noise: float = 0.0,
) -> Dict[str, Any]:
    run_dir = os.path.abspath(run_dir)  # weights paths saved in JSON must work from any folder
    raw_dataset = os.path.abspath(raw_dataset)
    for sub in ("artifacts", "metrics", "plots"):
        os.makedirs(os.path.join(run_dir, sub), exist_ok=True)

    specs = _build_detector_specs(
        models=list(models) if models else [DEFAULT_MODEL],
        model_batches=dict(model_batches or {}),
        default_batch=default_batch, batch_yolo11=batch_yolo11,
        batch_yolo26=batch_yolo26, batch_rtdetr=batch_rtdetr,
    )
    if init_weights and len(specs) > 1:
        raise ValueError("--init_weights can only be used with a single model in --models.")

    t0 = time.time()
    data_yaml = os.path.join(raw_dataset, "data.yaml")
    with component_stage(LOG, "DetectorTraining", raw_dataset=raw_dataset, run_dir=run_dir,
                         target_epochs=epochs, models=" -> ".join(s["tag"] for s in specs),
                         focus_class=focus_class):
        fix_report = auto_fix_yolo_detection_dataset(raw_dataset=raw_dataset, run_dir=run_dir, LOG=LOG)
        validation = validate_yolo_detection_dataset(raw_dataset=raw_dataset, run_dir=run_dir, LOG=LOG)
        if not validation.get("ok", False):
            raise RuntimeError("Dataset validation failed after auto-fix. "
                               "See artifacts/dataset_validation.json for details.")
        clear_yolo_label_caches(raw_dataset, LOG)

        with open(data_yaml, "r", encoding="utf-8") as f:
            names = (yaml.safe_load(f) or {}).get("names") or []
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names, key=lambda k: int(k))]
        class_names = [str(n) for n in names]
        if focus_class and focus_class not in class_names:
            log_stage(LOG, "WARN", "DetectorTraining",
                      message=f"focus class '{focus_class}' is not in the dataset; ranking by overall mAP",
                      classes=",".join(class_names))
            focus_class = None

        fingerprint = dataset_fingerprint(raw_dataset)
        results: List[Dict[str, Any]] = []
        for spec in specs:
            res = train_ultralytics_detector(
                tag=spec["tag"], pretrained=spec["pretrained"], raw_dataset=raw_dataset,
                run_dir=run_dir, epochs=epochs, imgsz=imgsz, batch=spec["batch"],
                device=ultra_device, lr=lr, num_workers=num_workers, optimizer=optimizer,
                weight_decay=weight_decay, momentum=momentum, LOG=LOG,
                init_weights=init_weights, patience=patience, cache=cache,
                extra_train_args=extra_train_args, data_fingerprint=fingerprint,
                motion_blur=motion_blur, effects={"grayscale": grayscale, "noise": noise},
            )
            _cuda_cleanup()
            if res.get("best_weights"):
                res["evaluation"] = evaluate_detector(
                    weights=res["best_weights"], data_yaml=data_yaml,
                    out_dir=os.path.dirname(res["train_dir"]), imgsz=imgsz,
                    batch=spec["batch"], device=ultra_device, LOG=LOG, tag=spec["tag"],
                )
                res["score"] = champion_score(res["evaluation"], focus_class)
            else:
                res["score"] = 0.0
            res["score_basis"] = f"{focus_class} mAP50-95" if focus_class else "overall mAP50-95"
            results.append(res)
            _cuda_cleanup()

        ranked = [r for r in results if r.get("best_weights")]
        if not ranked:
            raise RuntimeError("No model produced weights.")
        champion = dict(max(ranked, key=lambda r: r["score"]))
        champion["exported_weights"] = _export_champion(run_dir, champion["tag"], champion["best_weights"])
        if export_formats:
            champion["exports"] = export_model(champion["exported_weights"], list(export_formats),
                                               imgsz, LOG, champion["tag"])

        summary = {
            "raw_dataset": raw_dataset,
            "run_dir": run_dir,
            "data_fingerprint": fingerprint,
            "settings": {
                "epochs": epochs, "imgsz": imgsz, "models": [s["tag"] for s in specs],
                "detector_specs": specs, "optimizer": optimizer, "lr": lr,
                "weight_decay": weight_decay, "momentum": momentum, "patience": patience,
                "cache": cache, "init_weights": init_weights, "num_workers": num_workers,
                "device": ultra_device, "extra_train_args": dict(extra_train_args or {}),
                "focus_class": focus_class, "export_formats": list(export_formats or []),
                "analysis_conf": analysis_conf, "motion_blur": motion_blur,
                "grayscale": grayscale, "noise": noise,
            },
            "dataset_autofix": fix_report,
            "dataset_validation": validation,
            "results": results,
            "champion": champion,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        metrics_path = os.path.join(run_dir, "metrics", "detectors_summary.json")
        champion_path = os.path.join(run_dir, "artifacts", "champion_detector.json")

        def save_results() -> None:
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=4)
            with open(champion_path, "w", encoding="utf-8") as f:
                json.dump(champion, f, indent=4)

        # Save everything important first, so the optional report below can never lose it.
        save_results()
        gc.collect()
        _cuda_cleanup()
        champion["error_analysis"] = run_error_analysis(
            weights=champion["best_weights"], data_yaml=data_yaml, evaluation=champion.get("evaluation") or {},
            focus_class=focus_class, conf=analysis_conf, imgsz=imgsz, device=ultra_device,
            out_dir=os.path.dirname(champion["train_dir"]), LOG=LOG, tag=champion["tag"],
        )
        summary["champion"] = champion
        save_results()

        log_stage(LOG, "RESULT", "DetectorTraining", champion=champion["tag"],
                  score=round(champion["score"], 4), basis=champion["score_basis"],
                  weights=champion["exported_weights"])
        return summary


def evaluate_models(
    *,
    weights: Sequence[str],
    raw_dataset: str,
    run_dir: str,
    imgsz: int,
    batch: int,
    device: str,
    LOG,
    focus_class: Optional[str] = "red",
    analysis_conf: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate any models (e.g. last season's and this one's) on the same test split."""
    raw_dataset = os.path.abspath(raw_dataset)
    data_yaml = os.path.join(raw_dataset, "data.yaml")
    out_root = os.path.join(os.path.abspath(run_dir), "artifacts", "evaluations")
    results: Dict[str, Any] = {}
    with component_stage(LOG, "Evaluation", dataset=raw_dataset, models=len(weights)):
        for w in weights:
            if not os.path.isfile(w):
                raise FileNotFoundError(f"Model not found: {w}")
            name = os.path.splitext(os.path.basename(w))[0]
            if name in results:  # e.g. two different runs' best.pt
                parent = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(w)))))
                name = f"{name}_{parent}" if f"{name}_{parent}" not in results else f"{name}_{len(results)}"
            results[name] = evaluate_detector(weights=os.path.abspath(w), data_yaml=data_yaml,
                                              out_dir=os.path.join(out_root, name), imgsz=imgsz,
                                              batch=batch, device=device, LOG=LOG, tag=name)
            results[name]["error_analysis"] = run_error_analysis(
                weights=os.path.abspath(w), data_yaml=data_yaml, evaluation=results[name],
                focus_class=focus_class, conf=analysis_conf, imgsz=imgsz, device=device,
                out_dir=os.path.join(out_root, name), LOG=LOG, tag=name)
        summary_path = os.path.join(out_root, "comparison.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump({"dataset": raw_dataset, "data_fingerprint": dataset_fingerprint(raw_dataset),
                       "models": results}, f, indent=4)
        log_stage(LOG, "RESULT", "Evaluation", comparison=summary_path)
    return results
