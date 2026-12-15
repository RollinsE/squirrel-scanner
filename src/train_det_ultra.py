"""Resumable and extendable Ultralytics detector training.

One detector = one canonical folder: ``<run_dir>/artifacts/detectors/<tag>/train``.
Running the same command again always picks up where that folder left off:

* nothing trained yet           -> fresh training
* interrupted (e.g. Colab drop) -> true resume: optimizer, EMA, epoch counter,
                                   best score and results.csv all continue
* new --epochs above the old    -> the same true resume, with the epoch target
  target (finished or not)         raised ("extend"), so 50 -> 75 just carries on
* target already reached        -> nothing to do, existing weights are reported

How extending works: Ultralytics restores every training setting from the
checkpoint when resuming, including the planned number of epochs. We therefore
write a patched copy of the newest resumable checkpoint whose saved training
arguments carry the new epoch target and the current folder/dataset paths, then
resume from that copy. Ultralytics strips the optimizer from ``last.pt`` when a
run finishes, so after every save we also keep ``resume_last.pt``, an unstripped
copy, which is what makes extending a *finished* run possible.

When extending, the learning-rate schedule is adjusted so the rate carries on
smoothly from where it was (Ultralytics on its own would recalculate it for the
new total, making the rate jump back up), and mosaic stays off if it was off.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional

from src.logger import component_stage, log_stage

STATUS_VERSION = 5

# Ultralytics' default fitness: 0.1 * mAP50 + 0.9 * mAP50-95 (used to pick best.pt).
_FITNESS_WEIGHTS = {"metrics/mAP50(B)": 0.1, "metrics/mAP50-95(B)": 0.9}


class LegacyRunError(RuntimeError):
    """A previous run exists but none of its checkpoints can be resumed."""


# --------------------------------------------------------------------------- #
# Paths and small file helpers
# --------------------------------------------------------------------------- #
def detector_paths(det_dir: str) -> Dict[str, str]:
    train_dir = os.path.join(det_dir, "train")
    weights_dir = os.path.join(train_dir, "weights")
    return {
        "det_dir": det_dir,
        "train_dir": train_dir,
        "weights_dir": weights_dir,
        "best_pt": os.path.join(weights_dir, "best.pt"),
        "last_pt": os.path.join(weights_dir, "last.pt"),
        "resume_last_pt": os.path.join(weights_dir, "resume_last.pt"),
        "resume_from_pt": os.path.join(weights_dir, "resume_from.pt"),
        "results_csv": os.path.join(train_dir, "results.csv"),
        "status_json": os.path.join(det_dir, "detector_status.json"),
    }


def _read_json(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_json(path: str, data: Mapping[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
    os.replace(tmp, path)  # atomic, so a disconnect never leaves half a file


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #
@dataclass
class CheckpointInfo:
    path: str
    completed_epochs: int      # epochs fully trained (Ultralytics stores 0-based last epoch)
    planned_epochs: Optional[int]
    resumable: bool            # still has optimizer state and an epoch counter
    train_args: Dict[str, Any]


def checkpoint_info_from_dict(path: str, ckpt: Mapping[str, Any]) -> CheckpointInfo:
    """Pure function: summarise an Ultralytics checkpoint dict."""
    raw_epoch = ckpt.get("epoch", -1)
    try:
        epoch = int(raw_epoch)
    except Exception:
        epoch = -1
    args = ckpt.get("train_args") or {}
    if not isinstance(args, dict):
        args = dict(vars(args)) if hasattr(args, "__dict__") else {}
    planned = args.get("epochs")
    return CheckpointInfo(
        path=path,
        completed_epochs=max(epoch + 1, 0),
        planned_epochs=int(planned) if planned is not None else None,
        resumable=epoch >= 0 and ckpt.get("optimizer") is not None,
        train_args=dict(args),
    )


def _torch_load(path: str) -> Dict[str, Any]:
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # very old torch without weights_only
        return torch.load(path, map_location="cpu")


def read_checkpoint_info(path: str) -> Optional[CheckpointInfo]:
    if not path or not os.path.isfile(path):
        return None
    try:
        ckpt = _torch_load(path)
    except Exception:
        return None
    if not isinstance(ckpt, dict):
        return None
    return checkpoint_info_from_dict(path, ckpt)


def newest_resumable(infos: List[Optional[CheckpointInfo]]) -> Optional[CheckpointInfo]:
    candidates = [i for i in infos if i is not None and i.resumable]
    if not candidates:
        return None
    return max(candidates, key=lambda i: i.completed_epochs)


def patch_train_args(
    train_args: Mapping[str, Any],
    *,
    epochs: int,
    train_dir: str,
    data_yaml: str,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Pure function: training args for resuming into ``train_dir`` with a new epoch target.

    Paths are rewritten so a run folder that has moved (or a dataset that was
    re-downloaded to a different place) still resumes into the right location.
    """
    new = dict(train_args)
    new["epochs"] = int(epochs)
    new["project"] = os.path.dirname(os.path.abspath(train_dir))
    new["name"] = os.path.basename(os.path.abspath(train_dir))
    new["save_dir"] = os.path.abspath(train_dir)
    new["exist_ok"] = True
    new["data"] = os.path.abspath(data_yaml)
    for key, value in (overrides or {}).items():
        if value is not None:
            new[key] = value
    return new


def _schedule_fraction(x: float, epochs: int, lrf: float, cos: bool) -> float:
    """Ultralytics' learning-rate multiplier at epoch index x (linear or cosine)."""
    import math

    if cos:
        return ((1 - math.cos(min(x, epochs) * math.pi / epochs)) / 2) * (lrf - 1) + 1
    return max(1 - x / epochs, 0.0) * (1.0 - lrf) + lrf


def extension_schedule(
    *,
    lr0: float,
    lrf: float,
    old_epochs: int,
    new_epochs: int,
    done: int,
    close_mosaic: int,
    cos: bool = False,
) -> Dict[str, Any]:
    """Pure function: settings that make an extended run *continue* its schedule.

    Ultralytics recalculates the learning-rate schedule for the new total, which
    makes the rate jump up when the target is raised (from 1% to ~47% of the
    starting rate when a finished 80-epoch run is extended to 150), and turns
    mosaic back on. Instead, choose lr0/lrf so the rate at the resume point is
    exactly what it would have been, and the final rate stays the same; keep
    mosaic off if it was already off.
    """
    current = lr0 * _schedule_fraction(done, old_epochs, lrf, cos)
    final = lr0 * lrf
    if cos:
        import math

        c = (1 - math.cos(done * math.pi / new_epochs)) / 2
    else:
        c = done / new_epochs
    remaining = 1 - c
    new_lr0 = (current - final) / remaining + final if remaining > 0 else current
    out: Dict[str, Any] = {"lr0": new_lr0, "lrf": final / new_lr0 if new_lr0 > 0 else lrf}
    if close_mosaic and done >= old_epochs - close_mosaic:
        out["close_mosaic"] = new_epochs - done + 1   # Ultralytics closes it on resume if start > epochs - close
    return out


def write_patched_checkpoint(src: str, dst: str, new_train_args: Mapping[str, Any]) -> None:
    import torch

    ckpt = _torch_load(src)
    ckpt["train_args"] = dict(new_train_args)
    tmp = dst + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, dst)


# --------------------------------------------------------------------------- #
# Deciding what to do
# --------------------------------------------------------------------------- #
@dataclass
class TrainPlan:
    action: str                 # fresh | resume | done
    completed_epochs: int
    target_epochs: int
    checkpoint: Optional[CheckpointInfo] = None
    reason: str = ""


def plan_training(
    *,
    target_epochs: int,
    resumable: Optional[CheckpointInfo],
    any_checkpoint: bool,
    status: Mapping[str, Any],
) -> TrainPlan:
    """Pure function: decide between fresh training, resuming/extending, or nothing."""
    if target_epochs < 1:
        raise ValueError("--epochs must be at least 1")

    if resumable is None:
        if any_checkpoint:
            done = int(status.get("completed_epochs") or 0)
            if status.get("finished") and done and target_epochs <= done:
                return TrainPlan("done", done, target_epochs, reason="target already reached")
            raise LegacyRunError(
                "This detector folder has weights but no resumable checkpoint (resume_last.pt), "
                "so it cannot be resumed or extended. Start a new run instead; to build on these "
                "weights pass --init_weights <path to best.pt>."
            )
        return TrainPlan("fresh", 0, target_epochs, reason="no previous training found")

    done = resumable.completed_epochs
    if done >= target_epochs:
        return TrainPlan("done", done, target_epochs, resumable, reason="target already reached")

    # Training ended on its own before the target (early stopping) and the
    # target has not changed: respect that instead of forcing more epochs.
    if (
        status.get("finished")
        and status.get("early_stopped")
        and int(status.get("completed_epochs") or -1) == done
        and int(status.get("target_epochs") or -1) == target_epochs
    ):
        return TrainPlan("done", done, target_epochs, resumable, reason="stopped early (no improvement)")

    if resumable.planned_epochs is not None and target_epochs != resumable.planned_epochs:
        reason = f"extending target from {resumable.planned_epochs} to {target_epochs} epochs"
    else:
        reason = "resuming interrupted training"
    return TrainPlan("resume", done, target_epochs, resumable, reason=reason)


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
def read_results_rows(results_csv: str) -> List[Dict[str, float]]:
    if not os.path.isfile(results_csv):
        return []
    rows: List[Dict[str, float]] = []
    with open(results_csv, "r", newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            row: Dict[str, float] = {}
            for k, v in raw.items():
                if k is None:
                    continue
                try:
                    row[k.strip()] = float(v)
                except (TypeError, ValueError):
                    pass
            if row:
                rows.append(row)
    return rows


def _round(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(float(x), 5)


def best_epoch_summary(rows: List[Dict[str, float]]) -> Dict[str, Any]:
    """Pick the row Ultralytics would call best (highest fitness), not simply the last row."""
    if not rows:
        return {}

    def fitness(r: Mapping[str, float]) -> float:
        return sum(r.get(k, 0.0) * w for k, w in _FITNESS_WEIGHTS.items())

    best = max(rows, key=fitness)
    return {
        # Ultralytics writes epoch numbers 1-based in results.csv.
        "best_epoch": int(best["epoch"]) if "epoch" in best else rows.index(best) + 1,
        "epochs_logged": len(rows),
        "precision": _round(best.get("metrics/precision(B)")),
        "recall": _round(best.get("metrics/recall(B)")),
        "map50": _round(best.get("metrics/mAP50(B)")),
        "map50_95": _round(best.get("metrics/mAP50-95(B)")),
        "fitness": round(fitness(best), 5),
    }


def dedupe_results_csv(results_csv: str) -> int:
    """Keep one row per epoch (the latest). Rows can repeat if a run dies between
    writing results.csv and saving the checkpoint, then resumes that epoch."""
    if not os.path.isfile(results_csv):
        return 0
    with open(results_csv, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        lines = list(reader)
    if len(lines) < 2:
        return 0
    header, body = lines[0], lines[1:]
    try:
        idx = [h.strip() for h in header].index("epoch")
    except ValueError:
        return 0
    by_epoch: Dict[str, List[str]] = {}
    order: List[str] = []
    for row in body:
        if len(row) <= idx:
            continue
        key = row[idx].strip()
        if key not in by_epoch:
            order.append(key)
        by_epoch[key] = row
    removed = len(body) - len(order)
    if removed:
        tmp = results_csv + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            for key in order:
                w.writerow(by_epoch[key])
        os.replace(tmp, results_csv)
    return removed


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def _shadow_copy_callback(dst: str, LOG, tag: str):
    """After every checkpoint save, keep an unstripped copy for future resume/extend."""

    def _cb(trainer):
        src = str(getattr(trainer, "last", "") or "")
        if not os.path.isfile(src):
            return
        try:
            tmp = dst + ".tmp"
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
        except Exception as e:  # never kill training over this
            log_stage(LOG, "WARN", tag, message="Could not refresh resume_last.pt", error=str(e))

    return _cb


def early_stop_status(stopper: Any, epoch_1based: int) -> Dict[str, Any]:
    """Pure function: where Ultralytics' early stopping stands after an epoch."""
    patience = getattr(stopper, "patience", None)
    best = getattr(stopper, "best_epoch", None)
    if not patience or patience == float("inf") or best is None:
        return {}
    return {"best_epoch": int(best), "no_improvement": f"{max(0, epoch_1based - int(best))}/{int(patience)}"}


def _epoch_log_callback(LOG, tag: str, target: int):
    state = {"finished": False}

    def _cb(trainer):
        try:
            # Ultralytics' final validation of best.pt fires this callback once more; it is not an epoch.
            if state["finished"] or int(trainer.epoch) + 1 > target:
                return
            if getattr(trainer, "stop", False) or int(trainer.epoch) + 1 == target:
                state["finished"] = True
            m = getattr(trainer, "metrics", {}) or {}
            log_stage(
                LOG,
                "EPOCH",
                tag,
                epoch=f"{int(trainer.epoch) + 1}/{target}",
                map50=round(float(m.get("metrics/mAP50(B)", 0.0)), 4),
                map50_95=round(float(m.get("metrics/mAP50-95(B)", 0.0)), 4),
                **early_stop_status(getattr(trainer, "stopper", None), int(trainer.epoch) + 1),
            )
        except Exception:
            pass

    return _cb


def _restore_early_stopping_callback(results_csv: str, LOG, tag: str):
    """On resume, Ultralytics starts early stopping from scratch, so every
    reconnect would reset the 'epochs without improvement' count. Restore it
    from the run's best score and best epoch so far."""

    def _cb(trainer):
        try:
            start = int(getattr(trainer, "start_epoch", 0) or 0)
            stopper = getattr(trainer, "stopper", None)
            best_fit = getattr(trainer, "best_fitness", None)
            if start <= 0 or stopper is None or best_fit is None:
                return
            rows = [r for r in read_results_rows(results_csv) if int(r.get("epoch", 0)) <= start]
            best_epoch = best_epoch_summary(rows).get("best_epoch") if rows else None
            if best_epoch is None:
                return
            stopper.best_fitness = float(best_fit)
            stopper.best_epoch = int(best_epoch)
            log_stage(LOG, "INFO", tag, message="Early stopping carried over from before the resume",
                      **early_stop_status(stopper, start))
        except Exception as e:
            log_stage(LOG, "WARN", tag, message="Could not restore early stopping state", error=str(e))

    return _cb


def _model_class(tag: str, pretrained: str):
    from ultralytics import YOLO

    name = os.path.basename(str(pretrained)).lower()
    if tag.lower().startswith("rtdetr") or name.startswith("rtdetr"):
        try:
            from ultralytics import RTDETR
        except Exception as e:
            raise RuntimeError("RT-DETR requested but this ultralytics version has no RTDETR().") from e
        return RTDETR
    return YOLO


def _set_aside_unresumable_folder(train_dir: str, LOG, tag: str) -> None:
    """A train folder with logs but no checkpoint (died before epoch 1 finished)
    would otherwise mix old rows into the new results.csv."""
    if not os.path.isdir(train_dir) or not os.listdir(train_dir):
        return
    aside = f"{train_dir}_incomplete_{time.strftime('%Y%m%d_%H%M%S')}"
    shutil.move(train_dir, aside)
    log_stage(LOG, "WARN", tag, message="Moved an unfinished, unresumable train folder aside", moved_to=aside)


MOTION_BLUR_LIMIT = (3, 15)   # blur streak length in pixels (odd sizes), at the training image size
NOISE_STD = (0.02, 0.08)      # grain strength, as a fraction of full brightness
DEFAULT_EFFECTS = {"motion_blur": 0.0, "grayscale": 0.01, "noise": 0.0}   # 0.01 = Ultralytics' own greyscale


def normalise_effects(effects: Optional[Mapping[str, Any]]) -> Dict[str, float]:
    """Chances (0-1) for the extra image effects, with defaults filled in."""
    out = dict(DEFAULT_EFFECTS)
    for k, v in (effects or {}).items():
        if k in out and v is not None:
            out[k] = min(max(float(v), 0.0), 1.0)
    return out


def build_augmentations(effects: Optional[Mapping[str, Any]], LOG=None, tag: str = "") -> Optional[List[Any]]:
    """Ultralytics' default Albumentations set, with optional motion blur, more
    greyscale and sensor noise.

    Passing a custom list replaces Ultralytics' defaults, so they are repeated
    here at their usual 1% chance. Returns None when nothing differs from the
    defaults or custom effects aren't available (the defaults are then used).
    """
    e = normalise_effects(effects)
    if e == DEFAULT_EFFECTS:
        return None
    try:
        import albumentations as A
        from ultralytics.cfg import DEFAULT_CFG_DICT

        if "augmentations" not in DEFAULT_CFG_DICT:
            raise RuntimeError("this Ultralytics version has no 'augmentations' setting; update ultralytics")
        augs = [
            A.Blur(blur_limit=(3, 7), p=0.01),
            A.MedianBlur(blur_limit=(3, 7), p=0.01),
            A.ToGray(p=e["grayscale"]),
            A.CLAHE(clip_limit=(1.0, 4.0), tile_grid_size=(8, 8), p=0.01),
        ]
        if e["motion_blur"] > 0:
            augs.append(A.MotionBlur(blur_limit=MOTION_BLUR_LIMIT, p=e["motion_blur"]))
        if e["noise"] > 0:
            try:      # Albumentations 1.4.22+ / 2.x
                augs.append(A.GaussNoise(std_range=NOISE_STD, p=e["noise"]))
            except TypeError:   # older Albumentations
                augs.append(A.GaussNoise(var_limit=(10.0, 50.0), p=e["noise"]))
        return augs
    except Exception as ex:
        if LOG is not None:
            log_stage(LOG, "WARN", tag, message="Extra image effects are switched off; using Ultralytics' defaults",
                      reason=str(ex))
        return None


def _effects_message(e: Mapping[str, float]) -> Dict[str, Any]:
    return {k: v for k, v in e.items() if v != DEFAULT_EFFECTS[k]}


def build_train_kwargs(
    *,
    imgsz: int,
    batch: int,
    device: str,
    num_workers: int,
    optimizer: str,
    lr: Optional[float],
    momentum: Optional[float],
    weight_decay: Optional[float],
    patience: Optional[int],
    cache: Optional[str],
    extra: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Pure function: arguments for a fresh model.train() call."""
    kw: Dict[str, Any] = {
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "workers": num_workers,
        "optimizer": optimizer,
        "plots": True,
    }
    # With optimizer=auto Ultralytics picks its own lr0/momentum and ignores ours,
    # so only send them when they will actually be used.
    if optimizer.lower() != "auto":
        if lr is not None:
            kw["lr0"] = lr
        if momentum is not None:
            kw["momentum"] = momentum
    if weight_decay is not None:
        kw["weight_decay"] = weight_decay
    if patience is not None:
        kw["patience"] = patience
    if cache:
        kw["cache"] = cache
    kw.update(dict(extra or {}))
    return kw


def train_ultralytics_detector(
    *,
    tag: str,
    pretrained: str,
    raw_dataset: str,
    run_dir: str,
    epochs: int,
    imgsz: int,
    batch: int,
    device: str,
    lr: Optional[float],
    num_workers: int,
    optimizer: str,
    weight_decay: Optional[float],
    momentum: Optional[float],
    LOG,
    init_weights: Optional[str] = None,
    patience: Optional[int] = None,
    cache: Optional[str] = None,
    extra_train_args: Optional[Mapping[str, Any]] = None,
    data_fingerprint: Optional[str] = None,
    motion_blur: float = 0.0,
    effects: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    data_yaml = os.path.join(raw_dataset, "data.yaml")
    if not os.path.isfile(data_yaml):
        raise FileNotFoundError(f"Expected data.yaml at: {data_yaml}")

    det_dir = os.path.join(run_dir, "artifacts", "detectors", tag)
    paths = detector_paths(det_dir)
    os.makedirs(det_dir, exist_ok=True)

    status = _read_json(paths["status_json"])
    if lr is not None and optimizer.lower() == "auto":
        log_stage(
            LOG, "WARN", tag,
            message="--lr is ignored when --optimizer is auto (Ultralytics chooses its own). "
                    "Set --optimizer SGD or AdamW to use your learning rate.",
        )

    with component_stage(LOG, tag, pretrained=pretrained, data_yaml=data_yaml, target_epochs=epochs,
                         imgsz=imgsz, batch=batch, device=device):
        infos = [read_checkpoint_info(paths["resume_last_pt"]), read_checkpoint_info(paths["last_pt"])]
        any_ckpt = any(os.path.isfile(paths[k]) for k in ("best_pt", "last_pt", "resume_last_pt"))
        plan = plan_training(
            target_epochs=epochs,
            resumable=newest_resumable(infos),
            any_checkpoint=any_ckpt,
            status=status,
        )
        log_stage(LOG, "INFO", tag, plan=plan.action, completed_epochs=plan.completed_epochs,
                  target_epochs=epochs, reason=plan.reason)

        # Runs made by the previous version of this code counted extensions separately.
        legacy = _read_json(os.path.join(det_dir, "detector_state.json"))
        legacy_done = legacy.get("effective_completed_epochs")
        if not status and legacy_done and int(legacy_done) != plan.completed_epochs:
            log_stage(
                LOG, "WARN", tag,
                message="This run was extended with an older version of the code; epoch counts restart "
                        "from that extension. To be safe, start a new run with --init_weights <best.pt>.",
                legacy_total_epochs=legacy_done, checkpoint_epochs=plan.completed_epochs,
            )

        if (
            plan.action == "resume"
            and data_fingerprint
            and status.get("data_fingerprint")
            and status["data_fingerprint"] != data_fingerprint
        ):
            log_stage(
                LOG, "WARN", tag,
                message="The training data has changed since this run started. Resuming anyway; "
                        "if that was not intended, start a new run.",
            )

        history = list(status.get("history") or [])
        t0 = time.time()

        if plan.action != "done":
            model_cls = _model_class(tag, pretrained)
            fresh_kwargs = build_train_kwargs(
                imgsz=imgsz, batch=batch, device=device, num_workers=num_workers,
                optimizer=optimizer, lr=lr, momentum=momentum, weight_decay=weight_decay,
                patience=patience, cache=cache, extra=extra_train_args,
            )

            status.update({
                "version": STATUS_VERSION,
                "tag": tag,
                "target_epochs": epochs,
                "finished": False,
                "early_stopped": False,
                "data_fingerprint": data_fingerprint or status.get("data_fingerprint"),
            })
            history.append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "action": plan.action,
                            "from_epoch": plan.completed_epochs, "target_epochs": epochs})
            status["history"] = history
            _write_json(paths["status_json"], status)

            if plan.action == "fresh":
                _set_aside_unresumable_folder(paths["train_dir"], LOG, tag)
                start = init_weights or pretrained
                if init_weights and not os.path.isfile(init_weights):
                    raise FileNotFoundError(f"--init_weights not found: {init_weights}")
                model = model_cls(start)
                model.add_callback("on_model_save", _shadow_copy_callback(paths["resume_last_pt"], LOG, tag))
                model.add_callback("on_fit_epoch_end", _epoch_log_callback(LOG, tag, epochs))
                run_effects = normalise_effects({"motion_blur": motion_blur, **dict(effects or {})})
                status["effects"] = run_effects
                status["motion_blur"] = run_effects["motion_blur"]
                _write_json(paths["status_json"], status)
                augs = build_augmentations(run_effects, LOG, tag)
                if augs is not None:
                    fresh_kwargs = {**fresh_kwargs, "augmentations": augs}
                    log_stage(LOG, "INFO", tag, message="Extra image effects added to training images",
                              **_effects_message(run_effects))
                log_stage(LOG, "INFO", tag, message="Starting fresh training", start_weights=start)
                model.train(
                    data=data_yaml, epochs=epochs, project=det_dir, name="train", exist_ok=True,
                    **fresh_kwargs,
                )
            else:
                ck = plan.checkpoint
                assert ck is not None
                if ck.train_args.get("imgsz") not in (None, imgsz):
                    log_stage(LOG, "WARN", tag, message="Keeping the run's original image size",
                              run_imgsz=ck.train_args.get("imgsz"), requested=imgsz)
                changed = {k: v for k, v in (extra_train_args or {}).items()
                           if k in ck.train_args and ck.train_args[k] != v}
                if changed:
                    log_stage(LOG, "WARN", tag,
                              message="Training settings are fixed for a run; keeping the original values. "
                                      "Start a new run to use different settings.",
                              ignored=",".join(f"{k}={v}" for k, v in changed.items()),
                              kept=",".join(f"{k}={ck.train_args[k]}" for k in changed))
                overrides = {"device": device, "batch": batch, "workers": num_workers}
                if patience is not None:
                    overrides["patience"] = patience
                if cache:
                    overrides["cache"] = cache
                kept = normalise_effects(status.get("effects") or {"motion_blur": status.get("motion_blur", 0.0)})
                asked = normalise_effects({"motion_blur": motion_blur, **dict(effects or {})})
                if asked != kept:
                    log_stage(LOG, "WARN", tag,
                              message="Image effects are fixed for a run; keeping the original values. "
                                      "Start a new run to change them.",
                              requested=",".join(f"{k}={v}" for k, v in asked.items()),
                              kept=",".join(f"{k}={v}" for k, v in kept.items()))
                augs = build_augmentations(kept, LOG, tag)
                if augs is not None:
                    overrides["augmentations"] = augs
                old_epochs = ck.train_args.get("epochs")
                if old_epochs and int(old_epochs) != epochs:
                    a = ck.train_args
                    if str(a.get("optimizer", "auto")).lower() == "auto" or a.get("lr0") is None:
                        log_stage(LOG, "WARN", tag, message="Cannot keep the learning-rate schedule smooth for "
                                  "this run (its optimizer was not recorded); the rate may jump when extending.")
                    else:
                        sched = extension_schedule(
                            lr0=float(a["lr0"]), lrf=float(a.get("lrf", 0.01)), old_epochs=int(old_epochs),
                            new_epochs=epochs, done=plan.completed_epochs,
                            close_mosaic=int(a.get("close_mosaic") or 0), cos=bool(a.get("cos_lr")),
                        )
                        overrides.update(sched)
                        log_stage(LOG, "INFO", tag,
                                  message="Extending: learning rate continues from where it was"
                                          + (" and mosaic stays off" if "close_mosaic" in sched else ""),
                                  lr_now=round(float(a["lr0"]) * _schedule_fraction(
                                      plan.completed_epochs, int(old_epochs), float(a.get("lrf", 0.01)),
                                      bool(a.get("cos_lr"))), 7),
                                  lr_final=round(float(a["lr0"]) * float(a.get("lrf", 0.01)), 7))
                new_args = patch_train_args(
                    ck.train_args, epochs=epochs, train_dir=paths["train_dir"],
                    data_yaml=data_yaml, overrides=overrides,
                )
                write_patched_checkpoint(ck.path, paths["resume_from_pt"], new_args)
                dedupe_results_csv(paths["results_csv"])
                model = model_cls(paths["resume_from_pt"])
                model.add_callback("on_model_save", _shadow_copy_callback(paths["resume_last_pt"], LOG, tag))
                model.add_callback("on_fit_epoch_end", _epoch_log_callback(LOG, tag, epochs))
                model.add_callback("on_train_start", _restore_early_stopping_callback(paths["results_csv"], LOG, tag))
                log_stage(LOG, "INFO", tag, message="Resuming", from_checkpoint=ck.path,
                          from_epoch=plan.completed_epochs + 1, to_epoch=epochs)
                model.train(resume=True, data=data_yaml, device=device, batch=batch)

            # model.train() returned normally: the run is finished (target reached or early-stopped).
            dedupe_results_csv(paths["results_csv"])
            after = newest_resumable([read_checkpoint_info(paths["resume_last_pt"])])
            done = after.completed_epochs if after else len(read_results_rows(paths["results_csv"]))
            status.update({
                "finished": True,
                "completed_epochs": done,
                "early_stopped": done < epochs,
            })
            _write_json(paths["status_json"], status)
            if os.path.isfile(paths["resume_from_pt"]):
                os.remove(paths["resume_from_pt"])
            if done < epochs:
                log_stage(LOG, "INFO", tag, message="Stopped early because the model stopped improving",
                          completed_epochs=done, target_epochs=epochs)
        else:
            status.setdefault("completed_epochs", plan.completed_epochs)

        summary = best_epoch_summary(read_results_rows(paths["results_csv"]))
        best = paths["best_pt"] if os.path.isfile(paths["best_pt"]) else None
        result = {
            "tag": tag,
            "action": plan.action,
            "best_weights": best,
            "completed_epochs": int(status.get("completed_epochs") or plan.completed_epochs),
            "target_epochs": epochs,
            "early_stopped": bool(status.get("early_stopped")),
            "best_epoch_metrics": summary,
            "score": summary.get("map50_95") or 0.0,
            "train_dir": paths["train_dir"],
        }
        log_stage(LOG, "RESULT", tag, best=best, best_epoch=summary.get("best_epoch"),
                  map50_95=summary.get("map50_95"), elapsed_sec=round(time.time() - t0, 1))
        return result
