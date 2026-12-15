from pathlib import Path
import json
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest
import yaml
from PIL import Image

from src.dataset_merge import (
    find_near_duplicates,
    merge_yolo_detection_datasets,
    parse_class_map,
    remap_label_lines,
)
from src.train_det import (
    champion_score,
    parse_model_batches,
    parse_model_list,
    parse_train_args,
)
from src.train_det_ultra import (
    LegacyRunError,
    best_epoch_summary,
    build_train_kwargs,
    checkpoint_info_from_dict,
    dedupe_results_csv,
    newest_resumable,
    patch_train_args,
    plan_training,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
_counter = {"n": 0}


def _unique_bytes() -> bytes:
    _counter["n"] += 1
    return f"fake-image-{_counter['n']}".encode()


def _make_yolo_dataset(root: Path, names, labels, split="train", images=None):
    for s in ("train", "valid"):
        (root / s / "images").mkdir(parents=True, exist_ok=True)
        (root / s / "labels").mkdir(parents=True, exist_ok=True)
    if split == "test":
        (root / "test" / "images").mkdir(parents=True, exist_ok=True)
        (root / "test" / "labels").mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(
        yaml.safe_dump({"train": "train/images", "val": "valid/images", "nc": len(names), "names": names}),
        encoding="utf-8",
    )
    for stem, line in labels.items():
        data = (images or {}).get(stem) or _unique_bytes()
        (root / split / "images" / f"{stem}.jpg").write_bytes(data)
        (root / split / "labels" / f"{stem}.txt").write_text(line, encoding="utf-8")


def _labels(root: Path, split="train") -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted((root / split / "labels").glob("*.txt")))


def _ckpt(epoch, planned, optimizer=True):
    return {"epoch": epoch, "optimizer": {"state": 1} if optimizer else None,
            "train_args": {"epochs": planned, "imgsz": 640, "data": "/old/data.yaml",
                           "project": "/old", "name": "train", "save_dir": "/old/train"}}


# --------------------------------------------------------------------------- #
# CLI parsing
# --------------------------------------------------------------------------- #
def test_parse_model_list_allows_one_or_many():
    assert parse_model_list(None) == ["yolo26n"]
    assert parse_model_list("yolo26n, yolo26s, rtdetr-l") == ["yolo26n", "yolo26s", "rtdetr-l"]


def test_parse_model_batches_normalizes_weight_suffix():
    assert parse_model_batches("yolo26n.pt=8,rtdetr-l=2") == {"yolo26n": 8, "rtdetr-l": 2}


def test_parse_train_args_types_and_guards():
    assert parse_train_args("hsv_v=0.6,cos_lr=true,degrees=5") == {"hsv_v": 0.6, "cos_lr": True, "degrees": 5}
    with pytest.raises(ValueError):
        parse_train_args("epochs=10")


# --------------------------------------------------------------------------- #
# Resume / extend planning
# --------------------------------------------------------------------------- #
def test_checkpoint_info_distinguishes_stripped_and_resumable():
    live = checkpoint_info_from_dict("a", _ckpt(epoch=19, planned=50))
    assert live.resumable and live.completed_epochs == 20 and live.planned_epochs == 50
    stripped = checkpoint_info_from_dict("b", _ckpt(epoch=-1, planned=50, optimizer=False))
    assert not stripped.resumable and stripped.completed_epochs == 0


def test_plan_fresh_when_nothing_exists():
    plan = plan_training(target_epochs=50, resumable=None, any_checkpoint=False, status={})
    assert plan.action == "fresh"


def test_plan_resumes_interrupted_run():
    ck = checkpoint_info_from_dict("a", _ckpt(epoch=19, planned=50))
    plan = plan_training(target_epochs=50, resumable=ck, any_checkpoint=True, status={})
    assert plan.action == "resume" and plan.completed_epochs == 20


def test_plan_extends_interrupted_run_to_more_epochs():
    ck = checkpoint_info_from_dict("a", _ckpt(epoch=19, planned=50))
    plan = plan_training(target_epochs=75, resumable=ck, any_checkpoint=True, status={})
    assert plan.action == "resume" and "50 to 75" in plan.reason


def test_plan_extends_finished_run():
    ck = checkpoint_info_from_dict("a", _ckpt(epoch=49, planned=50))
    status = {"finished": True, "completed_epochs": 50, "target_epochs": 50}
    plan = plan_training(target_epochs=75, resumable=ck, any_checkpoint=True, status=status)
    assert plan.action == "resume" and plan.completed_epochs == 50


def test_plan_done_when_target_reached():
    ck = checkpoint_info_from_dict("a", _ckpt(epoch=49, planned=50))
    assert plan_training(target_epochs=50, resumable=ck, any_checkpoint=True, status={}).action == "done"
    assert plan_training(target_epochs=40, resumable=ck, any_checkpoint=True, status={}).action == "done"


def test_plan_respects_early_stop_but_allows_raising_target():
    ck = checkpoint_info_from_dict("a", _ckpt(epoch=31, planned=50))
    status = {"finished": True, "early_stopped": True, "completed_epochs": 32, "target_epochs": 50}
    assert plan_training(target_epochs=50, resumable=ck, any_checkpoint=True, status=status).action == "done"
    assert plan_training(target_epochs=75, resumable=ck, any_checkpoint=True, status=status).action == "resume"


def test_plan_legacy_unresumable_run():
    with pytest.raises(LegacyRunError):
        plan_training(target_epochs=50, resumable=None, any_checkpoint=True, status={})
    done = plan_training(target_epochs=50, resumable=None, any_checkpoint=True,
                         status={"finished": True, "completed_epochs": 50})
    assert done.action == "done"


def test_newest_resumable_prefers_most_progress():
    a = checkpoint_info_from_dict("a", _ckpt(epoch=10, planned=50))
    b = checkpoint_info_from_dict("b", _ckpt(epoch=12, planned=50))
    c = checkpoint_info_from_dict("c", _ckpt(epoch=-1, planned=50, optimizer=False))
    assert newest_resumable([a, None, b, c]).path == "b"
    assert newest_resumable([c, None]) is None


def test_patch_train_args_updates_target_and_paths(tmp_path):
    train_dir = tmp_path / "det" / "train"
    new = patch_train_args(_ckpt(10, 50)["train_args"], epochs=75, train_dir=str(train_dir),
                           data_yaml=str(tmp_path / "ds" / "data.yaml"),
                           overrides={"batch": 32, "cache": None})
    assert new["epochs"] == 75
    assert new["save_dir"] == str(train_dir.resolve())
    assert new["project"] == str((tmp_path / "det").resolve()) and new["name"] == "train"
    assert new["data"].endswith("data.yaml") and new["exist_ok"] is True
    assert new["batch"] == 32 and "cache" not in new
    assert new["imgsz"] == 640  # untouched


# --------------------------------------------------------------------------- #
# Results and settings
# --------------------------------------------------------------------------- #
def test_best_epoch_uses_fitness_not_last_row():
    rows = [
        {"epoch": 1, "metrics/mAP50(B)": 0.5, "metrics/mAP50-95(B)": 0.30},
        {"epoch": 2, "metrics/mAP50(B)": 0.7, "metrics/mAP50-95(B)": 0.45},
        {"epoch": 3, "metrics/mAP50(B)": 0.6, "metrics/mAP50-95(B)": 0.40},
    ]
    summary = best_epoch_summary(rows)
    assert summary["best_epoch"] == 2 and summary["map50_95"] == 0.45


def test_dedupe_results_csv_keeps_latest_row_per_epoch(tmp_path):
    p = tmp_path / "results.csv"
    p.write_text("epoch,loss\n1,0.9\n2,0.8\n2,0.7\n3,0.6\n", encoding="utf-8")
    assert dedupe_results_csv(str(p)) == 1
    assert p.read_text(encoding="utf-8").splitlines() == ["epoch,loss", "1,0.9", "2,0.7", "3,0.6"]


def test_build_train_kwargs_drops_lr_when_optimizer_auto():
    common = dict(imgsz=640, batch=16, device="0", num_workers=2, momentum=0.9,
                  weight_decay=None, patience=None, cache=None, extra={"hsv_v": 0.6})
    auto = build_train_kwargs(optimizer="auto", lr=0.001, **common)
    assert "lr0" not in auto and "momentum" not in auto and auto["hsv_v"] == 0.6
    sgd = build_train_kwargs(optimizer="SGD", lr=0.001, **common)
    assert sgd["lr0"] == 0.001 and sgd["momentum"] == 0.9


def test_champion_score_prefers_focus_class():
    ev = {"overall": {"map50_95": 0.6}, "per_class": {"red": {"map50_95": 0.4}}}
    assert champion_score(ev, "red") == 0.4
    assert champion_score(ev, "grey") == 0.6
    assert champion_score(ev, None) == 0.6


# --------------------------------------------------------------------------- #
# Dataset merge
# --------------------------------------------------------------------------- #
def test_remap_label_lines_counts_drops():
    lines, counts = remap_label_lines("0 .5 .5 .1 .1\n1 .2 .2 .1 .1\nx bad\n7 .1 .1 .1 .1\n", {0: 2}, [1])
    assert lines == ["2 .5 .5 .1 .1"]
    assert counts == {"dropped": 1, "unmapped": 1, "bad": 1}


def test_merge_remaps_classes_and_drops_rats_as_background(tmp_path):
    ds1 = tmp_path / "squirrel_3class"
    ds2 = tmp_path / "red_rat"
    _make_yolo_dataset(ds1, ["red squirrels", "grey squirrels", "martens"],
                       {"a": "0 0.5 0.5 0.1 0.1\n1 0.4 0.4 0.1 0.1\n2 0.3 0.3 0.1 0.1\n"})
    _make_yolo_dataset(ds2, ["red squirrels", "rats"], {"b": "1 0.5 0.5 0.2 0.2\n", "c": "0 0.2 0.2 0.1 0.1\n"})

    merged = Path(merge_yolo_detection_datasets(
        dataset_roots=[str(ds1), str(ds2)], output_dir=str(tmp_path / "merged"),
        target_classes=["red", "grey", "marten"], drop_classes=["rat"],
    ))
    data = yaml.safe_load((merged / "data.yaml").read_text(encoding="utf-8"))
    assert data["names"] == ["red", "grey", "marten"] and "test" not in data
    assert len(list((merged / "train" / "images").glob("*.jpg"))) == 3  # rat image kept
    report = json.loads((merged / "merge_report.json").read_text(encoding="utf-8"))
    assert report["splits"]["train"]["background_images"] == 1
    assert report["splits"]["train"]["boxes"] == {"red": 2, "grey": 1, "marten": 1}
    assert report["dropped_label_lines"] == 1
    assert "0 0.2 0.2 0.1 0.1" in _labels(merged)


def test_merge_rejects_classes_that_are_neither_kept_nor_dropped(tmp_path):
    ds = tmp_path / "unexpected"
    _make_yolo_dataset(ds, ["brown squirrel"], {"a": "0 0.5 0.5 0.1 0.1\n"})
    with pytest.raises(ValueError) as exc:
        merge_yolo_detection_datasets(dataset_roots=[str(ds)], output_dir=str(tmp_path / "m"),
                                      target_classes=["red"], class_map=parse_class_map(""))
    assert "brown squirrel" in str(exc.value) and "--drop_classes" in str(exc.value)


def test_merge_removes_duplicates_and_train_eval_leaks(tmp_path):
    same = b"identical-image"
    ds1 = tmp_path / "one"
    ds2 = tmp_path / "two"
    _make_yolo_dataset(ds1, ["red"], {"a": "0 .5 .5 .1 .1\n"}, images={"a": same})
    _make_yolo_dataset(ds1, ["red"], {"v": "0 .5 .5 .1 .1\n"}, split="valid", images={"v": b"valid-img"})
    # ds2 has the same image as ds1/train (duplicate) and ds1's valid image in its train (leak)
    _make_yolo_dataset(ds2, ["red"], {"x": "0 .5 .5 .1 .1\n", "y": "0 .5 .5 .1 .1\n"},
                       images={"x": same, "y": b"valid-img"})
    merged = Path(merge_yolo_detection_datasets(dataset_roots=[str(ds1), str(ds2)],
                                                output_dir=str(tmp_path / "m"), target_classes=["red"]))
    report = json.loads((merged / "merge_report.json").read_text(encoding="utf-8"))
    assert report["duplicates_skipped"] == 1
    assert report["cross_split_duplicates_removed_from_train"] == 1
    assert report["splits"]["train"]["images"] == 1 and report["splits"]["valid"]["images"] == 1


def test_merge_reuses_output_when_inputs_unchanged(tmp_path):
    ds = tmp_path / "src"
    _make_yolo_dataset(ds, ["red", "rat"], {"a": "0 .5 .5 .1 .1\n"})
    out = tmp_path / "m"
    kw = dict(dataset_roots=[str(ds)], output_dir=str(out), target_classes=["red"], drop_classes=["rat"])
    merge_yolo_detection_datasets(**kw)
    marker = out / "train" / "labels" / "marker.txt"
    marker.write_text("x", encoding="utf-8")
    merge_yolo_detection_datasets(**kw)
    assert marker.exists()  # reused, not rebuilt
    (ds / "train" / "labels" / "a.txt").write_text("0 .4 .4 .1 .1\n", encoding="utf-8")
    (ds / "train" / "images" / "b.jpg").write_bytes(b"new")
    merge_yolo_detection_datasets(**kw)
    assert not marker.exists()  # inputs changed, rebuilt


def test_merge_replaces_stale_output_folder(tmp_path):
    ds = tmp_path / "source"
    _make_yolo_dataset(ds, ["red"], {"a": "0 0.5 0.5 0.1 0.1\n"})
    out = tmp_path / "merged"
    (out / "train" / "labels").mkdir(parents=True)
    (out / "train" / "labels" / "stale.txt").write_text("stale", encoding="utf-8")
    merge_yolo_detection_datasets(dataset_roots=[str(ds)], output_dir=str(out), target_classes=["red"])
    assert not (out / "train" / "labels" / "stale.txt").exists()


def test_near_duplicate_detection_with_real_images(tmp_path):
    def gradient(path, flip=False, noise=0):
        im = Image.new("L", (64, 48))
        im.putdata([((x * 4) if not flip else (255 - x * 4)) % 256 + (noise if (x + y) % 7 == 0 else 0)
                    for y in range(48) for x in range(64)])
        im.convert("RGB").save(path)

    ds = tmp_path / "frames"
    _make_yolo_dataset(ds, ["red"], {})
    gradient(ds / "train" / "images" / "f1.jpg")
    gradient(ds / "train" / "images" / "other.jpg", flip=True)
    gradient(ds / "valid" / "images" / "f2.jpg", noise=3)  # near copy of f1
    merged = Path(merge_yolo_detection_datasets(dataset_roots=[str(ds)], output_dir=str(tmp_path / "m"),
                                                target_classes=["red"]))
    report = json.loads((merged / "merge_report.json").read_text())
    near = report["near_duplicates_train_vs_eval"]
    assert near["action"] == "report"
    assert near["same_photo"]["train_images"] == 1
    assert near["same_photo"]["examples"][0]["train"].endswith("f1.jpg")
    assert report["splits"]["train"]["images"] == 2
    assert (merged / "near_duplicate_examples" / "same_photo" / "pair_00.jpg").is_file()

    removed = Path(merge_yolo_detection_datasets(dataset_roots=[str(ds)], output_dir=str(tmp_path / "m2"),
                                                 target_classes=["red"], near_duplicates="remove"))
    report = json.loads((removed / "merge_report.json").read_text())
    assert report["near_duplicates_removed_from_train"] == 1
    assert report["splits"]["train"]["images"] == 1
    assert [p.name for p in (removed / "train" / "images").iterdir()][0].endswith("other.jpg")


def test_same_scene_with_moved_animal_is_kept(tmp_path):
    """Camera-trap frames: same background, squirrel in a different place -> not a duplicate."""
    from PIL import ImageDraw

    def frame(path, x):
        im = Image.new("RGB", (320, 240), (60, 90, 50))
        d = ImageDraw.Draw(im)
        for i in range(0, 320, 40):          # 'trees'
            d.rectangle([i, 0, i + 12, 240], fill=(40, 30, 20))
        d.rectangle([x, 160, x + 14, 172], fill=(200, 80, 30))   # small 'squirrel'
        im.save(path)
        return f"0 {(x + 7) / 320:.4f} {166 / 240:.4f} {14 / 320:.4f} {12 / 240:.4f}\n"

    ds = tmp_path / "cam"
    _make_yolo_dataset(ds, ["red"], {})
    (ds / "train" / "labels" / "t.txt").write_text(frame(ds / "train" / "images" / "t.jpg", 70))
    (ds / "valid" / "labels" / "v.txt").write_text(frame(ds / "valid" / "images" / "v.jpg", 230))
    merged = Path(merge_yolo_detection_datasets(dataset_roots=[str(ds)], output_dir=str(tmp_path / "m"),
                                                target_classes=["red"], near_duplicates="remove"))
    report = json.loads((merged / "merge_report.json").read_text())
    near = report["near_duplicates_train_vs_eval"]
    assert near["same_photo"]["train_images"] == 0
    assert near["similar_scene"]["train_images"] == 1
    assert report["near_duplicates_removed_from_train"] == 0
    assert report["splits"]["train"]["images"] == 1
    assert (merged / "near_duplicate_examples" / "similar_scene" / "pair_00.jpg").is_file()


def test_labels_and_pixels_match_rules():
    from src.dataset_merge import classify_near_duplicates, labels_match, pixels_match

    assert labels_match([], [])
    assert labels_match(["0 .5 .5 .2 .2"], ["0 .51 .5 .2 .2"])
    assert not labels_match(["0 .5 .5 .2 .2"], ["0 .8 .5 .2 .2"])        # moved
    assert not labels_match(["0 .5 .5 .2 .2"], ["1 .5 .5 .2 .2"])        # other class
    assert not labels_match(["0 .5 .5 .2 .2"], [])
    a = bytes(range(256)) * 16
    b = bytes(min(255, v + 1) for v in a)                               # re-saved copy
    c = bytes(255 if i < 200 else v for i, v in enumerate(a))           # animal moved
    assert pixels_match(a, b) and not pixels_match(a, c)
    same, similar = classify_near_duplicates(
        {"t1": ["e1"], "t2": ["e2"]},
        {"t1": ["0 .5 .5 .2 .2"], "e1": ["0 .5 .5 .2 .2"], "t2": [], "e2": []},
        {"t1": a, "e1": b, "t2": a, "e2": c},
    )
    assert same == [("t1", "e1")] and similar == [("t2", "e2")]


def test_find_near_duplicates_pure():
    res = find_near_duplicates([("t1", 0b1111), ("t2", 0xFFFF0000)], [("e1", 0b0111)], max_bits=1)
    assert res["pairs"] == 1 and res["examples"][0]["train"] == "t1" and res["train_names"] == ["t1"]


def test_confidence_table_reads_curves():
    import numpy as np
    from types import SimpleNamespace
    from src.train_det import confidence_table

    px = np.linspace(0, 1, 1000)
    p = np.vstack([px])                 # precision rises with confidence
    r = np.vstack([1 - px])             # recall falls
    f1 = 2 * p * r / (p + r + 1e-9)
    metrics = SimpleNamespace(box=SimpleNamespace(px=px, p_curve=p, r_curve=r, f1_curve=f1),
                              ap_class_index=[0])
    table = confidence_table(metrics, {0: "red"})["red"]
    row = next(t for t in table["by_confidence"] if t["conf"] == 0.7)
    assert abs(row["precision"] - 0.7) < 0.01 and abs(row["recall"] - 0.3) < 0.01
    assert abs(table["best_f1_confidence"] - 0.5) < 0.01


def test_export_model_skips_up_to_date_exports(tmp_path):
    import os
    import time
    from src.train_det import export_model

    weights = tmp_path / "m.pt"
    weights.write_bytes(b"w")
    (tmp_path / "m.onnx").write_bytes(b"o")
    (tmp_path / "m_openvino_model").mkdir()
    later = time.time() + 5
    os.utime(tmp_path / "m.onnx", (later, later))
    os.utime(tmp_path / "m_openvino_model", (later, later))
    out = export_model(str(weights), ["onnx", "openvino"], 640, LOG=None, tag="t")
    assert out == {"onnx": str(tmp_path / "m.onnx"), "openvino": str(tmp_path / "m_openvino_model")}


def test_early_stop_status():
    from types import SimpleNamespace
    from src.train_det_ultra import early_stop_status

    stopper = SimpleNamespace(patience=20, best_epoch=100)
    assert early_stop_status(stopper, 107) == {"best_epoch": 100, "no_improvement": "7/20"}
    assert early_stop_status(SimpleNamespace(patience=float("inf"), best_epoch=3), 5) == {}
    assert early_stop_status(None, 5) == {}


# --------------------------------------------------------------------------- #
# Error analysis
# --------------------------------------------------------------------------- #
def test_match_image_sorts_outcomes():
    from src.error_analysis import match_image

    red, grey = 0, 1
    gts = [(red, (10, 10, 50, 50)), (red, (100, 100, 140, 140)), (red, (200, 200, 230, 230)),
           (grey, (300, 300, 340, 340))]
    preds = [(red, 0.9, (12, 11, 51, 50)),       # hit
             (grey, 0.7, (101, 100, 140, 141)),  # red called grey
             (red, 0.6, (301, 300, 340, 341)),   # grey called red -> false alarm on another animal
             (red, 0.4, (500, 500, 530, 530))]   # false alarm on background
    m = match_image(gts, preds, red)
    assert len(m["hit"]) == 1 and len(m["missed"]) == 1 and len(m["confused"]) == 1
    assert m["confused"][0]["pred_cls"] == grey
    assert sorted(a["on"] for a in m["false_alarm"]) == ["another animal", "background"]


def test_match_image_found_but_box_mismatch():
    from src.error_analysis import match_image
    red = 0
    gts = [(red, (0, 0, 100, 40))]                    # label includes a long tail
    preds = [(red, 0.9, (0, 0, 35, 40))]              # model boxes just the body: overlap 35%
    m = match_image(gts, preds, red)
    assert len(m["poor_box"]) == 1 and not m["missed"] and not m["false_alarm"] and not m["hit"]
    assert abs(m["poor_box"][0]["iou"] - 0.35) < 1e-6
    m = match_image(gts, [(red, 0.9, (95, 0, 140, 40))], red)   # barely touching: still a miss + alarm
    assert len(m["missed"]) == 1 and len(m["false_alarm"]) == 1


def test_size_bucket_uses_model_scale():
    from src.error_analysis import size_bucket

    # 1920x1080 frame shrunk to 640: a 60x60 px squirrel becomes 20x20 -> small
    assert size_bucket((0, 0, 60, 60), (1920, 1080), 640) == "small"
    assert size_bucket((0, 0, 60, 60), (1920, 1080), 960) == "small"   # 30 px
    assert size_bucket((0, 0, 150, 150), (1920, 1080), 640) == "medium"
    assert size_bucket((0, 0, 400, 400), (1920, 1080), 640) == "large"


def test_save_case_image_writes_picture(tmp_path):
    from src.error_analysis import save_case_image

    src = tmp_path / "f.jpg"
    Image.new("RGB", (640, 360), (40, 80, 40)).save(src)
    dst = tmp_path / "out" / "case.jpg"
    save_case_image(str(src), str(dst), "MISSED red (small)", (300, 200, 310, 210),
                    [("red (label)", (300, 200, 310, 210), "#33dd55")])
    with Image.open(dst) as im:
        assert im.height == 360 + 30 and im.width > 640        # small squirrel: photo + zoomed panel
    save_case_image(str(src), str(dst), "MISSED red (large)", (100, 50, 500, 330),
                    [("red (label)", (100, 50, 500, 330), "#33dd55")])
    with Image.open(dst) as im:
        assert im.height == 480 + 30 and im.width < 900         # large squirrel: one bigger photo, no repeat


# --- extension schedule -------------------------------------------------------

def _lr_at(lr0, lrf, done, epochs, cos):
    from src.train_det_ultra import _schedule_fraction
    return lr0 * _schedule_fraction(done, epochs, lrf, cos)


import pytest


@pytest.mark.parametrize("old,new,done,cos", [
    (80, 150, 80, False), (100, 120, 90, False), (50, 75, 23, False), (50, 75, 23, True), (50, 75, 50, True),
])
def test_extension_keeps_learning_rate_continuous(old, new, done, cos):
    from src.train_det_ultra import extension_schedule
    lr0, lrf = 0.001429, 0.01
    s = extension_schedule(lr0=lr0, lrf=lrf, old_epochs=old, new_epochs=new, done=done, close_mosaic=10, cos=cos)
    assert _lr_at(s["lr0"], s["lrf"], done, new, cos) == pytest.approx(_lr_at(lr0, lrf, done, old, cos), rel=1e-6)
    assert s["lr0"] * s["lrf"] == pytest.approx(lr0 * lrf, rel=1e-6)          # same final rate
    # never rises after the resume point
    assert _lr_at(s["lr0"], s["lrf"], done + 1, new, cos) <= _lr_at(lr0, lrf, done, old, cos) + 1e-12


def test_extension_keeps_mosaic_off_only_if_it_was_off():
    from src.train_det_ultra import extension_schedule
    s = extension_schedule(lr0=1e-3, lrf=0.01, old_epochs=80, new_epochs=150, done=80, close_mosaic=10)
    assert s["close_mosaic"] == 71 and 80 + 1 > 150 - s["close_mosaic"]   # Ultralytics closes mosaic on resume
    s = extension_schedule(lr0=1e-3, lrf=0.01, old_epochs=50, new_epochs=75, done=23, close_mosaic=10)
    assert "close_mosaic" not in s


# --- rotation tags -------------------------------------------------------------

def _tagged_jpeg(path, orientation):
    im = Image.new("RGB", (40, 20), (0, 0, 0))
    im.paste((255, 0, 0), (0, 0, 10, 10))          # red patch in the top-left of the stored pixels
    exif = im.getexif(); exif[0x0112] = orientation
    im.save(path, "JPEG", exif=exif.tobytes(), quality=95)


def test_copy_image_upright_applies_rotation_tag(tmp_path):
    from src.dataset_merge import copy_image_upright
    src, dst = tmp_path / "a.jpg", tmp_path / "b.jpg"
    _tagged_jpeg(src, 3)                            # "rotate 180"
    assert copy_image_upright(src, dst) is True
    with Image.open(dst) as im:
        assert im.getexif().get(0x0112, 1) == 1
        assert im.getpixel((35, 15))[0] > 200 and im.getpixel((2, 2))[0] < 60   # patch moved to bottom-right
    _tagged_jpeg(src, 1)
    assert copy_image_upright(src, dst) is False


def test_case_picture_follows_rotation_tag(tmp_path):
    from src.error_analysis import save_case_image
    src = tmp_path / "r.jpg"
    _tagged_jpeg(src, 6)                            # "rotate 90": shown 20 wide, 40 tall
    dst = tmp_path / "out.jpg"
    save_case_image(str(src), str(dst), "x", (0, 0, 5, 5), [])
    with Image.open(dst) as im:
        assert im.width < im.height + 60            # full panel is portrait, not landscape


# --- motion blur -----------------------------------------------------------------

def test_build_augmentations(monkeypatch):
    import types
    from src.train_det_ultra import build_augmentations, MOTION_BLUR_LIMIT, normalise_effects
    assert build_augmentations({}) is None                          # all defaults: let Ultralytics do it
    assert build_augmentations({"grayscale": 0.01, "motion_blur": 0}) is None

    class T:
        def __init__(self, name, **kw): self.name, self.kw = name, kw
    fake_a = types.ModuleType("albumentations")
    for n in ("Blur", "MedianBlur", "ToGray", "CLAHE", "MotionBlur", "GaussNoise"):
        setattr(fake_a, n, (lambda n: (lambda **kw: T(n, **kw)))(n))
    fake_cfg = types.ModuleType("ultralytics.cfg"); fake_cfg.DEFAULT_CFG_DICT = {"augmentations": None}
    fake_ul = types.ModuleType("ultralytics"); fake_ul.cfg = fake_cfg
    monkeypatch.setitem(sys.modules, "albumentations", fake_a)
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ul)
    monkeypatch.setitem(sys.modules, "ultralytics.cfg", fake_cfg)

    augs = build_augmentations({"motion_blur": 0.25})
    assert [a.name for a in augs] == ["Blur", "MedianBlur", "ToGray", "CLAHE", "MotionBlur"]
    assert augs[-1].kw == {"blur_limit": MOTION_BLUR_LIMIT, "p": 0.25}
    assert all(a.kw["p"] == 0.01 for a in augs[:-1])                # Ultralytics' defaults kept

    augs = build_augmentations({"grayscale": 0.08, "noise": 0.15})
    names = {a.name: a.kw for a in augs}
    assert names["ToGray"]["p"] == 0.08 and names["GaussNoise"]["p"] == 0.15 and "MotionBlur" not in names
    assert normalise_effects({"noise": 3})["noise"] == 1.0          # clamped to a valid chance

    fake_cfg.DEFAULT_CFG_DICT = {}                                   # old Ultralytics: switched off, no crash
    assert build_augmentations({"motion_blur": 0.25}) is None


# --- log file survives Drive reconnects -------------------------------------------

def test_log_file_survives_write_failures(tmp_path, monkeypatch):
    import builtins, logging
    from src.logger import ReconnectingFileHandler
    path = tmp_path / "run.log"
    h = ReconnectingFileHandler(str(path)); h.setFormatter(logging.Formatter("%(message)s"))
    rec = lambda m: logging.LogRecord("x", logging.INFO, __file__, 1, m, None, None)
    h.emit(rec("one"))
    real_open = builtins.open
    monkeypatch.setattr(builtins, "open", lambda *a, **k: (_ for _ in ()).throw(OSError(107, "Transport endpoint is not connected")))
    h.emit(rec("two"))                                   # no exception, no traceback
    monkeypatch.setattr(builtins, "open", real_open)
    h.emit(rec("three"))
    text = path.read_text()
    assert "one" in text and "three" in text and "unavailable for 1 line" in text and "two" not in text
