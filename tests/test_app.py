"""Tests for the app engine: decoding model output, tracking, playback boxes, review, export."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.engine.detector import OnnxDetector, letterbox, nms
from app.engine.scanner import boxes_at, final_status, friendly_name, group_bursts
from app.engine.tracker import Tracker


def _det(fmt="ultralytics", names=None):
    d = OnnxDetector.__new__(OnnxDetector)
    d.names = names or {0: "red", 1: "grey"}
    d.info = {"format": fmt}
    d.iou = 0.6
    return d


def test_decode_raw_head_with_nms_and_unletterbox():
    d = _det()
    # 2 classes, 3 candidates in a 960x960 input: two overlapping reds and one grey
    raw = np.zeros((1, 6, 3), np.float32)
    raw[0, :, 0] = [480, 480, 100, 100, 0.9, 0.1]
    raw[0, :, 1] = [482, 481, 100, 100, 0.8, 0.1]     # duplicate, removed by NMS
    raw[0, :, 2] = [200, 300, 50, 50, 0.1, 0.7]
    # frame 1920x1080 letterboxed into 960: r = 0.5, pad y = (960 - 540) / 2 = 210
    dets = d._decode(raw, 0.25, 0.5, 0.0, 210.0, (1080, 1920))
    assert [x.name for x in dets] == ["red", "grey"]
    assert dets[0].box == pytest.approx((860.0, 440.0, 1060.0, 640.0))
    assert dets[0].conf == pytest.approx(0.9)


def test_decode_end_to_end():
    d = _det()
    e2e = np.zeros((1, 300, 6), np.float32)
    e2e[0, 0] = [100, 310, 200, 410, 0.95, 0]
    e2e[0, 1] = [10, 10, 20, 20, 0.1, 1]               # below the threshold
    dets = d._decode(e2e, 0.25, 0.5, 0.0, 210.0, (1080, 1920))
    assert len(dets) == 1 and dets[0].name == "red"
    assert dets[0].box == pytest.approx((200.0, 200.0, 400.0, 400.0))


def test_decode_yolov5_megadetector_style():
    d = _det("yolov5", {0: "animal", 1: "person", 2: "vehicle"})
    out = np.zeros((1, 50, 8), np.float32)
    out[0, 0] = [480, 480, 100, 100, 0.9, 0.1, 0.95, 0.0]   # person: 0.9 * 0.95
    out[0, 1] = [100, 100, 40, 40, 0.3, 0.9, 0.0, 0.0]      # animal: 0.27, below 0.3
    dets = d._decode(out, 0.3, 1.0, 0.0, 0.0, (960, 960))
    assert len(dets) == 1 and dets[0].name == "person" and dets[0].conf == pytest.approx(0.855)


def test_letterbox_keeps_shape_and_pads():
    img = np.zeros((1080, 1920, 3), np.uint8)
    out, r, (px, py) = letterbox(img, (960, 960))
    assert out.shape == (960, 960, 3) and r == pytest.approx(0.5) and py == pytest.approx(210)


def test_nms_keeps_best_of_overlapping():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]], float)
    assert nms(boxes, np.array([0.5, 0.9, 0.7]), 0.5) == [1, 2]


def test_tracker_links_moving_animal_and_drops_flicker():
    tr = Tracker(min_hits=2)
    for i in range(10):
        dets = [{"box": (10 + 8 * i, 10, 50 + 8 * i, 50), "conf": 0.8, "name": "red"}]
        if i == 4:
            dets.append({"box": (400, 400, 420, 420), "conf": 0.4, "name": "red"})   # one-frame flicker
        tr.update(i * 0.25, dets)
    tracks = tr.close()
    assert len(tracks) == 1 and tracks[0].hits == 10 and tracks[0].id == 1


def test_tracker_two_animals_at_once():
    tr = Tracker(min_hits=2)
    for i in range(6):
        tr.update(i * 0.25, [{"box": (10 + 5 * i, 10, 50 + 5 * i, 50), "conf": 0.9, "name": "red"},
                             {"box": (500 - 5 * i, 300, 540 - 5 * i, 340), "conf": 0.7, "name": "red"}])
    assert len(tr.close()) == 2


def test_boxes_at_interpolates_between_samples():
    tracks = [{"id": 1, "name": "red", "points": [{"t": 0.0, "box": [0, 0, 10, 10], "conf": 0.8},
                                                   {"t": 0.5, "box": [10, 0, 20, 10], "conf": 0.6}]}]
    b = boxes_at(tracks, 0.25, 4.0)
    assert b[0]["box"] == pytest.approx([5, 0, 15, 10]) and b[0]["conf"] == pytest.approx(0.7)
    assert boxes_at(tracks, 5.0, 4.0) == []


def test_final_status_follows_review():
    item = {"status": "check", "sightings": [{"name": "red", "confident": False, "review": None}]}
    assert final_status(item, "red") == "check"
    item["sightings"][0]["review"] = "yes"
    assert final_status(item, "red") == "red"
    item["sightings"][0]["review"] = "no"
    assert final_status(item, "red") == "empty"
    grey = {"status": "grey", "sightings": [{"name": "grey", "confident": True, "review": None}]}
    assert final_status(grey, "red") == "grey"


def test_friendly_names():
    assert friendly_name("red") == "Red squirrel" and friendly_name("puffin") == "Puffin"


def test_group_bursts(tmp_path):
    import time
    paths = []
    for i, gap in enumerate([0, 2, 2, 60, 1]):
        p = tmp_path / f"p{i}.jpg"; p.write_bytes(b"x")
        paths.append(p)
    t = time.time()
    for p, off in zip(paths, [0, 2, 4, 64, 65]):
        os.utime(p, (t + off, t + off))
    b = group_bursts(paths)
    assert len(set(b.values())) == 2


def test_export_rows_use_review_and_camera_location():
    os.environ.setdefault("SQUIRREL_DATA", "/tmp/sq_test")
    from app.server import export_rows
    res = {"target": "red", "files": [
        {"name": "a.mp4", "camera": "CAM03", "kind": "video", "datetime": "2026-11-01T07:00:00", "status": "check",
         "counts": {"red": 1}, "sightings": [{"name": "red", "confident": False, "review": "yes", "best_conf": 0.4,
                                              "start": 1.0, "end": 3.0, "snapshot": "s.jpg"}]},
        {"name": "b.mp4", "camera": "CAM03", "kind": "video", "datetime": None, "status": "empty", "counts": {},
         "sightings": []}]}
    rows = export_rows(res, {"CAM03": {"lat": 50.69, "lon": -1.96}})
    assert rows[0]["result"] == "Red squirrel" and rows[0]["reviewed"] == "confirmed" and rows[0]["latitude"] == 50.69
    assert rows[1]["result"] == "Empty" and rows[1]["count"] == 0


def test_brief_visit_at_start_and_damaged_frames_are_handled(tmp_path, monkeypatch):
    """A squirrel on screen for only 0.4 s at the very start (typical camera-trap trigger) is still
    found by Quick check, and an unreadable stretch later in the file doesn't stop the scan."""
    import cv2
    from app.engine import scanner as sc
    from app.engine.detector import Detection

    vid = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 180))
    for i in range(150):
        f = np.full((180, 320, 3), (40, 110, 60), np.uint8)
        if i < 12 or 120 <= i < 126:                       # brief visit at the start, another near the end
            cv2.rectangle(f, (100, 60), (140, 100), (30, 110, 220), -1)
        w.write(f)
    w.release()

    class Det:
        names = {0: "red"}
        info = {"file": "x.onnx", "names": names, "imgsz": [960, 960], "date": ""}
        provider = "cpu"
        def detect(self, frame, conf=0.25):
            return [Detection(0, "red", 0.8, (100, 60, 140, 100))] if frame[80, 120, 2] > 150 else []

    real_cap = cv2.VideoCapture
    class FlakyCap:                                          # frames 40-49 can't be read
        def __init__(self, p, *a): self.c = real_cap(p, *a); self.i = 0
        def __getattr__(self, k): return getattr(self.c, k)
        def grab(self):
            ok = self.c.grab(); self.i += 1
            return ok and not (40 <= self.i - 1 < 50)
        def read(self):
            ok, f = self.c.read(); self.i += 1
            return (False, None) if 40 <= self.i - 1 < 50 else (ok, f)
    monkeypatch.setattr(sc.cv2, "VideoCapture", FlakyCap)

    for mode in ("quick", "all"):
        s = sc.ScanSettings(folder=str(tmp_path), out_dir=str(tmp_path / f"out_{mode}"), mode=mode, save_clips=False)
        item = sc.Scanner(Det(), s, report=lambda e: None).scan_video(vid, "cam")
        assert item["status"] == "red", mode
        if mode == "all":                                    # kept going past the damaged frames
            assert any(x["start"] >= 3.9 for x in item["sightings"])


def test_nms_drops_box_nested_inside_a_stronger_one():
    # a tall box and a shorter one inside it on the same squirrel: keep one
    boxes = np.array([[100, 100, 160, 260], [100, 100, 160, 180]], float)
    assert nms(boxes, np.array([0.30, 0.23]), 0.6) == [0]


def test_review_saves_frames_with_yolo_labels(tmp_path):
    import cv2
    os.environ.setdefault("SQUIRREL_DATA", str(tmp_path / "data"))
    from app.server import _save_training_example
    img = np.full((100, 200, 3), 90, np.uint8)
    photo = tmp_path / "p.jpg"; cv2.imwrite(str(photo), img)
    scan = {"out_dir": str(tmp_path / "out")}
    res = {"model": {"names": {"0": "red", "1": "grey"}}}
    item = {"kind": "photo", "file": str(photo), "tracks": [], "sightings": [
        {"id": "cam__p__d1", "name": "red", "confident": False, "review": None, "box": [20, 10, 60, 50], "start": 0},
        {"id": "cam__p__d2", "name": "grey", "confident": True, "review": None, "box": [100, 20, 140, 80], "start": 0}]}
    _save_training_example(scan, item, item["sightings"][0], "yes", res)
    root = tmp_path / "out" / "Training examples"
    lab = (root / "confirmed" / "cam__p__d1.txt").read_text().split("\n")
    assert lab[0].startswith("0 0.200000 0.300000 0.200000 0.400000")       # the confirmed red
    assert lab[1].startswith("1 ")                                          # the confident grey too
    assert "names: ['red', 'grey']" in (root / "data.yaml").read_text()
    _save_training_example(scan, item, item["sightings"][0], "no", res)     # changed answer: moves
    assert not (root / "confirmed" / "cam__p__d1.jpg").exists()
    assert (root / "false alarms" / "cam__p__d1.txt").read_text().strip().startswith("1 ")   # only the grey


def test_split_halves_are_joined_but_separate_squirrels_are_not():
    from app.engine.detector import Detection, merge_split_boxes
    R = lambda box, c=0.6: Detection(0, "red", c, box)
    # head+body box above a tail box, lined up on the trunk -> one squirrel
    m = merge_split_boxes([R((840, 380, 960, 590), 0.61), R((840, 595, 970, 765), 0.4)])
    assert len(m) == 1 and m[0].box == (840, 380, 970, 765) and m[0].conf == 0.61
    # two squirrels sitting side by side at the feeder, touching -> two
    assert len(merge_split_boxes([R((100, 100, 160, 180)), R((165, 100, 225, 180))])) == 2
    assert len(merge_split_boxes([R((100, 100, 160, 180)), R((300, 100, 360, 180))])) == 2   # far apart
    # one squirrel sitting on another's head: together not tall and thin enough -> two
    assert len(merge_split_boxes([R((100, 100, 200, 180)), R((100, 182, 200, 262))])) == 2
    # two upright squirrels one above the other, both confident -> two
    assert len(merge_split_boxes([R((100, 100, 160, 180), 0.8), R((100, 182, 160, 262), 0.7)])) == 2
    # one squirrel above another, well separated -> two
    assert len(merge_split_boxes([R((100, 100, 160, 180)), R((100, 260, 160, 340))])) == 2
    # a red and a grey touching -> never joined
    assert len(merge_split_boxes([R((100, 100, 160, 180)), Detection(1, "grey", 0.7, (100, 182, 160, 260))])) == 2


def test_close_up_smear_is_flagged_but_small_or_sharp_boxes_are_not():
    """A hand or face right against the lens (big, smeared box) is flagged; a small blurry squirrel
    in shadow, or a big sharp one, is not."""
    import cv2
    from app.engine.scanner import mark_close_ups
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)          # detailed woodland stand-in
    frame[100:600, 0:500] = cv2.GaussianBlur(frame[100:600, 0:500], (0, 0), 25)   # smeared close-up
    frame[300:380, 900:980] = 60                                          # small, flat (shadowed squirrel)
    dets = [{"box": [0, 100, 500, 600], "conf": 0.8, "name": "red"},
            {"box": [900, 300, 980, 380], "conf": 0.8, "name": "red"},
            {"box": [600, 100, 1100, 600], "conf": 0.8, "name": "red"}]      # big but sharp
    mark_close_ups(frame, dets)
    assert [bool(d.get("blur")) for d in dets] == [True, False, False]


def test_track_verdict_one_frame_and_close_up_rules():
    from app.engine import scanner as sc
    from app.engine.tracker import Track

    class Det:
        names = {0: "red"}
        info = {"file": "x.onnx", "names": names, "imgsz": [960, 960], "date": ""}
        provider = "cpu"
        def detect(self, frame, conf=0.25): return []

    s = sc.Scanner(Det(), sc.ScanSettings(folder=".", out_dir="/tmp/_sv", level="balanced"), report=lambda e: None)
    pt = lambda c, **k: {"t": 0, "box": [0, 0, 10, 10], "conf": c, "name": "red", **k}
    assert s.track_verdict(Track(1, "red", [pt(0.62)])) == (False, "one frame only")   # a single unsure frame
    assert s.track_verdict(Track(1, "red", [pt(0.75)]))[0]                             # one very sure frame is enough
    assert s.track_verdict(Track(1, "red", [pt(0.50), pt(0.48)]))[0]                   # seen twice: normal bar
    blurry = Track(1, "red", [pt(0.86, blur=True), pt(0.79, blur=True), pt(0.62)])
    assert s.track_verdict(blurry) == (False, "too close to the lens")                # a hand against the lens
    assert s.track_verdict(Track(1, "red", [pt(0.40), pt(0.35)])) == (False, "")


def test_recording_time_read_from_inside_videos(tmp_path):
    """Trail cameras write the recording time into the file; the file's own date is the copy date."""
    import struct
    from datetime import datetime
    from app.engine.scanner import video_time
    secs = int((datetime(2026, 2, 18, 14, 35, 44) - datetime(1904, 1, 1)).total_seconds())
    mvhd_body = b"\x00\x00\x00\x00" + struct.pack(">II", secs, secs) + b"\x00" * 88
    mvhd = struct.pack(">I4s", 8 + len(mvhd_body), b"mvhd") + mvhd_body
    moov = struct.pack(">I4s", 8 + len(mvhd), b"moov") + mvhd
    ftyp = struct.pack(">I4s", 16, b"ftyp") + b"isom\x00\x00\x02\x00"
    mdat = struct.pack(">I4s", 8 + 5000, b"mdat") + b"\x00" * 5000
    mp4 = tmp_path / "clip.MP4"
    mp4.write_bytes(ftyp + mdat + moov)                     # moov after the video data, as cameras often do
    assert video_time(mp4) == (datetime(2026, 2, 18, 14, 35, 44), "camera")

    avi = tmp_path / "clip.AVI"                             # Jeilin chip: bytes after "CDVR"
    avi.write_bytes(b"RIFF\x00\x00\x00\x00AVI LIST" + b"\x00" * 40 + b"strd\xac\x00\x00\x00Jeilin  CDVR"
                    + bytes([26, 3, 9, 16, 43, 45]) + b"\x00" * 100)
    assert video_time(avi) == (datetime(2026, 3, 9, 16, 43, 45), "camera")

    plain = tmp_path / "x.mp4"
    plain.write_bytes(ftyp + mdat)                          # nothing inside: falls back to the file date
    assert video_time(plain)[1] == "file date"


def test_scan_summary_follows_review_answers():
    from app.report import report_html, scan_summary
    sight = lambda n, c, conf, review=None: {"id": n, "track": 1, "name": "red", "start": 0, "end": 1,
                                             "best_conf": c, "mean_conf": c, "confident": conf, "review": review}
    f = lambda name, dt, sights, night=False: {"name": name, "file": name, "kind": "video", "camera": "4T",
                                               "datetime": dt, "time_source": "camera", "duration": 5.0, "night": night,
                                               "status": "red" if sights else "empty", "sightings": sights,
                                               "counts": {"red": 1} if sights else {}, "scan_seconds": 4.0,
                                               "frames_checked": 40}
    res = {"target": "red", "camera": "4T", "folder": "x", "started": "2026-12-15T09:00:00",
           "finished": "2026-12-15T09:01:00", "status": "done", "settings": {"mode": "all", "level": "balanced"},
           "model": {"file": "m.onnx", "date": "2026-12-11"},
           "files": [f("a.mp4", "2026-02-21T06:32:49", [sight("a", 0.9, True)], night=True),
                     f("b.mp4", "2026-02-21T14:10:00", [sight("b", 0.4, False)]),
                     f("c.mp4", "2026-02-22T14:20:00", [sight("c", 0.4, False, "yes")]),
                     f("d.mp4", "2026-02-22T15:00:00", [sight("d", 0.9, True, "no")]),
                     f("e.mp4", "2026-02-22T16:00:00", [])]}
    s = scan_summary(res, {})
    assert (s["with_target"], s["check"], s["empty"]) == (2, 1, 2)
    assert s["sightings"] == {"Red squirrel": 2} and s["to_review"] == 1
    assert s["reviewed"] == {"yes": 1, "no": 1}
    assert s["by_hour"][6] == 1 and s["by_hour"][14] == 1 and (s["night_files"], s["day_files"]) == (1, 1)
    assert s["per_frame_ms"] == 100 and s["wall_seconds"] == 60
    page = report_html(res, {})
    assert "Squirrel Scanner report" in page and "a.mp4" in page and "e.mp4" not in page


def test_stuck_video_is_skipped_and_scan_carries_on(tmp_path, monkeypatch):
    """A video whose reader hangs doesn't stall the scan: the part already
    checked is kept (or the file is marked couldn't-read if nothing could be read), and the next file is
    still scanned."""
    import cv2, time as _t
    from app.engine import scanner as sc
    folder = tmp_path / "media"; folder.mkdir()
    for name in ("a_stuck.avi", "b_fine.avi", "c_dead.avi"):
        w = cv2.VideoWriter(str(folder / name), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
        for _ in range(20):
            w.write(np.zeros((48, 64, 3), np.uint8))
        w.release()
    real_cap = cv2.VideoCapture

    class HangingCap:
        def __init__(self, p, *a): self.c = real_cap(p, *a); self.p = str(p); self.i = 0
        def __getattr__(self, k): return getattr(self.c, k)
        def _maybe_hang(self):
            self.i += 1
            if ("a_stuck" in self.p and self.i == 5) or ("c_dead" in self.p and self.i == 1):
                _t.sleep(30)                                     # the decoder never comes back (in time)
        def grab(self): self._maybe_hang(); return self.c.grab()
        def read(self): self._maybe_hang(); return self.c.read()

    monkeypatch.setattr(cv2, "VideoCapture", HangingCap)
    monkeypatch.setattr(sc, "READ_TIMEOUT_S", 1.0)

    class Det:
        names = {0: "red"}
        info = {"file": "x.onnx", "names": names, "imgsz": [960, 960], "date": ""}
        provider = "cpu"
        def detect(self, frame, conf=0.25): return []

    t0 = _t.time()
    r = sc.Scanner(Det(), sc.ScanSettings(folder=str(folder), out_dir=str(tmp_path / "out"), mode="all"),
                   report=lambda e: None).run()
    by = {f["name"]: f for f in r["files"]}
    # stalls part-way: what was checked is kept, with a warning
    assert by["a_stuck.avi"]["status"] == "empty" and "could be read" in by["a_stuck.avi"]["warning"]
    assert by["c_dead.avi"]["status"] == "error" and "stopped responding" in by["c_dead.avi"]["error"]
    assert by["b_fine.avi"]["status"] == "empty"
    assert _t.time() - t0 < 20


def test_megadetector_zip_is_unpacked_with_its_labels(tmp_path):
    """MegaDetector comes from Microsoft as a zip (model.onnx, labels.txt, manifest.toml)."""
    import json, zipfile
    from app.engine.detector import unpack_model_zip
    z = tmp_path / "camera_trap__detector__MDV6-yolov10-c.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("MDV6-yolov10-c/model.onnx", b"not really a model")
        f.writestr("MDV6-yolov10-c/labels.txt", "0: animal\n1: person\n2: vehicle\n")
        f.writestr("MDV6-yolov10-c/manifest.toml", 'id = "MDV6-yolov10-c"\ninput_size = [640, 640]\n')
    out = unpack_model_zip(str(z), str(tmp_path / "models"))
    assert out.endswith("MDV6-yolov10-c.onnx")
    side = json.load(open(out[:-5] + ".json"))
    assert side["names"] == ["animal", "person", "vehicle"] and side["imgsz"] == [640, 640]


def test_other_animal_can_be_turned_into_a_squirrel(tmp_path, monkeypatch):
    """MegaDetector's 'animal' answered 'Yes, a red squirrel' becomes a red squirrel sighting and a
    training example of a squirrel the model missed; 'Yes, another animal' goes to its own folder."""
    import cv2, json
    from app import server
    img = np.full((100, 200, 3), 90, np.uint8)
    photo = tmp_path / "p.jpg"; cv2.imwrite(str(photo), img)
    out = tmp_path / "out"; out.mkdir()
    res = {"target": "red", "model": {"names": {"0": "red", "1": "grey"}}, "files": [
        {"kind": "photo", "file": str(photo), "name": "p.jpg", "camera": "c", "tracks": [], "counts": {"animal": 2},
         "status": "check", "sightings": [
             {"id": "c__p__a1", "name": "animal", "confident": False, "review": None, "box": [20, 10, 60, 50], "start": 0},
             {"id": "c__p__a2", "name": "animal", "confident": False, "review": None, "box": [100, 20, 140, 80], "start": 0}]}]}
    (out / "results.json").write_text(json.dumps(res))
    scan = {"id": "s1", "out_dir": str(out), "camera": "c", "started": "2026-12-15T10:00:00"}
    monkeypatch.setattr(server, "_scan", lambda sid: scan)
    c = server.app.test_client()
    r = c.post("/api/review/s1", json={"sighting": "c__p__a1", "verdict": "is_target"})
    assert r.status_code == 200 and r.json["final"] == "red"
    r = c.post("/api/review/s1", json={"sighting": "c__p__a2", "verdict": "yes"})
    saved = json.loads((out / "results.json").read_text())["files"][0]["sightings"]
    assert (saved[0]["name"], saved[0]["review"], saved[0]["was"]) == ("red", "yes", "animal")
    root = out / "Training examples"
    assert (root / "confirmed" / "c__p__a1.txt").read_text().startswith("0 ")       # labelled as a red squirrel
    assert (root / "other animals" / "c__p__a2.jpg").exists()
    # changing the answer puts it back to 'animal'
    c.post("/api/review/s1", json={"sighting": "c__p__a1", "verdict": "no"})
    saved = json.loads((out / "results.json").read_text())["files"][0]["sightings"]
    assert saved[0]["name"] == "animal" and not (root / "confirmed" / "c__p__a1.jpg").exists()
