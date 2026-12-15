"""End-to-end check that training resumes after a disconnect and can be extended.

Runs on a tiny synthetic dataset in a couple of minutes (much faster on a GPU):

  1. train to 3 epochs, but "disconnect" right after epoch 2 is saved
  2. run again with the same target   -> must resume and finish epoch 3
  3. run again with --epochs 5        -> must extend the finished run to 5
  4. run again with --epochs 5        -> must do nothing

Usage (Colab or any machine with the requirements installed):
    python scripts/smoke_test_resume.py [--model yolo26n] [--device auto]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("WANDB_DISABLED", "true")


class SimulatedDisconnect(RuntimeError):
    pass


def make_dataset(root: Path, n_train: int = 16, n_val: int = 6) -> Path:
    from PIL import Image, ImageDraw

    rng = random.Random(0)
    for split, n in (("train", n_train), ("valid", n_val)):
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        for i in range(n):
            im = Image.new("RGB", (320, 320), (rng.randint(0, 80),) * 3)
            draw = ImageDraw.Draw(im)
            w, h = rng.randint(40, 120), rng.randint(40, 120)
            x, y = rng.randint(0, 320 - w), rng.randint(0, 320 - h)
            draw.rectangle([x, y, x + w, y + h], fill=(200, 60, 30))
            im.save(root / split / "images" / f"{i}.jpg")
            (root / split / "labels" / f"{i}.txt").write_text(
                f"0 {(x + w / 2) / 320:.4f} {(y + h / 2) / 320:.4f} {w / 320:.4f} {h / 320:.4f}\n")
    (root / "data.yaml").write_text(
        f"path: {root}\ntrain: train/images\nval: valid/images\nnc: 1\nnames: [red]\n")
    return root


def epochs_in_results(run_dir: Path, tag: str) -> list:
    import csv

    p = run_dir / "artifacts" / "detectors" / tag / "train" / "results.csv"
    with p.open() as f:
        return [int(float(r["epoch"])) for r in csv.DictReader((line.replace(" ", "") for line in f))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26n")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--keep", action="store_true", help="Keep the temporary folder for inspection")
    args = ap.parse_args()

    import torch

    import src.train_det_ultra as tdu
    from src.logger import setup_logger
    from src.train_det import train_detectors

    device = ("0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    work = Path(tempfile.mkdtemp(prefix="squirrel_smoke_"))
    data = make_dataset(work / "data")
    run_dir = work / "run_smoke"
    LOG = setup_logger("smoke", str(run_dir))
    tag = args.model.replace(".pt", "")

    def train(epochs: int):
        return train_detectors(raw_dataset=str(data), run_dir=str(run_dir), epochs=epochs, imgsz=320,
                               ultra_device=device, LOG=LOG, models=[args.model], default_batch=8,
                               num_workers=0, focus_class="red")

    # 1. Disconnect after epoch 2 has been saved.
    original = tdu._epoch_log_callback

    def disconnecting(LOG_, tag_, target):
        inner = original(LOG_, tag_, target)

        def cb(trainer):
            inner(trainer)
            if int(trainer.epoch) == 1:
                raise SimulatedDisconnect("simulated Colab disconnect")
        return cb

    tdu._epoch_log_callback = disconnecting
    try:
        train(3)
        raise AssertionError("expected the simulated disconnect")
    except SimulatedDisconnect:
        pass
    finally:
        tdu._epoch_log_callback = original
    assert epochs_in_results(run_dir, tag) == [1, 2], epochs_in_results(run_dir, tag)
    print("step 1 ok: interrupted after epoch 2")

    # 2. Resume with the same target.
    res = train(3)["results"][0]
    assert res["action"] == "resume", res["action"]
    assert epochs_in_results(run_dir, tag) == [1, 2, 3], epochs_in_results(run_dir, tag)
    print("step 2 ok: resumed and finished epoch 3")

    # 3. Extend the finished run.
    res = train(5)["results"][0]
    assert res["action"] == "resume", res["action"]
    assert epochs_in_results(run_dir, tag) == [1, 2, 3, 4, 5], epochs_in_results(run_dir, tag)
    print("step 3 ok: extended from 3 to 5 epochs")

    # 4. Nothing left to do.
    res = train(5)["results"][0]
    assert res["action"] == "done", res["action"]
    status = json.loads((run_dir / "artifacts" / "detectors" / tag / "detector_status.json").read_text())
    assert status["completed_epochs"] == 5
    print("step 4 ok: target already reached, nothing retrained")

    print(f"\nPASS - resume and extend work. Files in {work}" if args.keep else "\nPASS - resume and extend work.")
    if not args.keep:
        import shutil

        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
