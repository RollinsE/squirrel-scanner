"""Make the browser version ready to put online: creates web_upload/.

    py -3.12 deploy/make_web.py

Put your .onnx model in models/ first. The folder it makes is a plain static website: upload it to
a Hugging Face Space (SDK: Static, free) or any static host such as GitHub Pages. The model runs in
each visitor's browser, so their files are never uploaded.
"""
import shutil
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
out = root / "web_upload"
models = [m for m in sorted((root / "models").glob("*.onnx"))
          if "megadetector" not in m.name.lower() and "mdv" not in m.name.lower()]
if not models:
    sys.exit("No .onnx model in the models folder. Copy your exported model there first.")
if len(models) > 1:
    print("More than one model in models/: " + ", ".join(m.name for m in models))
    print("Using " + models[0].name + ". Keep only the one you want, then run this again.")
if out.exists():
    shutil.rmtree(out)
shutil.copytree(root / "web", out)
shutil.copy2(models[0], out / "model.onnx")
(out / "README.md").write_text("""---
title: Squirrel Scanner
emoji: 🐿️
colorFrom: red
colorTo: green
sdk: static
app_file: index.html
license: agpl-3.0
short_description: Find red squirrels in camera-trap videos and photos
---

Finds red squirrels in camera-trap videos and photos. The model runs in your browser, so your
files are never uploaded.

Source: https://github.com/RollinsE/squirrel-scanner
""", encoding="utf-8")
size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
print(f"Ready: {out}  ({size:.1f} MB, model: {models[0].name})")
print("Upload everything inside that folder to a Static Space (Files -> Add file -> Upload files).")
