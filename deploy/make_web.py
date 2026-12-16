"""Make the browser version ready to put online: creates web_upload/.

    py -3.12 deploy/make_web.py

Put your .onnx model in models/ first. The browser version uses the app's own screens
(app/static) with web/local.js in place of the app's server, so the model runs in each
visitor's browser and their files are never uploaded. The folder it makes is a plain static
website: upload it to a Hugging Face Space (SDK: Static, free) or any static host.
"""
import json
import shutil
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
static, web, out = root / "app" / "static", root / "web", root / "web_upload"
ORT = '<script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.webgpu.min.js"></script>'

models = [m for m in sorted((root / "models").glob("*.onnx"))
          if "megadetector" not in m.name.lower() and "mdv" not in m.name.lower()]
if not models:
    sys.exit("No .onnx model in the models folder. Copy your exported model there first.")
if len(models) > 1:
    print("More than one model in models/: " + ", ".join(m.name for m in models))
    print("Using " + models[0].name + ". Keep only the one you want, then run this again.")

if out.exists():
    shutil.rmtree(out)
out.mkdir()
for name in ("app.css", "app.js", "logo.png"):
    shutil.copy2(static / name, out / name)
for name in ("scanner.js", "local.js"):
    shutil.copy2(web / name, out / name)
shutil.copy2(models[0], out / "model.onnx")
(out / "model.json").write_text(json.dumps({"file": models[0].name}), encoding="utf-8")   # its real name, for display

page = (static / "index.html").read_text(encoding="utf-8")
page = page.replace('<script src="/static/app.js"></script>', '<script type="module" src="local.js"></script>')
page = page.replace("</head>", f"{ORT}\n</head>")
page = page.replace('href="/static/', 'href="').replace('src="/static/', 'src="')
page = page.replace('data-view="settings">Settings</a>', 'data-view="settings">About</a>')
(out / "index.html").write_text(page, encoding="utf-8")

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
