"""Make the browser version ready to put online: creates web_upload/.

    py -3.12 deploy/make_web.py

Put your .onnx model in models/ first. The browser version uses the app's own screens
(app/static) with web/local.js in place of the app's server, so the model runs in each
visitor's browser and their files are never uploaded. The folder it makes is a plain static
website: upload it to a Hugging Face Space (SDK: Static, free) or any static host.
"""
import json
import re
import shutil
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
static, web, out = root / "app" / "static", root / "web", root / "web_upload"
ORT = '<script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.webgpu.min.js"></script>'



def model_meta(path: Path) -> dict:
    """Metadata from an Ultralytics ONNX file (read by hand, no extra packages)."""
    b, p, meta = path.read_bytes(), 0, {}

    def varint():
        nonlocal p
        x = s = 0
        while True:
            c = b[p]; p += 1; x |= (c & 0x7F) << s; s += 7
            if not c & 0x80:
                return x
    try:
        while p < len(b):
            key = varint(); field, wire = key >> 3, key & 7
            if wire == 0: varint(); continue
            if wire == 1: p += 8; continue
            if wire == 5: p += 4; continue
            if wire != 2: break
            n = varint(); end = p + n
            if field == 14:                                   # metadata_props
                k = v = ""
                while p < end:
                    kk = varint(); ln = varint()
                    if kk >> 3 == 1: k = b[p:p + ln].decode("utf-8", "ignore")
                    elif kk >> 3 == 2: v = b[p:p + ln].decode("utf-8", "ignore")
                    p += ln
                meta[k] = v
            p = end
    except IndexError:
        pass
    return meta


def class_names(path: Path) -> list:
    return re.findall(r"\d+\s*:\s*['\"]([^'\"]+)['\"]", model_meta(path).get("names", ""))


# The squirrel model: one whose classes include "red" (MegaDetector, however its file is named,
# only knows animal / person / vehicle and is left out).
candidates = sorted((root / "models").glob("*.onnx"))
models = [m for m in candidates if "red" in class_names(m)]
if not models:
    models = [m for m in candidates if not set(class_names(m)) <= {"animal", "person", "vehicle"}
              and "megadetector" not in m.name.lower() and "mdv" not in m.name.lower()]
if not models:
    sys.exit("No squirrel model in the models folder. Copy your exported .onnx model there first.")
if len(models) > 1:
    # the newest model, by the date it was made (or the file's date if it doesn't say)
    models.sort(key=lambda m: (model_meta(m).get("date", ""), m.stat().st_mtime), reverse=True)
    print("Squirrel models in models/: " + ", ".join(m.name for m in models))
    print(f"Using the newest, {models[0].name}. To use another, keep only that one in models/.")

if out.exists():
    shutil.rmtree(out)
out.mkdir()
for name in ("app.css", "app.js", "logo.png"):
    shutil.copy2(static / name, out / name)
for name in ("scanner.js", "local.js"):
    shutil.copy2(web / name, out / name)
shutil.copy2(models[0], out / "model.onnx")


def engine_checks(model: Path) -> list:
    """Pictures with the scores the model gives them here. The page runs the model on the same
    pictures when it loads; if the graphics card gets different answers it falls back to the CPU."""
    try:
        import cv2, onnxruntime  # noqa: F401
    except ImportError:
        sys.exit("This needs OpenCV and ONNX Runtime. Run it with the app's build environment:\n"
                 "    .venv-app\\Scripts\\python deploy\\make_web.py\n"
                 "or install them:  py -3.12 -m pip install opencv-python-headless onnxruntime")
    sys.path.insert(0, str(root))
    from app.engine.detector import OnnxDetector, letterbox
    det, checks = OnnxDetector(str(model)), []
    for i, src in enumerate(sorted((web / "check").glob("*.jpg"))):
        img = letterbox(cv2.imread(str(src)), det.size)[0]          # already model-sized, so the page needn't resize
        cv2.imwrite(str(out / f"check{i}.png"), img)
        scores = {}
        for d in det.detect(img, conf=0.05):
            scores[d.name] = round(max(scores.get(d.name, 0), d.conf), 4)
        checks.append({"image": f"check{i}.png", "scores": scores})
    return checks


info = {"file": models[0].name}                                    # its real name, for display
if (web / "check").is_dir():
    info["checks"] = engine_checks(models[0])
(out / "model.json").write_text(json.dumps(info), encoding="utf-8")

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
