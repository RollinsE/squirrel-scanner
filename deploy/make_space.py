"""Make a folder ready to upload to a Hugging Face Docker Space (the full app on a server; Docker
Spaces need a paid Hugging Face plan; see make_web.py for the free browser version).

    python deploy/make_space.py            -> creates space_upload/

Put your .onnx model in models/ first (and, optionally, the MegaDetector .zip).
Then, on huggingface.co: New Space -> Docker (blank) -> Files -> Add file ->
Upload files, and drag in everything inside space_upload/.
"""
import shutil
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
out = root / "space_upload"
models = sorted((root / "models").glob("*.onnx"))
zips = sorted((root / "models").glob("*.zip"))          # MegaDetector, as Microsoft publishes it
if not models:
    sys.exit("No .onnx model in the models folder. Copy your exported model there first.")
squirrel_models = [m for m in models if "megadetector" not in m.name.lower() and "mdv" not in m.name.lower()]
if len(squirrel_models) > 1:
    print("Note: more than one squirrel model in models/: " + ", ".join(m.name for m in squirrel_models))
    print("      The online version uses the first one. Keep only the one you want, then run this again.")
if out.exists():
    shutil.rmtree(out)
out.mkdir()
for name in ("Dockerfile", "README.md"):
    shutil.copy2(root / "deploy" / "huggingface" / name, out / name)
shutil.copy2(root / "requirements-app.txt", out / "requirements-app.txt")
shutil.copytree(root / "app", out / "app", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "launcher.py"))
(out / "models").mkdir()
for m in models:
    shutil.copy2(m, out / "models" / m.name)
    side = m.with_suffix(".json")
    if side.exists():
        shutil.copy2(side, out / "models" / side.name)
for z in zips:
    shutil.copy2(z, out / "models" / z.name)
size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
print(f"Ready: {out}  ({size:.1f} MB, models: {', '.join(m.name for m in models + zips)})")
print("Upload everything inside that folder to your Space (Files -> Add file -> Upload files).")
