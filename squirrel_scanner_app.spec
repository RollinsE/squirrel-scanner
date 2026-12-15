# PyInstaller recipe for SquirrelScanner.exe. Build with build_app_exe.bat.
# Any .onnx files in the models\ folder are bundled, so the app works straight away.
# A model .zip there (MegaDetector as Microsoft publishes it) is unpacked and bundled too.
import glob
import os
import sys

import cv2
from PyInstaller.utils.hooks import collect_dynamic_libs, collect_data_files

datas = [("app/static", "app/static")]
datas += [(m, "models") for m in glob.glob("models/*.onnx") + glob.glob("models/*.json")]
sys.path.insert(0, os.getcwd())
from app.engine.detector import unpack_model_zip  # noqa: E402
for z in glob.glob("models/*.zip"):
    onnx = unpack_model_zip(z, os.path.join("build", "unpacked_models"))
    datas += [(onnx, "models"), (onnx[:-5] + ".json", "models")]
    print("Bundling model from zip:", z)
datas += collect_data_files("webview")
binaries = collect_dynamic_libs("onnxruntime")
# OpenCV's FFmpeg video reader (opencv_videoio_ffmpeg*.dll). Without it, Windows falls back to a much
# slower reader that can hang on some camera-trap videos.
binaries += collect_dynamic_libs("cv2")
binaries += [(f, "cv2") for f in glob.glob(os.path.join(os.path.dirname(cv2.__file__), "opencv_videoio_ffmpeg*"))]

a = Analysis(
    ["app/launcher.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=["app.server", "app.report", "app.engine.detector", "app.engine.scanner", "app.engine.tracker",
                   "waitress", "webview", "webview.platforms.edgechromium", "clr"],
    excludes=["torch", "torchvision", "ultralytics", "matplotlib", "pandas", "scipy", "tensorflow", "PyQt5", "PySide6"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="SquirrelScanner", icon="squirrel.ico",
          console=False, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="SquirrelScanner", upx=False)
