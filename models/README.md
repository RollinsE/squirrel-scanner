Put the exported model here before building the desktop app or the web version: the `.onnx`
file from `artifacts/model_export` in your training run.

Every `.onnx` file in this folder is built into the app. A MegaDetector `.zip` (as Microsoft
publishes it) can go here too and is unpacked automatically. Without a model, the app asks for one
in Settings. Model files are not committed to git.
