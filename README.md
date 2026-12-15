# Squirrel Scanner

[![Licence: AGPL-3.0](https://img.shields.io/badge/licence-AGPL--3.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

Squirrel Scanner finds red squirrels in camera-trap footage. It was built for red squirrel monitoring on Brownsea Island, where checking thousands of trail-camera clips by hand takes up a lot of staff time.

Point it at a folder of videos or photos and it tells you which ones have squirrels in them, shows each sighting with a box that follows the animal, and asks you to check the ones it isn't sure about. Results can be sorted into folders, saved as a printable report, or exported for ArcGIS.

The project has two parts:

- **The app**, for anyone who needs to scan footage. It runs on a Windows laptop or in a web browser.
- **The training pipeline**, for building and improving the model that finds the squirrels.

## The app

What it does:

- **Three scan types**: a quick check that stops at the first squirrel, a full scan that finds every sighting, and a tracking scan for playback with boxes following each animal.
- **Review queue**: a quick yes or no for anything the model wasn't sure about. Answers correct the results and are saved as labelled examples for training the next model.
- **Report**: totals, sightings by camera, time of day and date, and a record for every detection with its snapshot. Prints to PDF.
- **Exports**: CSV and GeoJSON with camera coordinates, ready for ArcGIS.
- **Sorting**: copies files into "Red squirrel", "Needs a look" and "Empty" folders. Originals are never moved.
- **Other wildlife (optional)**: with [MegaDetector](https://github.com/microsoft/MegaDetector) added, it also reports other animals and can blur people in saved images.

Dates and times are read from inside the video files where the camera records them, so they stay correct after footage is copied or synced.

### Running it

The desktop app is installed from a single `SquirrelScanner-Setup.exe` and needs no admin rights. It scans folders where they are, on the laptop or on a synced SharePoint or OneDrive folder.

The online version runs as a Hugging Face Space: people upload clips in a browser, and each browser only sees its own results.

To run it from the code:

```bash
pip install -r requirements-app.txt
python -m app.launcher          # desktop window
python -m app.server --web      # online version, at http://127.0.0.1:8765
```

Building the installer, putting the online version up and using the app are covered in **[docs/APP_GUIDE.md](docs/APP_GUIDE.md)**. In short, put your exported model in `models/` and run `build_app_exe.bat` on Windows.

The app runs models in ONNX format with ONNX Runtime, so it doesn't need PyTorch or a graphics card.

## Training a model

The easiest route is the Colab notebook, **[notebooks/train_colab.ipynb](notebooks/train_colab.ipynb)**. Fill in the settings cell and choose *Run all*. Run folders are kept on Google Drive, so after a disconnect, *Run all* picks up from the last saved epoch.

The pipeline:

1. downloads one or more Roboflow datasets and merges them into one class list, removing duplicate images and any overlap between training and test images;
2. trains one or more [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) models, and can resume or extend a run without disturbing the learning-rate schedule;
3. evaluates each model on the test split, picks the best one for red squirrels, and shows what it gets wrong: missed squirrels, poor boxes and false alarms, split by squirrel size;
4. exports the best model to ONNX for the app.

The same steps from the command line, with all the options, are in **[docs/TRAINING.md](docs/TRAINING.md)**.

The training data lives on Roboflow and is not stored here:

- [`rollins/redz_greyz_martenz-95g9v`](https://universe.roboflow.com/wildlife-yef4f/redz_greyz_martenz)
- `rollins/red-squirrels`

Check each dataset's licence before reusing it.

## Repository layout

```text
app/                    The app: scanning engine, local web server, interface
src/                    Training pipeline: datasets, training, evaluation
notebooks/              Colab training notebook
main.py                 Command-line entry point for the pipeline
models/                 Put model files here before building (not committed)
deploy/                 Hugging Face Space setup
installer/              Windows installer recipe (Inno Setup)
build_app_exe.bat       Builds the Windows app and installer
squirrel_scanner_app.spec
docs/                   App guide, training reference, model and data cards
tests/                  Tests
```

## Tests

```bash
pip install -r requirements-app.txt pytest
pytest
```

The tests cover the scanning engine, review and export logic, dataset merging and training configuration. They don't need a GPU, a trained model or any private data.

## Data and privacy

Datasets, footage, trained weights and API keys are kept out of the repository (see `.gitignore`). Don't publish camera footage that shows people without their permission. The app can blur people in saved images when MegaDetector is available.

Results from the model should be checked by a person before they are used for monitoring decisions. See [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Licence

Squirrel Scanner is released under the [GNU Affero General Public License v3.0](LICENSE). It builds on Ultralytics YOLO and MegaDetector v6, which are also AGPL-3.0. You can use, change and share it, as long as anything you distribute or run as a service is shared under the same licence.
