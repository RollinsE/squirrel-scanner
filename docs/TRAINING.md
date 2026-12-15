# Training and command-line reference

Everything here can also be done from the Colab notebook, [`notebooks/train_colab.ipynb`](../notebooks/train_colab.ipynb), which is the easiest way to train. This page covers the same steps from the command line, and what each output means.

## Setup

```bash
git clone https://github.com/RollinsE/squirrel-scanner.git
cd squirrel-scanner
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-prod.txt
```

In Colab, `pip install -r requirements-colab.txt` adds only Ultralytics and Roboflow; Colab has the rest.

Set your Roboflow API key as an environment variable (`ROBOFLOW_API_KEY`), or in Colab's **Secrets** panel, where the notebook reads it. Never commit it.

## Quick start

The commands below use local folders. In Colab, use the notebook or the Colab paths shown in [Colab notes](#colab-notes).

### 1. Download and merge datasets

```bash
python main.py \
  --mode acquire_multi \
  --roboflow_datasets \
    rollins/redz_greyz_martenz-95g9v/21 \
    rollins/red-squirrels/1 \
  --download_dir "data/datasets" \
  --merged_dataset_dir "data/merged_dataset" \
  --target_classes red,grey,marten \
  --run_dir "runs/run_red"
```

Datasets you already have as YOLO-format folders can be merged in at the same time with `--raw_datasets folder1 folder2`. `acquire_multi` downloads each dataset version once (an already-downloaded version is reused) and builds the merged dataset. The merge also removes duplicate images and stops the same image appearing in both training and valid/test. See [Merge already-downloaded YOLO datasets](#merge-already-downloaded-yolo-datasets) below.

### 2. Train

```bash
python main.py \
  --mode train_det \
  --raw_dataset "data/merged_dataset" \
  --run_dir "runs/run_red" \
  --models yolo26n \
  --epochs 50
```

### 3. After an interruption, or to train for longer

Run **the same command** again. To train for longer, raise `--epochs` (it is the target *total*, not extra epochs):

```bash
python main.py --mode train_det --raw_dataset "data/merged_dataset" \
  --run_dir "runs/run_red" --models yolo26n --epochs 75
```

This continues from the last saved epoch whether the run was interrupted or had already finished. See [Resume and extend training](#resume-and-extend-training).

## Colab notes

Use [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb). It follows this layout:

```text
/content/datasets                                      # downloads and merged dataset (fast, temporary)
/content/drive/MyDrive/squirrel_scanner/experiments    # run folders: logs, checkpoints, weights (kept)
```

Keep datasets on `/content`: training reads thousands of small files, which is slow from Drive. After a disconnect the same dataset versions are downloaded again and give the same merged dataset. Keep run folders on Drive, because that is where the checkpoints that make resuming possible are saved.

Store your Roboflow key in Colab's **Secrets** panel as `ROBOFLOW_API_KEY`; the notebook reads it from there.

## Datasets

### Acquire one Roboflow dataset

Use this when training from a single Roboflow project.

```bash
python main.py \
  --mode acquire \
  --workspace "rollins" \
  --project "redz_greyz_martenz-95g9v" \
  --version 21 \
  --download_dir "data/datasets" \
  --rf_format "yolov11" \
  --run_base_dir "runs"
```

### Acquire multiple Roboflow datasets

Each dataset is passed as:

```text
workspace/project/version
```

Example:

```bash
python main.py \
  --mode acquire_multi \
  --roboflow_datasets \
    rollins/redz_greyz_martenz-95g9v/21 \
    rollins/red-squirrels/1 \
  --download_dir "data/datasets" \
  --merged_dataset_dir "data/merged_dataset" \
  --target_classes red,grey,marten \
  --rf_format "yolov11" \
  --run_base_dir "runs"
```

### Merge already-downloaded YOLO datasets

Use this when the datasets already exist locally and you want to combine them without downloading again.

```bash
python main.py \
  --mode merge_datasets \
  --raw_datasets \
    "data/datasets/DATASET_1_FOLDER" \
    "data/datasets/DATASET_2_FOLDER" \
  --merged_dataset_dir "data/merged_dataset" \
  --target_classes red,grey,marten \
  --drop_classes rat \
  --class_map "red squirrels=red,grey squirrels=grey,martens=marten"
```

- `--target_classes` is the final class list, in order (`0 = red`, `1 = grey`, `2 = marten`).
- `--drop_classes` removes classes you no longer want. Their boxes are deleted, but the images are kept as background images, so the model still learns that a rat is not a red squirrel.
- `--class_map` renames source class names (`red squirrels → red`). Common spellings are recognised automatically.
- Every source class must be kept, renamed or dropped. Anything else stops the merge with a clear message.

What the merge also does, and reports in `merge_report.json` (copied into the run folder):

- **Duplicates.** An image that appears twice (for example in both datasets) is copied once.
- **Train/test overlap.** If an image is in train *and* in valid/test, the training copy is removed. Otherwise the test score would be inflated.
- **Same photo, different file.** A training image that is the same photo as a valid/test image (for example exported by both datasets at different sizes) is found by comparing small thumbnails and the labels. With `--near_duplicates remove` it is taken out of training so test scores stay honest; `report` (the default) only counts it. Frames from the same camera with the animal in a different place are *not* duplicates: they are counted as "same scene" and always kept. Example pairs of both kinds are saved in `near_duplicate_examples/`.
- **Counts.** Images, background images (and their %) and boxes per class, for each split.
- **Reuse.** If the inputs and options have not changed, the existing merged dataset is reused instead of being rebuilt.

Inspect downloaded dataset class names with:

```bash
find data/datasets -maxdepth 3 -name data.yaml -print -exec cat {} \;
```

## Training

### Train one or more models

```bash
python main.py \
  --mode train_det \
  --raw_dataset "data/merged_dataset" \
  --run_dir "runs/run_red" \
  --models yolo26n,yolo26s \
  --model_batches yolo26n=16,yolo26s=8 \
  --epochs 50
```

Models are trained in order. Each is then evaluated once on the **test** split (or valid, if there is no test split), with results per class and a table of precision and recall at different confidence thresholds. The **champion** is the model with the best red-squirrel mAP50-95 (`--focus_class red`), because that is what the scanner looks for.

The champion is copied to `artifacts/model_export/<model>_<run name>.pt`, and also exported as ONNX (`.onnx`, the format the Squirrel Scanner app uses) and OpenVINO (`_openvino_model/` folder), which can run faster on laptops without a GPU (`--export_formats`, default `onnx,openvino`; `none` to skip). A failed export is logged but never fails training. Any `.pt` can be exported later without retraining: `yolo export model=<file>.pt format=onnx`.

### Augmentation

Ultralytics changes training images at random while it trains (differently every epoch); valid/test images are never changed. Adjust it with `--train_args`, e.g. `--train_args "hsv_v=0.5,flipud=0.1,scale=0.5"`. The Colab notebook lists every setting with its value in an `AUGMENT` block. Settings are fixed for a run: when you resume or extend, the original values are kept (a warning says so if you passed different ones).

Extra image effects (each a chance from 0 to 1, fixed for a run like the other settings):

- `--motion_blur` (notebook `MOTION_BLUR`): smears the image in one direction, as if the squirrel was moving. Helps with blurry trail-cam shots. Default 0 (off).
- `--grayscale` (`GRAYSCALE`): turns the image black and white, so the model learns shape (ear tufts, tail, build) and not only colour. Helps with night infrared footage. Default 0.01, Ultralytics' own value; try 0.05-0.1.
- `--noise` (`NOISE`): adds camera grain, as in dim footage. Default 0 (off); try 0.1-0.2.

Ultralytics' usual small blur and contrast effects are kept either way.

Photos that carry a rotation tag (common with phone pictures and some edited camera-trap stills) are saved already rotated in the merged dataset, matching how Roboflow shows them and how the boxes were drawn, so the boxes line up in any image viewer. The merge log reports how many were rotated.

Export Roboflow versions **without** Roboflow's own augmentation. It only saves extra fixed copies of training images, which makes every epoch longer without adding much, and flipped copies can hide train/test overlap from the near-duplicate check.

### What the model gets wrong

After training, the champion is checked image by image on the test split for the focus class (red): every red squirrel is **found**, **found but the boxes don't line up** (the model saw it, but its box and the label overlap less than the 50% the scoring needs, e.g. the label includes a long tail the model left out; saved in `poor_box/`), **missed** or **called another class**, and red boxes where there is no red squirrel are counted as **false alarms** (on another animal, or on background). Results are also split by how big the squirrel looks to the model (small < 32 px, medium < 96 px, large), which shows whether distant squirrels are the problem. Example pictures of each kind of mistake, with a zoomed-in panel, are saved in `artifacts/detectors/<model>/error_analysis/`, and the numbers in `error_analysis.json`. It uses the best-balanced confidence from the evaluation unless `--analysis_conf` is given. `eval_det` runs the same check for every model it compares.

### Evaluate and compare models

Score one or more models on exactly the same test images, for example last season's model against the new one:

```bash
python main.py \
  --mode eval_det \
  --raw_dataset "data/merged_dataset" \
  --weights models/older_model.pt runs/run_red/artifacts/model_export/yolo26n_run_red.pt \
  --run_dir "runs/run_red"
```

Results (per class, plus confidence tables) are written to `artifacts/evaluations/comparison.json`, with plots in a folder per model.

### Training options

```text
--epochs          Target TOTAL epochs (raise it later to extend)
--models          Comma-separated models or weight files, e.g. yolo26n,yolo26s
--imgsz           Training image size (default 640; try 960 for small/distant squirrels)
--batch           Batch size (default 16); --model_batches for per-model values
--optimizer       auto (default) lets Ultralytics choose; or SGD, AdamW, ...
--lr, --momentum  Only used when --optimizer is not auto (auto ignores them)
--weight_decay    Weight decay
--patience        Stop early after this many epochs without improvement
--cache           ram or disk: cache images to speed up epochs
--train_args      Any other Ultralytics setting, e.g. "hsv_v=0.6,hsv_s=0.8" (low light)
--motion_blur     Chance (0-1) of motion-blurring each training image; 0 = off (default)
--grayscale       Chance (0-1) of a black-and-white training image (default 0.01)
--noise           Chance (0-1) of adding camera grain; 0 = off (default)
--init_weights    Start a new run from existing weights, e.g. an earlier best.pt
--focus_class     Class that decides the champion (default red; "none" = overall mAP)
--export_formats  Extra formats for the champion (default onnx,openvino; none to skip)
--device          auto, cpu, 0, 0,1, ...
```

## Resume and extend training

Each model's progress lives in its run folder (`<run_dir>/artifacts/detectors/<model>/`). Running the same `train_det` command with the same `--run_dir` always continues from there:

| Situation | What happens |
|---|---|
| Nothing trained yet | Starts training |
| Interrupted (e.g. Colab disconnected) at epoch 23 of 50 | Resumes at epoch 24: same optimizer state, learning-rate schedule, best score and `results.csv` |
| Interrupted at epoch 23, and you now ask for 75 | Resumes at epoch 24 and carries on to 75 |
| Finished 50, and you now ask for 75 | Carries on from epoch 51 to 75 (a true continuation, not a restart) |
| Already reached the target | Skipped |
| Stopped early because it stopped improving | Skipped, unless you raise `--epochs` |

With several models, finished ones are skipped in seconds and the interrupted one resumes.

`--resume` without `--run_dir` picks the latest run under `--run_base_dir`. To use earlier weights in a **new** run instead (for example a different dataset), use `--init_weights path/to/best.pt`.

Notes:

- When extending, the learning rate carries on smoothly from where it was and still ends at the same final value; mosaic stays off if it had already been switched off. (Ultralytics on its own would recalculate the schedule for the new total, making the rate jump back up and undoing the fine-tuning.)
- Extending a run that has already *finished* continues at its final, low learning rate, so it acts as extra fine-tuning and gains are usually small. If you think you may want more epochs, set a higher `EPOCHS` from the start and let early stopping decide.
- The image size of an existing run is kept, even if you pass a different `--imgsz`.
- If the training data has changed since the run started, a warning is logged. Start a new run if the change was not intended.

To check resuming and extending on your own machine or Colab (takes a couple of minutes):

```bash
python scripts/smoke_test_resume.py
```

It interrupts a tiny training run on purpose, then resumes it and extends it, and prints `PASS` if everything carried on correctly.

## Scanning videos from the command line

The app is the easiest way to scan footage. For batch jobs, `scan_det` scans a folder of videos using the champion detector recorded during a training run.

```bash
python main.py \
  --mode scan_det \
  --detector_run_dir "runs/run_YYYYMMDD_HHMMSS" \
  --video_dir "videos" \
  --target_class red \
  --conf 0.25 \
  --scan_imgsz 960 \
  --frame_skip 1 \
  --run_base_dir "runs"
```

`--detector_run_dir` should point to the training run folder containing:

```text
artifacts/champion_detector.json
```

The current scanner is video-focused. Supported video extensions include common formats such as `.mp4`, `.mov`, `.avi`, `.mkv`, `.m4v`, and `.wmv`.

### Suggested settings for small, distant, or blurry squirrels

```text
--conf 0.20 to 0.25
--scan_imgsz 960
--frame_skip 1
```

Lower confidence can catch more animals, but may also increase false positives. A larger image size can help with small or distant animals, but uses more compute.

### Quick image prediction with Ultralytics

For folders of still images, use Ultralytics prediction directly:

```bash
yolo predict \
  model="runs/run_YYYYMMDD_HHMMSS/artifacts/detectors/yolo26n/train/weights/best.pt" \
  source="data/merged_dataset/test/images" \
  imgsz=960 \
  conf=0.25 \
  save=True
```

## Outputs

Each run has its own folder (named with `--run_dir`, or timestamped under `--run_base_dir`):

```text
runs/
└── run_red/
    ├── artifacts/
    │   ├── champion_detector.json        # chosen model, its scores and weights path
    │   ├── dataset_merge_report.json     # counts, duplicates, train/test overlap
    │   ├── model_export/
    │   │   ├── yolo26n_run_red.pt        # champion
    │   │   ├── yolo26n_run_red.onnx      # for the app
    │   │   └── yolo26n_run_red_openvino_model/
    │   └── detectors/
    │       └── yolo26n/
    │           ├── detector_status.json  # target/completed epochs, resume history
    │           ├── final_eval.json       # per-class scores and confidence tables on test
    │           ├── final_eval_test/      # confusion matrix, PR curves for the test split
    │           └── train/
    │               ├── results.csv, results.png
    │               └── weights/
    │                   ├── best.pt
    │                   ├── last.pt
    │                   └── resume_last.pt   # keeps resume/extend possible after finishing
    ├── logs/
    │   └── run.log
    └── metrics/
        └── detectors_summary.json
```

For this project, the most important validation checks are:

```text
red squirrel recall on the test split (missed squirrels)
background → red false positives (e.g. rats, birds, empty frames)
small, blurred or night-time red squirrel misses
```
## Troubleshooting

### `invalid choice: 'infer'`

The scanning mode is:

```bash
--mode scan_det
```

There is no `--mode infer` command in this CLI.

### `--video_dir is not a directory`

Create the folder or point `--video_dir` to an existing video folder:

```bash
mkdir -p videos
```

Then place videos in that folder before running `scan_det`.

### `champion_detector.json not found`

Point `--detector_run_dir` to the full training run directory, not directly to the model weights.

Correct:

```text
runs/run_YYYYMMDD_HHMMSS
```

Incorrect:

```text
runs/run_YYYYMMDD_HHMMSS/artifacts/detectors/yolo26n/train/weights/best.pt
```

### Model misses small or blurry squirrels

Try:

```text
--conf 0.20
--scan_imgsz 960
--frame_skip 1
```

Also add the missed examples to the next Roboflow dataset version as hard examples.

### Rats are still detected as red squirrels

Add more rat examples, especially:

```text
small rats
blurred rats
rats in squirrel-like poses
rats in similar backgrounds
night or low-light rats
```

Rat photos do not need their own class: label them in Roboflow as usual and merge with `--drop_classes rat`, which keeps them as background images. Then retrain and inspect the normalized confusion matrix in `artifacts/detectors/<model>/final_eval_test/`.
