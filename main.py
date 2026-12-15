import argparse
import os
import sys

os.environ["WANDB_DISABLED"] = "true"
sys.modules["wandb"] = None

import torch

_original_torch_load = torch.load


def _patched_torch_load(*args, **kwargs):
    if "weights_only" not in kwargs:
        kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)

torch.load = _patched_torch_load
if hasattr(torch.serialization, "load"):
    torch.serialization.load = _patched_torch_load

from src.experiment import create_run_dir, find_latest_run_dir
from src.logger import setup_logger, log_stage, component_stage
from src.acquisition import acquire_dataset_from_roboflow
from src.dataset_merge import merge_yolo_detection_datasets, parse_class_map, parse_csv_list
from src.preprocess import convert_yolo_detection_to_imagefolder
from src.train_det import evaluate_models, parse_model_batches, parse_model_list, parse_train_args, train_detectors
from src.scan_det_any import scan_videos_with_champion_detector


def parse_args():
    p = argparse.ArgumentParser("Squirrel Scanner Pipeline")

    p.add_argument("--mode", required=True, choices=["acquire", "acquire_multi", "merge_datasets", "train_det", "eval_det", "scan_det"])
    p.add_argument("--log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    p.add_argument(
        "--run_base_dir",
        default="runs",
        help="Base folder for timestamped runs, logs, artifacts, metrics, plots, and scan outputs.",
    )
    p.add_argument(
        "--run_dir",
        default=None,
        help="Use a specific existing run directory, e.g. runs/run_YYYYMMDD_HHMMSS.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Use the latest run under --run_base_dir. (With --run_dir, training always resumes or "
            "extends whatever that folder already holds, so --resume is not needed.)"
        ),
    )

    p.add_argument("--workspace", default=None)
    p.add_argument("--project", default=None)
    p.add_argument("--version", type=int, default=None)
    p.add_argument("--rf_format", default="yolov8")
    p.add_argument("--download_dir", default=None)
    p.add_argument(
        "--roboflow_datasets",
        nargs="*",
        default=None,
        help=(
            "For acquire_multi: one or more Roboflow dataset specs in "
            "workspace/project/version or workspace:project:version format."
        ),
    )

    p.add_argument("--raw_dataset", default=None)
    p.add_argument(
        "--raw_datasets",
        nargs="*",
        default=None,
        help="One or more existing YOLO dataset roots to merge/train from.",
    )
    p.add_argument(
        "--merged_dataset_dir",
        default=None,
        help=(
            "Output folder for the merged YOLO dataset. Defaults to a 'merged_dataset' folder next to "
            "the first input dataset (keep it on fast local disk, not Google Drive)."
        ),
    )
    p.add_argument(
        "--target_classes",
        default=None,
        help="Comma-separated classes to keep, in order, e.g. red,grey,marten.",
    )
    p.add_argument(
        "--drop_classes",
        default=None,
        help="Comma-separated classes to remove, e.g. rat. Their images are kept as background images.",
    )
    p.add_argument(
        "--class_map",
        default=None,
        help="Optional class aliases for merging, e.g. 'red squirrels=red,grey squirrels=grey'.",
    )
    p.add_argument(
        "--near_duplicates",
        default="report",
        choices=["report", "remove", "off"],
        help=(
            "Training images nearly identical to a valid/test image: report them, remove them from "
            "training (keeps test scores honest), or skip the check."
        ),
    )
    p.add_argument("--skip_near_duplicate_check", action="store_true", help=argparse.SUPPRESS)

    p.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Target TOTAL epochs. Re-run with a higher number to extend a run, even after it finished.",
    )
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument(
        "--models",
        default="yolo26n",
        help="Comma-separated Ultralytics models to train in order, e.g. yolo26n or yolo26n,yolo26s.",
    )
    p.add_argument("--batch", type=int, default=16, help="Batch size for models without a specific setting.")
    p.add_argument("--batch_yolo11", type=int, default=None)
    p.add_argument("--batch_yolo26", type=int, default=None)
    p.add_argument("--batch_rtdetr", type=int, default=None)
    p.add_argument("--model_batches", default=None, help="Per-model batches, e.g. yolo26n=16,yolo26s=8.")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument(
        "--optimizer",
        default="auto",
        help="auto (Ultralytics picks optimizer and learning rate), SGD, AdamW, ...",
    )
    p.add_argument("--lr", type=float, default=None, help="Initial learning rate. Only used when --optimizer is not auto.")
    p.add_argument("--momentum", type=float, default=None, help="Only used when --optimizer is not auto.")
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--patience", type=int, default=None, help="Stop early after this many epochs without improvement.")
    p.add_argument("--cache", default=None, choices=["ram", "disk"], help="Cache images to speed up epochs.")
    p.add_argument("--motion_blur", type=float, default=0.0,
                   help="Chance (0-1) of adding directional motion blur to each training image; 0 = off.")
    p.add_argument("--grayscale", type=float, default=0.01,
                   help="Chance (0-1) of turning each training image black and white (Ultralytics default 0.01).")
    p.add_argument("--noise", type=float, default=0.0,
                   help="Chance (0-1) of adding camera grain to each training image; 0 = off.")
    p.add_argument("--init_weights", default=None, help="Start a NEW run from these weights (e.g. an earlier best.pt).")
    p.add_argument(
        "--train_args",
        default=None,
        help="Extra Ultralytics training settings, e.g. 'hsv_v=0.6,hsv_s=0.8,degrees=5'.",
    )
    p.add_argument(
        "--focus_class",
        default="red",
        help="Class used to pick the champion model (its mAP50-95). Use 'none' for overall mAP.",
    )
    p.add_argument(
        "--export_formats",
        default="onnx,openvino",
        help="Also save the champion in these formats for faster inference ('none' to skip).",
    )
    p.add_argument(
        "--analysis_conf",
        type=float,
        default=None,
        help="Confidence for the mistakes report (default: the best-balanced setting found in evaluation).",
    )
    p.add_argument(
        "--weights",
        nargs="*",
        default=None,
        help="eval_det: one or more .pt models to evaluate on the same dataset, e.g. an old and a new model.",
    )
    p.add_argument("--device", default="auto", help="auto | cpu | 0 | 0,1,...")
    p.add_argument("--eval_every", type=int, default=None, help=argparse.SUPPRESS)

    p.add_argument("--detector_run_dir", default=None)
    p.add_argument("--video_dir", default=None)
    p.add_argument("--target_class", default="red")
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--frame_skip", type=int, default=30)
    p.add_argument("--save_every_hit", action="store_true")
    p.add_argument("--scan_imgsz", type=int, default=640)
    p.add_argument("--rescue_on_negative", action="store_true")
    p.add_argument("--rescue_conf", type=float, default=None)
    p.add_argument("--rescue_frame_skip", type=int, default=None)
    p.add_argument("--rescue_imgsz", type=int, default=None)
    p.add_argument("--min_box_area_ratio", type=float, default=0.0)
    p.add_argument("--max_box_area_ratio", type=float, default=1.0)
    p.add_argument("--max_box_aspect_ratio", type=float, default=10.0)

    return p.parse_args()


def resolve_device(device_arg: str, LOG) -> str:
    d = (device_arg or "auto").strip().lower()
    cuda_available = torch.cuda.is_available()

    if d == "auto":
        resolved = "0" if cuda_available else "cpu"
        log_stage(LOG, "INFO", "Pipeline", action="resolve_device", requested=device_arg, ultra_device=resolved)
        return resolved

    if d == "cpu":
        log_stage(LOG, "INFO", "Pipeline", action="resolve_device", requested=device_arg, ultra_device="cpu")
        return "cpu"

    if d in ("cuda", "cuda:0"):
        if not cuda_available:
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        log_stage(LOG, "INFO", "Pipeline", action="resolve_device", requested=device_arg, ultra_device="0")
        return "0"

    if all(part.strip().isdigit() for part in d.split(",")):
        if not cuda_available:
            raise RuntimeError("CUDA indices requested but torch.cuda.is_available() is False.")
        log_stage(LOG, "INFO", "Pipeline", action="resolve_device", requested=device_arg, ultra_device=d)
        return d

    raise ValueError(f"Invalid --device '{device_arg}'. Use auto, cpu, 0, or 0,1,...")


def _derive_run_id(run_dir: str) -> str:
    base = os.path.basename(run_dir.rstrip("/"))
    if base.startswith("run_"):
        return base.replace("run_", "")
    return base


def _parse_roboflow_dataset_spec(spec: str) -> tuple[str, str, int]:
    value = (spec or "").strip()
    if not value:
        raise ValueError("Empty Roboflow dataset spec.")

    if ":" in value and value.count(":") == 2:
        workspace, project, version = value.split(":")
    else:
        parts = value.strip("/").split("/")
        if len(parts) != 3:
            raise ValueError(
                "Roboflow dataset specs must be workspace/project/version "
                "or workspace:project:version."
            )
        workspace, project, version = parts

    return workspace.strip(), project.strip(), int(version)


def _default_merged_dir(first_root: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(first_root)), "merged_dataset")


def _merge(args, roots, output_dir, run_dir, LOG) -> str:
    return merge_yolo_detection_datasets(
        dataset_roots=roots,
        output_dir=output_dir,
        target_classes=parse_csv_list(args.target_classes),
        class_map=parse_class_map(args.class_map),
        drop_classes=parse_csv_list(args.drop_classes),
        near_duplicates="off" if args.skip_near_duplicate_check else args.near_duplicates,
        run_dir=run_dir,
        LOG=LOG,
    )


def _input_roots(args) -> list:
    roots = []
    if args.raw_dataset:
        roots.append(args.raw_dataset)
    if args.raw_datasets:
        roots.extend(args.raw_datasets)
    deduped, seen = [], set()
    for root in roots:
        key = os.path.abspath(root)
        if key not in seen:
            deduped.append(root)
            seen.add(key)
    return deduped


def _resolve_dataset_for_training(args, run_dir: str, LOG) -> str:
    roots = _input_roots(args)
    if not roots:
        raise ValueError("Training requires --raw_dataset or --raw_datasets")
    # A single dataset is used as-is unless classes need dropping or renaming.
    if len(roots) == 1 and not (args.drop_classes or args.class_map or args.target_classes):
        return roots[0]
    default_out = (os.path.abspath(roots[0]).rstrip(os.sep) + "_merged") if len(roots) == 1 else _default_merged_dir(roots[0])
    return _merge(args, roots, args.merged_dataset_dir or default_out, run_dir, LOG)


def main():
    args = parse_args()

    if args.run_dir:
        run_dir = args.run_dir
        run_id = _derive_run_id(run_dir)
        os.makedirs(run_dir, exist_ok=True)
    else:
        if args.resume:
            latest = find_latest_run_dir(args.run_base_dir)
            if not latest:
                print(f"[FATAL] --resume set but no run_ folders under {args.run_base_dir}")
                sys.exit(1)
            run_dir = latest
            run_id = _derive_run_id(run_dir)
        else:
            run_id, run_dir = create_run_dir(base=args.run_base_dir)

    LOG = setup_logger(run_id, run_dir, log_level=args.log_level)

    try:
        with component_stage(
            LOG,
            "Pipeline",
            mode=args.mode,
            run_id=run_id,
            run_dir=run_dir,
            resume=args.resume,
        ):
            if args.mode == "acquire":
                api_key = os.getenv("ROBOFLOW_API_KEY")
                if not api_key:
                    raise ValueError("ROBOFLOW_API_KEY env var is not set.")

                if not (args.workspace and args.project and args.version and args.download_dir):
                    raise ValueError("Acquire requires --workspace --project --version --download_dir")

                raw_root = acquire_dataset_from_roboflow(
                    api_key=api_key,
                    workspace=args.workspace,
                    project=args.project,
                    version=args.version,
                    rf_format=args.rf_format,
                    download_dir=args.download_dir,
                    run_dir=run_dir,
                    LOG=LOG,
                )

                cls_root = convert_yolo_detection_to_imagefolder(raw_root, LOG=LOG)
                log_stage(LOG, "RESULT", "Pipeline", mode="acquire", raw_dataset=raw_root, classification_dataset=cls_root)

            elif args.mode == "acquire_multi":
                local_roots = _input_roots(args)  # already-downloaded datasets to merge in too
                if not args.roboflow_datasets and not local_roots:
                    raise ValueError("acquire_multi requires --roboflow_datasets and/or --raw_datasets")
                if not args.download_dir:
                    raise ValueError("acquire_multi requires --download_dir")
                api_key = os.getenv("ROBOFLOW_API_KEY")
                if args.roboflow_datasets and not api_key:
                    raise ValueError("ROBOFLOW_API_KEY env var is not set.")

                downloaded_roots = []
                for spec in args.roboflow_datasets or []:
                    workspace, project, version = _parse_roboflow_dataset_spec(spec)
                    downloaded_roots.append(
                        acquire_dataset_from_roboflow(
                            api_key=api_key,
                            workspace=workspace,
                            project=project,
                            version=version,
                            rf_format=args.rf_format,
                            download_dir=args.download_dir,
                            run_dir=run_dir,
                            LOG=LOG,
                        )
                    )

                merged_dir = args.merged_dataset_dir or os.path.join(args.download_dir, "merged_dataset")
                merged_root = _merge(args, downloaded_roots + local_roots, merged_dir, run_dir, LOG)
                log_stage(LOG, "RESULT", "Pipeline", mode="acquire_multi", merged_dataset=merged_root)

            elif args.mode == "merge_datasets":
                roots = _input_roots(args)
                if not roots:
                    raise ValueError("merge_datasets requires --raw_dataset and/or --raw_datasets")
                merged_root = _merge(args, roots, args.merged_dataset_dir or _default_merged_dir(roots[0]), run_dir, LOG)
                log_stage(LOG, "RESULT", "Pipeline", mode="merge_datasets", merged_dataset=merged_root)

            elif args.mode == "train_det":
                raw_dataset = _resolve_dataset_for_training(args, run_dir, LOG)
                ultra_device = resolve_device(args.device, LOG)
                focus = None if (args.focus_class or "").lower() in ("", "none") else args.focus_class
                train_detectors(
                    raw_dataset=raw_dataset,
                    run_dir=run_dir,
                    epochs=args.epochs,
                    imgsz=args.imgsz,
                    ultra_device=ultra_device,
                    LOG=LOG,
                    models=parse_model_list(args.models),
                    model_batches=parse_model_batches(args.model_batches),
                    default_batch=args.batch,
                    batch_yolo11=args.batch_yolo11,
                    batch_yolo26=args.batch_yolo26,
                    batch_rtdetr=args.batch_rtdetr,
                    num_workers=args.num_workers,
                    optimizer=args.optimizer,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    momentum=args.momentum,
                    patience=args.patience,
                    cache=args.cache,
                    init_weights=args.init_weights,
                    extra_train_args=parse_train_args(args.train_args),
                    motion_blur=args.motion_blur,
                    grayscale=args.grayscale,
                    noise=args.noise,
                    focus_class=focus,
                    export_formats=[] if (args.export_formats or "").lower() in ("", "none")
                    else parse_csv_list(args.export_formats),
                    analysis_conf=args.analysis_conf,
                )
                log_stage(LOG, "RESULT", "Pipeline", mode=args.mode, status="success")

            elif args.mode == "eval_det":
                if not args.weights:
                    raise ValueError("eval_det requires --weights (one or more .pt files)")
                raw_dataset = _resolve_dataset_for_training(args, run_dir, LOG)
                ultra_device = resolve_device(args.device, LOG)
                evaluate_models(
                    weights=args.weights, raw_dataset=raw_dataset, run_dir=run_dir,
                    imgsz=args.imgsz, batch=args.batch, device=ultra_device, LOG=LOG,
                    focus_class=None if (args.focus_class or "").lower() in ("", "none") else args.focus_class,
                    analysis_conf=args.analysis_conf,
                )

            elif args.mode == "scan_det":
                if not args.detector_run_dir:
                    raise ValueError("--detector_run_dir is required for scan_det")
                if not args.video_dir:
                    raise ValueError("--video_dir is required for scan_det")

                report = scan_videos_with_champion_detector(
                    detector_run_dir=args.detector_run_dir,
                    video_dir=args.video_dir,
                    output_run_dir=run_dir,
                    target_class=args.target_class,
                    conf=args.conf,
                    iou=args.iou,
                    frame_skip=args.frame_skip,
                    save_every_hit=args.save_every_hit,
                    raw_dataset=args.raw_dataset,
                    imgsz=args.scan_imgsz,
                    rescue_on_negative=args.rescue_on_negative,
                    rescue_conf=args.rescue_conf,
                    rescue_frame_skip=args.rescue_frame_skip,
                    rescue_imgsz=args.rescue_imgsz,
                    min_box_area_ratio=args.min_box_area_ratio,
                    max_box_area_ratio=args.max_box_area_ratio,
                    max_box_aspect_ratio=args.max_box_aspect_ratio,
                    LOG=LOG,
                )
                log_stage(
                    LOG,
                    "RESULT",
                    "Pipeline",
                    mode="scan_det",
                    videos_found=report.get("videos_found"),
                    videos_with_target=report.get("videos_with_target"),
                    total_snapshots=report.get("total_snapshots"),
                )

            log_stage(LOG, "DONE", "Pipeline", mode=args.mode, status="success")

    except Exception:
        sys.exit(1)

if __name__ == "__main__":
    main()
