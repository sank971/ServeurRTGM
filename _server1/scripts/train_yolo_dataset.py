import argparse
import json
import sys
from pathlib import Path

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO model on exported dataset.")
    parser.add_argument(
        "--task",
        default="detect",
        choices=["detect", "classify", "attribute"],
        help="YOLO task type (detect, classify, or attribute). 'attribute' uses YOLO classify internally.",
    )
    parser.add_argument("--data", required=True, help="Path to detect data.yaml or classify dataset directory")
    parser.add_argument("--model", required=True, help="Base model (e.g. yolov8n.pt)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--project", required=True, help="Training output project directory")
    parser.add_argument("--name", default="weights", help="Run name inside project")
    return parser.parse_args()


def main():
    args = parse_args()
    data_path = Path(args.data).resolve()
    project_dir = Path(args.project).resolve()
    project_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        if args.task == "detect":
            raise FileNotFoundError(f"data.yaml introuvable: {data_path}")
        raise FileNotFoundError(f"Dataset classify introuvable: {data_path}")

    # "attribute" is YOLO classification on sub-attributes — same training mode
    effective_task = "classify" if args.task == "attribute" else args.task

    params = {
        "data": str(data_path),
        "epochs": int(args.epochs),
        "imgsz": int(args.imgsz),
        "batch": int(args.batch),
        "project": str(project_dir),
        "name": str(args.name),
        "exist_ok": True,
        "verbose": True,
    }

    print(
        json.dumps(
            {"event": "training_start", "task": args.task, "effective_task": effective_task, "model": args.model, "params": params},
            ensure_ascii=True,
        )
    )
    model = YOLO(str(args.model))
    result = model.train(task=effective_task, **params)

    save_dir = getattr(result, "save_dir", None)
    metrics = {
        "event": "training_end",
        "save_dir": str(save_dir) if save_dir is not None else None,
    }
    print(json.dumps(metrics, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as err:  # pragma: no cover - runtime path
        print(json.dumps({"event": "training_error", "error": str(err)}, ensure_ascii=True))
        raise SystemExit(1)
