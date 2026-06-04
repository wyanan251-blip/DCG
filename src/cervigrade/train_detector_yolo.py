from __future__ import annotations

import argparse
from pathlib import Path


def train_yolo_detector(
    data_yaml: str | Path,
    model: str = "yolov8m.pt",
    epochs: int = 100,
    imgsz: int = 1280,
    batch: int = 16,
    device: str | None = None,
    project: str = "runs/detect",
    name: str = "cs_acd_yolo",
):
    """Train the CS-ACD detector with Ultralytics YOLO.

    The expected dataset format is the standard YOLO layout described by
    `data_yaml`. This is the clean open-source entry for detector training.
    """
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install ultralytics before detector training.") from exc

    yolo = YOLO(str(model))
    return yolo.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project,
        name=name,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CS-ACD YOLO detector.")
    parser.add_argument("--data-yaml", required=True, help="YOLO data.yaml.")
    parser.add_argument("--model", default="yolov8m.pt", help="Initial YOLO model or checkpoint.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="cs_acd_yolo")
    args = parser.parse_args()

    train_yolo_detector(
        data_yaml=args.data_yaml,
        model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
