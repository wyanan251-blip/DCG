from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm


IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def infer_slide_id(path: Path) -> str:
    name = path.stem
    if "_tile_" in name:
        return name.split("_tile_")[0]
    if "_" in name:
        return name.split("_")[0]
    return path.parent.name


def load_reverse_class_map(path: str | Path) -> dict[int, str]:
    with Path(path).open("r", encoding="utf-8") as f:
        class_map = json.load(f)
    return {int(v): str(k) for k, v in class_map.items()}


def run_inference(
    weights: str | Path,
    tile_dir: str | Path,
    class_map: str | Path,
    conf: float = 0.3,
    imgsz: int = 1280,
    device: str | None = None,
) -> pd.DataFrame:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install ultralytics before running detector inference.") from exc

    reverse_class_map = load_reverse_class_map(class_map)
    model = YOLO(str(weights))

    tile_dir = Path(tile_dir)
    image_paths = sorted(p for p in tile_dir.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    rows = []

    for image_path in tqdm(image_paths, desc="YOLO tile inference"):
        results = model.predict(
            source=str(image_path),
            conf=conf,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )
        if not results:
            continue
        result = results[0]
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        labels = result.boxes.cls.cpu().numpy().astype(int)

        for box, score, label in zip(boxes, scores, labels):
            rows.append(
                {
                    "slide_id": infer_slide_id(image_path),
                    "patch_filename": image_path.name,
                    "xmin": int(box[0]),
                    "ymin": int(box[1]),
                    "xmax": int(box[2]),
                    "ymax": int(box[3]),
                    "predicted_class_name": reverse_class_map.get(int(label), f"class_{int(label)}"),
                    "confidence_score": float(score),
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLO inference on cervical cytology tile images.")
    parser.add_argument("--weights", required=True, help="YOLO weights, e.g. weights/best.pt.")
    parser.add_argument("--tile-dir", required=True, help="Folder containing WSI tile images.")
    parser.add_argument("--output-csv", required=True, help="Output detection CSV.")
    parser.add_argument("--class-map", required=True, help="JSON mapping class names to ids.")
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    detections = run_inference(
        weights=args.weights,
        tile_dir=args.tile_dir,
        class_map=args.class_map,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
    )
    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    detections.to_csv(output, index=False)
    print(f"Saved {len(detections)} detections to {output}")


if __name__ == "__main__":
    main()
