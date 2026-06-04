from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cervigrade.infer_yolo_tiles import run_inference
from cervigrade.tile_wsi_to_csv import tile_wsi_folder


def run_wsi_to_detection_csv(
    wsi_dir: str | Path,
    tile_dir: str | Path,
    tile_manifest_csv: str | Path,
    weights: str | Path,
    class_map: str | Path,
    detection_csv: str | Path,
    tile_size: int = 1024,
    min_foreground: float = 0.02,
    conf: float = 0.3,
    imgsz: int = 1280,
    device: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full inference pipeline: WSI -> tiles -> all-tile CSV -> detection CSV."""
    manifest = tile_wsi_folder(
        wsi_dir=wsi_dir,
        output_dir=tile_dir,
        manifest_csv=tile_manifest_csv,
        tile_size=tile_size,
        min_foreground=min_foreground,
    )
    detections = run_inference(
        weights=weights,
        tile_dir=tile_dir,
        class_map=class_map,
        conf=conf,
        imgsz=imgsz,
        device=device,
    )
    detection_csv = Path(detection_csv)
    detection_csv.parent.mkdir(parents=True, exist_ok=True)
    detections.to_csv(detection_csv, index=False)
    return manifest, detections


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full WSI tiling and detector inference pipeline.")
    parser.add_argument("--wsi-dir", required=True)
    parser.add_argument("--tile-dir", required=True)
    parser.add_argument("--tile-manifest-csv", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--class-map", required=True)
    parser.add_argument("--detection-csv", required=True)
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--min-foreground", type=float, default=0.02)
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    manifest, detections = run_wsi_to_detection_csv(
        wsi_dir=args.wsi_dir,
        tile_dir=args.tile_dir,
        tile_manifest_csv=args.tile_manifest_csv,
        weights=args.weights,
        class_map=args.class_map,
        detection_csv=args.detection_csv,
        tile_size=args.tile_size,
        min_foreground=args.min_foreground,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
    )
    print(f"Tile manifest rows: {len(manifest)}")
    print(f"Detection rows: {len(detections)}")


if __name__ == "__main__":
    main()
