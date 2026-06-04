from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm


WSI_SUFFIXES = {".svs", ".tif", ".tiff", ".ndpi", ".mrxs"}


def foreground_ratio(tile: Image.Image, white_threshold: int = 235) -> float:
    arr = np.asarray(tile.convert("RGB"))
    non_white = np.any(arr < white_threshold, axis=2)
    return float(non_white.mean())


def tile_single_wsi(
    wsi_path: str | Path,
    output_dir: str | Path,
    tile_size: int = 1024,
    min_foreground: float = 0.02,
    save_empty: bool = False,
) -> list[dict]:
    try:
        import openslide
    except ImportError as exc:
        raise RuntimeError("Install openslide-python before WSI tiling.") from exc

    wsi_path = Path(wsi_path)
    slide_id = wsi_path.stem
    tile_root = Path(output_dir) / slide_id
    tile_root.mkdir(parents=True, exist_ok=True)

    slide = openslide.OpenSlide(str(wsi_path))
    width, height = slide.dimensions
    rows = []
    try:
        nx = (width + tile_size - 1) // tile_size
        ny = (height + tile_size - 1) // tile_size
        for y_idx in range(ny):
            for x_idx in range(nx):
                x0 = x_idx * tile_size
                y0 = y_idx * tile_size
                tile = slide.read_region((x0, y0), 0, (tile_size, tile_size)).convert("RGB")
                fg = foreground_ratio(tile)
                keep = save_empty or fg >= min_foreground
                tile_name = f"{slide_id}_tile_{y_idx}_{x_idx}.jpg"
                tile_path = tile_root / tile_name
                if keep:
                    tile.save(tile_path, quality=92)
                rows.append(
                    {
                        "slide_id": slide_id,
                        "tile_filename": tile_name,
                        "tile_path": str(tile_path) if keep else "",
                        "x": x0,
                        "y": y0,
                        "tile_size": tile_size,
                        "foreground_ratio": fg,
                        "kept": keep,
                    }
                )
    finally:
        slide.close()

    return rows


def tile_wsi_folder(
    wsi_dir: str | Path,
    output_dir: str | Path,
    manifest_csv: str | Path,
    tile_size: int = 1024,
    min_foreground: float = 0.02,
    save_empty: bool = False,
) -> pd.DataFrame:
    wsi_dir = Path(wsi_dir)
    wsi_paths = sorted(p for p in wsi_dir.rglob("*") if p.suffix.lower() in WSI_SUFFIXES)
    all_rows = []
    for wsi_path in tqdm(wsi_paths, desc="Tiling WSIs"):
        all_rows.extend(
            tile_single_wsi(
                wsi_path=wsi_path,
                output_dir=output_dir,
                tile_size=tile_size,
                min_foreground=min_foreground,
                save_empty=save_empty,
            )
        )

    manifest = pd.DataFrame(all_rows)
    manifest_csv = Path(manifest_csv)
    manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_csv, index=False)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Tile WSIs and write a tile manifest CSV.")
    parser.add_argument("--wsi-dir", required=True, help="Folder containing WSI files.")
    parser.add_argument("--output-dir", required=True, help="Output folder for kept tile images.")
    parser.add_argument("--manifest-csv", required=True, help="CSV listing all tiles.")
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--min-foreground", type=float, default=0.02)
    parser.add_argument("--save-empty", action="store_true")
    args = parser.parse_args()

    manifest = tile_wsi_folder(
        wsi_dir=args.wsi_dir,
        output_dir=args.output_dir,
        manifest_csv=args.manifest_csv,
        tile_size=args.tile_size,
        min_foreground=args.min_foreground,
        save_empty=args.save_empty,
    )
    print(f"Saved {len(manifest)} tile rows to {args.manifest_csv}")


if __name__ == "__main__":
    main()
