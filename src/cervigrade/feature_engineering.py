from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_CLASSES = ("ASC-US", "ASC-H", "LSIL", "HSIL")


def load_voc_xml(xml_path: Path) -> pd.DataFrame:
    root = ET.parse(xml_path).getroot()
    slide_id = Path(root.findtext("filename", default=xml_path.stem)).stem
    rows = []
    for obj in root.findall("object"):
        box = obj.find("bndbox")
        if box is None:
            continue
        rows.append(
            {
                "slide_id": slide_id,
                "patch_filename": xml_path.name,
                "xmin": float(box.findtext("xmin", "0")),
                "ymin": float(box.findtext("ymin", "0")),
                "xmax": float(box.findtext("xmax", "0")),
                "ymax": float(box.findtext("ymax", "0")),
                "predicted_class_name": obj.findtext("name", "unknown"),
                "confidence_score": float(obj.findtext("confidence", "1.0")),
            }
        )
    return pd.DataFrame(rows)


def load_detections(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.is_dir():
        frames = [load_voc_xml(p) for p in sorted(path.glob("*.xml"))]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if path.suffix.lower() == ".xml":
        return load_voc_xml(path)
    return pd.read_csv(path)


def entropy(values: pd.Series) -> float:
    counts = values.value_counts()
    probs = counts / counts.sum()
    return float(-(probs * np.log2(probs + 1e-12)).sum())


def nearest_neighbor_distance(xy: np.ndarray) -> float:
    if len(xy) < 2:
        return 0.0
    diff = xy[:, None, :] - xy[None, :, :]
    dist = np.sqrt((diff * diff).sum(axis=2))
    np.fill_diagonal(dist, np.inf)
    return float(np.min(dist, axis=1).mean())


def class_pair_count(labels: pd.Series) -> int:
    counts = labels.value_counts().to_numpy()
    if len(counts) < 2:
        return 0
    return int(sum(a * b for i, a in enumerate(counts) for b in counts[i + 1 :]))


def build_slide_features(
    detections: pd.DataFrame,
    class_names: tuple[str, ...] = DEFAULT_CLASSES,
    confidence_bins: tuple[float, ...] = (0.0, 0.3, 0.5, 0.7, 0.9, 1.01),
    top_k: int = 10,
) -> pd.DataFrame:
    if detections.empty:
        return pd.DataFrame()

    df = detections.copy()
    if "slide_id" not in df.columns:
        df["slide_id"] = df["patch_filename"].astype(str).str.split("_tile_").str[0]

    numeric_cols = ["xmin", "ymin", "xmax", "ymax", "confidence_score"]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=numeric_cols)

    df["width"] = (df["xmax"] - df["xmin"]).clip(lower=0)
    df["height"] = (df["ymax"] - df["ymin"]).clip(lower=0)
    df["area"] = df["width"] * df["height"]
    df["aspect_ratio"] = df["width"] / df["height"].replace(0, np.nan)
    df["center_x"] = (df["xmin"] + df["xmax"]) / 2.0
    df["center_y"] = (df["ymin"] + df["ymax"]) / 2.0

    rows = []
    for slide_id, group in df.groupby("slide_id"):
        scores = group["confidence_score"].astype(float)
        areas = group["area"].astype(float)
        aspect = group["aspect_ratio"].replace([np.inf, -np.inf], np.nan).dropna()
        centers = group[["center_x", "center_y"]].to_numpy(dtype=float)

        row: dict[str, float | int | str] = {
            "slide_id": slide_id,
            "num_detected_cells": int(len(group)),
            "v1_area_mean": float(areas.mean()) if len(areas) else 0.0,
            "v1_area_cv": float(areas.std(ddof=0) / (areas.mean() + 1e-12)) if len(areas) else 0.0,
            "v1_aspect_ratio_mean": float(aspect.mean()) if len(aspect) else 0.0,
            "v1_elongated_count": int(((aspect > 2.5) | (aspect < 0.4)).sum()) if len(aspect) else 0,
            "v3_mean_nnd": nearest_neighbor_distance(centers),
            "v3_class_pair_count": class_pair_count(group["predicted_class_name"].astype(str)),
            "v5_class_entropy": entropy(group["predicted_class_name"].astype(str)),
            "v5_score_p95": float(np.percentile(scores, 95)) if len(scores) else 0.0,
            "v5_score_p99": float(np.percentile(scores, 99)) if len(scores) else 0.0,
        }

        for class_name in class_names:
            class_group = group[group["predicted_class_name"].astype(str) == class_name]
            row[f"class_count_{class_name}"] = int(len(class_group))
            row[f"class_mean_score_{class_name}"] = (
                float(class_group["confidence_score"].mean()) if len(class_group) else 0.0
            )

        bin_ids = pd.cut(scores, bins=confidence_bins, right=False, include_lowest=True)
        bin_counts = bin_ids.value_counts().sort_index()
        for interval, count in bin_counts.items():
            left = str(interval.left).replace(".", "_")
            right = str(interval.right).replace(".", "_")
            row[f"v2_conf_bin_{left}_{right}"] = int(count)

        top = group.sort_values("confidence_score", ascending=False).head(top_k)
        row["v4_topk_score_mean"] = float(top["confidence_score"].mean()) if len(top) else 0.0
        row["v4_topk_area_mean"] = float(top["area"].mean()) if len(top) else 0.0
        row["v4_topk_hsil_count"] = int((top["predicted_class_name"].astype(str) == "HSIL").sum())

        rows.append(row)

    features = pd.DataFrame(rows).fillna(0)
    feature_cols = ["slide_id"] + sorted([c for c in features.columns if c != "slide_id"])
    return features[feature_cols]


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract CerviGrade MD-FEF slide features.")
    parser.add_argument("--detections", required=True, help="Detection CSV, XML file, or XML directory.")
    parser.add_argument("--output", required=True, help="Output feature CSV.")
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    detections = load_detections(args.detections)
    features = build_slide_features(detections, top_k=args.top_k)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output, index=False)
    print(f"Saved {len(features)} slide-level feature rows to {output}")


if __name__ == "__main__":
    main()
