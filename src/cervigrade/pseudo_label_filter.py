from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "patch_filename",
    "xmin",
    "ymin",
    "xmax",
    "ymax",
    "predicted_class_name",
    "confidence_score",
}


def box_area(boxes: np.ndarray) -> np.ndarray:
    widths = np.maximum(0, boxes[:, 2] - boxes[:, 0])
    heights = np.maximum(0, boxes[:, 3] - boxes[:, 1])
    return widths * heights


def pairwise_iou(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)

    x11, y11, x12, y12 = np.split(boxes1.astype(np.float32), 4, axis=1)
    x21, y21, x22, y22 = np.split(boxes2.astype(np.float32), 4, axis=1)

    inter_x1 = np.maximum(x11, x21.T)
    inter_y1 = np.maximum(y11, y21.T)
    inter_x2 = np.minimum(x12, x22.T)
    inter_y2 = np.minimum(y12, y22.T)
    inter = np.maximum(0, inter_x2 - inter_x1) * np.maximum(0, inter_y2 - inter_y1)

    area1 = box_area(boxes1)[:, None]
    area2 = box_area(boxes2)[None, :]
    union = np.maximum(area1 + area2 - inter, 1e-6)
    return inter / union


def validate_columns(df: pd.DataFrame, name: str) -> None:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")


def filter_pseudo_labels(
    proposals: pd.DataFrame,
    references: pd.DataFrame | None = None,
    min_score: float = 0.3,
    min_area: float = 25.0,
    min_iou_with_reference: float = 0.1,
    conflict_iou: float = 0.5,
    conflict_score: float = 0.8,
) -> pd.DataFrame:
    """Apply CS-ACD noise suppression rules to pseudo labels.

    If `references` is provided, proposals are compared with noisy localization
    priors. Without references, only confidence, geometry, and area checks are
    applied.
    """
    validate_columns(proposals, "proposals")
    proposals = proposals.copy()
    proposals["_keep"] = True
    proposals["_drop_reason"] = ""

    boxes = proposals[["xmin", "ymin", "xmax", "ymax"]].to_numpy()
    areas = box_area(boxes)
    invalid_geometry = (boxes[:, 2] <= boxes[:, 0]) | (boxes[:, 3] <= boxes[:, 1])

    proposals.loc[invalid_geometry, ["_keep", "_drop_reason"]] = [False, "invalid_box"]
    proposals.loc[areas < min_area, ["_keep", "_drop_reason"]] = [False, "tiny_artifact"]
    proposals.loc[
        proposals["confidence_score"].astype(float) < min_score,
        ["_keep", "_drop_reason"],
    ] = [False, "low_confidence"]

    if references is not None:
        validate_columns(references, "references")
        refs_by_patch = {k: g.copy() for k, g in references.groupby("patch_filename")}

        for patch_name, group in proposals.groupby("patch_filename"):
            ref_group = refs_by_patch.get(patch_name)
            if ref_group is None or ref_group.empty:
                proposals.loc[group.index, ["_keep", "_drop_reason"]] = [False, "no_reference_overlap"]
                continue

            proposal_boxes = group[["xmin", "ymin", "xmax", "ymax"]].to_numpy()
            reference_boxes = ref_group[["xmin", "ymin", "xmax", "ymax"]].to_numpy()
            ious = pairwise_iou(proposal_boxes, reference_boxes)
            best_ref_pos = ious.argmax(axis=1)
            best_ious = ious[np.arange(len(group)), best_ref_pos]
            best_ref_classes = ref_group.iloc[best_ref_pos]["predicted_class_name"].astype(str).to_numpy()

            low_overlap = best_ious < min_iou_with_reference
            conflict = (
                (best_ious > conflict_iou)
                & (group["confidence_score"].astype(float).to_numpy() > conflict_score)
                & (group["predicted_class_name"].astype(str).to_numpy() != best_ref_classes)
            )

            proposals.loc[group.index[low_overlap], ["_keep", "_drop_reason"]] = [False, "severe_offset"]
            proposals.loc[group.index[conflict], ["_keep", "_drop_reason"]] = [False, "confident_class_conflict"]

    return proposals.loc[proposals["_keep"]].drop(columns=["_keep", "_drop_reason"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter CS-ACD pseudo labels.")
    parser.add_argument("--proposals", required=True, help="CSV produced by detector inference.")
    parser.add_argument("--output", required=True, help="Filtered CSV path.")
    parser.add_argument("--references", help="Optional noisy-prior/reference CSV.")
    parser.add_argument("--min-score", type=float, default=0.3)
    parser.add_argument("--min-area", type=float, default=25.0)
    args = parser.parse_args()

    proposals = pd.read_csv(args.proposals)
    references = pd.read_csv(args.references) if args.references else None
    filtered = filter_pseudo_labels(
        proposals,
        references=references,
        min_score=args.min_score,
        min_area=args.min_area,
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(output, index=False)
    print(f"Saved {len(filtered)} filtered pseudo labels to {output}")


if __name__ == "__main__":
    main()
