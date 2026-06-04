from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cervigrade.pseudo_label_filter import filter_pseudo_labels


def build_next_round_labels(
    detector_csv: str | Path,
    output_csv: str | Path,
    reference_csv: str | Path | None = None,
    min_score: float = 0.3,
    min_area: float = 25.0,
) -> pd.DataFrame:
    """Bridge detector predictions and next-round detector training labels.

    This is the explicit interaction point between CS-ACD inference and
    retraining: detector predictions are filtered, then exported as pseudo labels
    for the next detector-training round.
    """
    detections = pd.read_csv(detector_csv)
    references = pd.read_csv(reference_csv) if reference_csv else None
    filtered = filter_pseudo_labels(
        detections,
        references=references,
        min_score=min_score,
        min_area=min_area,
    )
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(output_csv, index=False)
    return filtered


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare next-round CS-ACD pseudo labels.")
    parser.add_argument("--detector-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--reference-csv", default=None)
    parser.add_argument("--min-score", type=float, default=0.3)
    parser.add_argument("--min-area", type=float, default=25.0)
    args = parser.parse_args()

    filtered = build_next_round_labels(
        detector_csv=args.detector_csv,
        output_csv=args.output_csv,
        reference_csv=args.reference_csv,
        min_score=args.min_score,
        min_area=args.min_area,
    )
    print(f"Prepared {len(filtered)} pseudo labels for next training round.")


if __name__ == "__main__":
    main()
