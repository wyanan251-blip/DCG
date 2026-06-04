from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from cervigrade.feature_engineering import build_slide_features, load_detections


def classify_detection_csv(
    detections_path: str | Path,
    model_path: str | Path,
    output_csv: str | Path,
) -> pd.DataFrame:
    """Use a detection CSV/XML to produce WSI-level grades."""
    detections = load_detections(detections_path)
    features = build_slide_features(detections)
    bundle = joblib.load(model_path)

    x = features[bundle["feature_columns"]]
    pred_ids = bundle["pipeline"].predict(x)
    grades = bundle["label_encoder"].inverse_transform(pred_ids)

    output = features[["slide_id"]].copy()
    output["predicted_grade"] = grades

    if hasattr(bundle["pipeline"], "predict_proba"):
        try:
            probs = bundle["pipeline"].predict_proba(x)
            output["predicted_probability"] = probs.max(axis=1)
        except Exception:
            pass

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_csv, index=False)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify WSI grades from detection CSV/XML.")
    parser.add_argument("--detections", required=True, help="Detection CSV, XML file, or XML directory.")
    parser.add_argument("--model", required=True, help="Joblib model bundle from train_grader.py.")
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()

    output = classify_detection_csv(args.detections, args.model, args.output_csv)
    print(f"Saved {len(output)} slide predictions to {args.output_csv}")


if __name__ == "__main__":
    main()
