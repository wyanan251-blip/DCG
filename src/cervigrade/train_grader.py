from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


def make_model(name: str):
    name = name.lower()
    if name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier

            return LGBMClassifier(random_state=42)
        except ImportError:
            print("lightgbm is not installed; falling back to HistGradientBoostingClassifier.")
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier

            return XGBClassifier(
                objective="multi:softprob",
                eval_metric="mlogloss",
                random_state=42,
            )
        except ImportError:
            print("xgboost is not installed; falling back to HistGradientBoostingClassifier.")
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")
    return HistGradientBoostingClassifier(random_state=42)


def train_grader(features: pd.DataFrame, labels: pd.DataFrame, model_name: str):
    merged = features.merge(labels, on="slide_id", how="inner")
    if merged.empty:
        raise ValueError("No overlapping slide_id values between features and labels.")

    label_col = "grade" if "grade" in merged.columns else "label"
    if label_col not in merged.columns:
        raise ValueError("Labels CSV must contain a 'grade' or 'label' column.")

    x = merged.drop(columns=["slide_id", label_col])
    y_raw = merged[label_col].astype(str)
    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)

    stratify = y if min(pd.Series(y).value_counts()) >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify,
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", make_model(model_name)),
        ]
    )
    pipeline.fit(x_train, y_train)
    pred = pipeline.predict(x_test)

    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "macro_f1": f1_score(y_test, pred, average="macro"),
        "weighted_f1": f1_score(y_test, pred, average="weighted"),
        "report": classification_report(y_test, pred, target_names=encoder.classes_, zero_division=0),
    }
    return {"pipeline": pipeline, "label_encoder": encoder, "feature_columns": list(x.columns)}, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CerviGrade slide-level classifier.")
    parser.add_argument("--features", required=True, help="Feature CSV from feature_engineering.py.")
    parser.add_argument("--labels", required=True, help="CSV with slide_id and grade columns.")
    parser.add_argument("--model-output", required=True, help="Path to save joblib model bundle.")
    parser.add_argument("--model", default="lightgbm", choices=["lightgbm", "xgboost", "random_forest", "sklearn"])
    args = parser.parse_args()

    features = pd.read_csv(args.features)
    labels = pd.read_csv(args.labels)
    bundle, metrics = train_grader(features, labels, args.model)

    output = Path(args.model_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output)

    print(f"Saved model bundle to {output}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(metrics["report"])


if __name__ == "__main__":
    main()
