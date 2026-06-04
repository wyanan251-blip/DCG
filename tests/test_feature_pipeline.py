import pandas as pd

from cervigrade.feature_engineering import build_slide_features
from cervigrade.pseudo_label_filter import filter_pseudo_labels


def test_filter_and_feature_extraction():
    detections = pd.DataFrame(
        [
            {
                "slide_id": "case_001",
                "patch_filename": "case_001_tile_0_0.jpg",
                "xmin": 0,
                "ymin": 0,
                "xmax": 20,
                "ymax": 20,
                "predicted_class_name": "HSIL",
                "confidence_score": 0.90,
            },
            {
                "slide_id": "case_001",
                "patch_filename": "case_001_tile_0_0.jpg",
                "xmin": 100,
                "ymin": 100,
                "xmax": 130,
                "ymax": 150,
                "predicted_class_name": "LSIL",
                "confidence_score": 0.70,
            },
            {
                "slide_id": "case_002",
                "patch_filename": "case_002_tile_0_0.jpg",
                "xmin": 5,
                "ymin": 5,
                "xmax": 7,
                "ymax": 7,
                "predicted_class_name": "ASC-US",
                "confidence_score": 0.95,
            },
        ]
    )

    filtered = filter_pseudo_labels(detections, min_area=25)
    features = build_slide_features(filtered)

    assert len(filtered) == 2
    assert len(features) == 1
    assert features.loc[0, "slide_id"] == "case_001"
    assert features.loc[0, "num_detected_cells"] == 2
    assert features.loc[0, "v5_class_entropy"] > 0
