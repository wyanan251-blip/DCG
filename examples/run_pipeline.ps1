$ErrorActionPreference = "Stop"

$Detections = "outputs/detections.csv"
$Filtered = "outputs/detections.filtered.csv"
$Features = "outputs/slide_features.csv"
$Model = "outputs/cervigrade_model.joblib"
$Predictions = "outputs/slide_predictions.csv"

New-Item -ItemType Directory -Force -Path outputs | Out-Null

python -m cervigrade.pipeline_wsi_to_detections `
  --wsi-dir data/wsi `
  --tile-dir data/tiles `
  --tile-manifest-csv outputs/tile_manifest.csv `
  --weights weights/best.pt `
  --class-map configs/class_map.json `
  --detection-csv $Detections

python -m cervigrade.pseudo_label_filter `
  --proposals $Detections `
  --output $Filtered

python -m cervigrade.feature_engineering `
  --detections $Filtered `
  --output $Features

python -m cervigrade.train_grader `
  --features $Features `
  --labels data/slide_labels.csv `
  --model-output $Model

python -m cervigrade.classify_from_csv `
  --detections $Filtered `
  --model $Model `
  --output-csv $Predictions
