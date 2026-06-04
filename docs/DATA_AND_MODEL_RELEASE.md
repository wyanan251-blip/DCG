# Data and Model Release Notes

## Dataset

The paper describes the DCG benchmark of cervical-cytology WSIs. This repository does not include private WSIs, patient metadata, or annotations. If a dataset is released, provide:

- access policy and contact address
- inclusion and exclusion criteria
- label definitions
- scanner and magnification details
- train/test split files
- privacy and ethics statement

## Expected Local Layout

```text
data/
  wsi/
  tiles/
  slide_labels.csv
  yolo/
    data.yaml
weights/
  best.pt
outputs/
```

These directories are ignored by Git.

## Model Weights

If trained weights are released, add a table with:

| Model | Backbone | Training data | Metrics | Link |
| --- | --- | --- | --- | --- |
| CS-ACD detector | YOLOv8 | DCG training split | mAP@50 | TBD |
| CerviGrade grader | LightGBM | MD-FEF features | Accuracy/F1 | TBD |
