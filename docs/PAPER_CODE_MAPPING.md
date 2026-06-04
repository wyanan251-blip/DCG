# Paper-to-Code Mapping

This file maps the paper modules to the cleaned open-source code.

## Paper: CS-ACD

**Goal:** learn an abnormal-cell detector from noisy external priors and iteratively refined pseudo labels.

Clean code:

- `src/cervigrade/train_detector_yolo.py`: detector training entry.
- `src/cervigrade/tile_wsi_to_csv.py`: WSI tiling and all-tile manifest CSV generation.
- `src/cervigrade/pipeline_wsi_to_detections.py`: end-to-end WSI tiling and detector inference.
- `src/cervigrade/infer_yolo_tiles.py`: detector inference on tile images.
- `src/cervigrade/pseudo_label_filter.py`: multi-dimensional noise suppression for pseudo labels.
- `src/cervigrade/iterative_self_training.py`: export filtered predictions for the next training round.

Original workspace references:

- `retinanet_weight/generate_pseudo_labels_yolo.py`
- `retinanet_weight/yolo_select.py`
- `retinanet_weight/yolo_process_new.py`
- `retinanet_weight/retinanet_process_new.py`
- `retinanet_weight/train.py`

Paper filtering rules represented in code:

- Geometric drift: remove predictions with very low IoU against reference priors.
- Empty or false-positive boxes: remove invalid boxes.
- Confident class conflict: remove high-confidence predictions that spatially match a different prior class.
- Ambiguous predictions: remove low-confidence predictions.
- Tiny artifacts: remove boxes with very small area.

## Paper: CerviGrade

**Goal:** aggregate detected abnormal cells into explicit slide-level evidence.

Clean code:

- `src/cervigrade/feature_engineering.py`: MD-FEF feature extraction.
- `src/cervigrade/train_grader.py`: slide-level classifier training.
- `src/cervigrade/classify_from_csv.py`: run WSI classification from detection CSV/XML.
- `notebooks/csv_to_grade_demo.ipynb`: notebook version for CSV-based classification.

Original workspace references:

- `retinanet_weight/yolo_flow.py`
- `retinanet_weight/huitu.py`
- `retinanet_weight/cell_detection_model.joblib`

Implemented MD-FEF dimensions:

- `V1 Micro-Morphology`: area coefficient of variation, mean aspect ratio, elongated-cell count.
- `V2 Confidence Spectrum`: binned detection confidence counts.
- `V3 Spatial Arrangement`: nearest-neighbor distance and class-pair interaction counts.
- `V4 Critical Instance`: top-K high-confidence instance statistics.
- `V5 Global Complexity`: class-proportion entropy and high-percentile confidence scores.

## Publication-Ready Cleanup Checklist

- Replace placeholder dataset paths with public download instructions.
- Add a dataset card for DCG if the data are released upon request.
- Add trained model links only if redistribution is permitted.
- Add a formal license file.
- Add citation BibTeX after publication.
- Remove patient identifiers and local filenames before pushing data samples.
