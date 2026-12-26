# EcoPulse AI — Real Waste Dataset Guide

This directory stores **real municipal waste photographs** and reproducible metadata for training and evaluating the EcoPulse Duplicate Waste Incident Detector (Siamese Neural Network).

## Core Dataset Rules

- **Real photographs only:** Never place AI-generated or synthetic demo images inside `dataset/images/`. Keep any synthetic interface-testing images in a completely separate folder (for example, `test_samples/`).
- **Verified labels only:** Pair-generation scripts only include rows in `metadata/images.csv` where `verified_label` is `VERIFIED`. Never invent same-incident relationships or guess labels for downloaded images.
- **No fabricated metadata:** If GPS (`latitude`, `longitude`), `captured_at`, or `capture_angle` is unavailable for a photo, leave the CSV cell blank rather than inventing values.

## Folder Structure

```text
dataset/
├── images/
│   ├── incident_001/
│   │   ├── photo_001.jpg
│   │   ├── photo_002.jpg
│   │   ├── photo_003.jpg
│   │   ├── photo_004.jpg
│   │   └── photo_005.jpg
│   └── incident_002/
├── metadata/
│   ├── images.csv
│   ├── incidents.csv
│   └── collection_log.csv
├── pairs/
│   ├── positive_pairs.csv
│   ├── negative_pairs.csv
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
├── reports/
└── scripts/
    ├── validate_dataset.py
    ├── generate_positive_pairs.py
    ├── generate_negative_pairs.py
    └── generate_dataset_report.py
```

## Initial Collection Plan (~1,000 Real Photos Target)

Use this as a practical planning target (not a guarantee of final accuracy):
- **~200 distinct physical waste incidents** (`incident_001` through `incident_200`)
- **~5 photographs per incident** captured from different angles and distances:
  1. `front` — direct eye-level front view
  2. `left_45` — ~45° from the left side
  3. `right_45` — ~45° from the right side
  4. `close_up` — closer shot showing waste material detail
  5. `wide` — farther environmental shot showing wall, curb, pole, or street landmarks
- Include **hard negatives**: different physical piles located in the same ward/street or containing similar waste materials, stored in separate `incident_XXX` folders.

## Split Strategy (Zero Data Leakage)

Before any positive (`label=1`) or negative (`label=0`) pairs are created, **physical `incident_id`s are split first** into three completely disjoint sets (default **70% train / 15% validation / 15% test** with deterministic seed `42`):
- Every photograph of a training incident stays strictly in `train.csv`.
- Every photograph of a validation incident stays strictly in `validation.csv`.
- Every photograph of a test incident stays strictly in `test.csv`.
- No physical garbage pile ever appears in more than one split, so evaluation metrics measure true generalization to unseen waste locations.

## Running Validation, Pair Generation & Reports

```powershell
# 1. Validate images, hashes, folder layout, and CSV metadata
python dataset/scripts/validate_dataset.py

# 2. Generate verified positive pairs (label = 1)
python dataset/scripts/generate_positive_pairs.py

# 3. Generate verified negative pairs (label = 0) and train/validation/test CSVs
python dataset/scripts/generate_negative_pairs.py

# 4. Generate honest dataset summary report (counts only files actually on disk)
python dataset/scripts/generate_dataset_report.py
```
