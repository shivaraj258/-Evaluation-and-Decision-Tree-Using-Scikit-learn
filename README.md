# Week 04 — Evaluation and Decision Tree

## Project contents
- `lesson.py` — reproduces the supplied Sheet 3 walkthrough using the Iris dataset and its given inputs/configuration.
- `main.py` — independent Week 04 task using the built-in Wine dataset.
- `boundary_tests.py` — small edge-input checks.
- `outputs/` — captured actual outputs from the scripts.

## Requirements
- Python 3.10 or newer (Python 3.11 recommended)
- scikit-learn
- numpy

## Setup and run
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install -r requirements.txt
python lesson.py
python main.py
python boundary_tests.py
```

## Method
The Wine dataset is loaded from `sklearn.datasets.load_wine`; it is a built-in scikit-learn dataset, so no external data file or download is needed. The project uses a stratified 60% training / 20% development / 20% final test split with `random_state=42`.

Decision-tree depths 1, 3 and 5 are compared using 5-fold stratified cross-validation on the training partition. A shallow tree and an unrestricted tree are also compared on training and development macro F1. A small grid searches `max_depth` and `min_samples_leaf` using training-only folds. The selected configuration is evaluated on the development partition, then on the held-out test partition once.

The pipeline contains the decision tree. No scaling is used because decision trees split on feature thresholds and do not require feature scaling.

## Results and observations
See `outputs/main_output.txt` for the actual run output, including candidate scores, selected parameters, final confusion matrix, per-class precision/recall/F1, macro F1, and one observed class error. See `outputs/lesson_output.txt` for the reproduced walkthrough output.

The final test set is not a tuning dataset. Repeatedly choosing settings after inspecting test results makes the test set part of model selection, so it is no longer an independent estimate of performance. Use training folds and development data for selection; reserve the test set for the final evaluation.

## Regression metrics
`main.py` separately computes MAE, MSE, RMSE and R² on the small numeric example from the supplied walkthrough. These regression calculations are separate from the Wine classification task.

## Boundary testing
`boundary_tests.py` checks a single example, duplicate rows, zero/negative feature values, and rejection of an empty training input. Re-run these checks after changing the implementation.

## Data provenance
The classification data comes from the built-in `load_wine` dataset distributed with scikit-learn. The regression example is a small numeric example supplied in the lesson walkthrough, not an external dataset.
