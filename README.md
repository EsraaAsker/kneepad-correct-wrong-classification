# KneE-PAD: Correct vs Wrong Squat Classification

![tests](https://github.com/EsraaAsker/kneepad-correct-wrong-classification/actions/workflows/tests.yml/badge.svg)

Exercise-quality classification on knee-pad wearable data. The question is narrow: from a short window of two IMUs, can a model tell a correctly performed squat trial from a faulty one, and how much of the difficulty sits in a single error class.

## Protocol

- **Input:** the 2-second window feature matrix from the master's pipeline (sensor pair 3+6, generic features only), joined to a fixed fold assignment.
- **Unit of prediction:** the trial. Window probabilities are averaged into one probability per trial, so folds never split a trial across train and test.
- **Folds:** 20 trial-held-out folds, two repeats of ten.
- **Labels:** the original three classes (Correct, Error-1, Error-2) and the collapsed binary task (Correct vs Wrong, where Wrong is Error-1 plus Error-2). Raw labels are never edited; the binary view is derived.
- **Feature selection:** `SelectKBest` with k=80, fitted on the training side of each fold only.

## Models compared

ExtraTrees (plain, class-balanced, and with an extra misclassification cost on Error-1), Random Forest, RBF SVM, HistGradientBoosting, class-balanced logistic regression, and a nearest-prototype baseline. The hierarchical variant predicts Correct vs Wrong first and then the error type, and is scored against the flat three-class task.

## Results

Three-class task, mean ± SD over the 20 folds (`src/summary_mean_sd.csv`):

| Model | Accuracy | Balanced accuracy | Macro-F1 |
|---|---|---|---|
| ET_balanced | 0.845 ± 0.044 | 0.822 ± 0.048 | 0.834 ± 0.047 |
| ET_plain | 0.840 ± 0.047 | 0.819 ± 0.046 | 0.829 ± 0.050 |
| ET_error1_cost | 0.837 ± 0.055 | 0.815 ± 0.053 | 0.827 ± 0.055 |
| HGB | 0.828 ± 0.046 | 0.811 ± 0.046 | 0.819 ± 0.048 |
| RF_balanced | 0.814 ± 0.053 | 0.818 ± 0.047 | 0.812 ± 0.049 |
| SVM_RBF | 0.795 ± 0.070 | 0.804 ± 0.073 | 0.793 ± 0.071 |
| LogReg_balanced | 0.677 ± 0.045 | 0.703 ± 0.055 | 0.677 ± 0.045 |
| Prototype | 0.591 ± 0.046 | 0.617 ± 0.057 | 0.594 ± 0.048 |

Class-balanced ExtraTrees is the strongest of the eight, and the margin over plain ExtraTrees is small. Costing Error-1 mistakes does not buy accuracy back: the error sits in the representation, not in the loss. The prototype baseline shows how much of the signal is simple class geometry.

Per-fold confusion matrices are in `src/confusion_matrices.csv` (three classes, 20 folds). Error-1 is the class the models lose; the sibling repository `error1-clustering-task-restructuring` takes that finding apart and tests whether regrouping the task fixes it.

## Run

```bash
pip install -r requirements.txt
python src/run_correct_wrong_hierarchical.py
```

The script expects the feature matrix and the fold assignment from the master's pipeline. Point `KNEEPAD_ROOT` at the folder that holds them; the default is `./kneepad_data` next to the script, and nothing else in the code assumes a machine-specific path.

XGBoost is used when it is installed and skipped when it is not.

## Tests

```bash
python -m pytest -q
```

Five tests keep the published tables honest: the script parses and reads `KNEEPAD_ROOT` without hardcoding a home directory, the summary table holds the eight models with every metric inside [0, 1], the confusion tables hold 8 models x 20 folds x 3 classes, and the class-balanced ExtraTrees model is the one the README names as strongest. CI runs them on every push.

## Note on the data

The raw KneE-PAD recordings and the derived feature matrix are not redistributed here. Only the code and the derived result tables are published.
