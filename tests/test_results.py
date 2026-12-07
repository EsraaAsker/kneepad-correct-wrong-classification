"""Guards the published result tables and the script contract."""

import ast
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
METRICS = ["accuracy", "balanced_accuracy", "macro_f1"]
CLASSES = ["Correct", "Error-1", "Error-2"]


def test_script_parses_and_reads_the_root_from_the_environment():
    path = SRC / "run_correct_wrong_hierarchical.py"
    text = path.read_text()
    ast.parse(text, filename=str(path))
    assert "KNEEPAD_ROOT" in text
    assert "/home/" not in text, "the script must not hardcode a home directory"


def test_summary_holds_eight_models_with_metrics_in_range():
    df = pd.read_csv(SRC / "summary_mean_sd.csv", header=[0, 1], index_col=0)
    assert len(df) == 8
    for metric in METRICS:
        assert (metric, "mean") in df.columns
        assert df[(metric, "mean")].between(0, 1).all()
        assert (df[(metric, "std")] >= 0).all()


def test_confusions_cover_every_model_and_fold():
    df = pd.read_csv(SRC / "confusion_matrices.csv")
    assert set(CLASSES).issubset(df.columns)
    assert df.groupby(["method", "fold"]).ngroups == 160, "8 models x 20 folds"
    assert (df[CLASSES].sum(axis=1) > 0).all()


def test_balanced_extratrees_is_the_reported_best_model():
    df = pd.read_csv(SRC / "summary_mean_sd.csv", header=[0, 1], index_col=0)
    best = df[("balanced_accuracy", "mean")].idxmax()
    assert best == "ET_balanced", "the README names ET_balanced as the strongest of the eight"


def test_error1_is_the_hardest_class():
    df = pd.read_csv(SRC / "confusion_matrices.csv")
    matrix = df.groupby("true_class")[CLASSES].sum().reindex(CLASSES).fillna(0)
    recall = {label: matrix.loc[label, label] / matrix.loc[label].sum() for label in CLASSES}
    assert recall["Error-1"] < recall["Correct"]
    assert recall["Error-1"] < recall["Error-2"]
