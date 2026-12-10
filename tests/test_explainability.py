import pandas as pd
import pytest

from config.settings import FEATURE_COLUMNS, TARGET_COLUMN
from src.data.loader import load_data
from src.explainability.permutation import permutation_importances
from src.explainability.report import importance_table, main
from src.explainability.sampling import sample_rows
from src.models import MODEL_FACTORIES, load_model

MODEL_NAMES = list(MODEL_FACTORIES)


@pytest.fixture(scope="module")
def data(sample_csv):
    return load_data(sample_csv)


def test_sample_rows_is_seeded_and_capped(data):
    assert sample_rows(data, 10).index.equals(sample_rows(data, 10).index)
    assert len(sample_rows(data, 10)) == 10
    assert len(sample_rows(data.iloc[:3], 10)) == 3


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_permutation_importance_covers_original_features(name, data):
    result = permutation_importances(load_model(name), data[FEATURE_COLUMNS], data[TARGET_COLUMN])

    assert sorted(result.index) == sorted(FEATURE_COLUMNS)
    assert list(result.columns) == ["importance_mean", "importance_std"]
    assert result["importance_mean"].is_monotonic_decreasing


def test_permutation_importance_is_reproducible(data):
    pipeline = load_model("Logistic Regression")
    X, y = data[FEATURE_COLUMNS], data[TARGET_COLUMN]

    pd.testing.assert_frame_equal(
        permutation_importances(pipeline, X, y),
        permutation_importances(pipeline, X, y)
    )


def test_permutation_importance_rejects_single_class(data):
    one_class = data[data[TARGET_COLUMN] == 1]

    with pytest.raises(ValueError, match="both income classes"):
        permutation_importances(
            load_model("Logistic Regression"), one_class[FEATURE_COLUMNS], one_class[TARGET_COLUMN]
        )


def test_importance_table_orders_features_by_mean():
    a = pd.Series(range(14), index=FEATURE_COLUMNS, dtype=float)
    table = importance_table({"A": a, "B": a})

    assert list(table.columns) == ["A", "B"]
    assert table.index[0] == FEATURE_COLUMNS[-1]


def test_report_prints_permutation_table(sample_csv, capsys):
    assert main([str(sample_csv), "--models", "Logistic Regression", "XGBoost"]) == 0

    out = capsys.readouterr().out
    assert "Permutation importance (drop in ROC AUC" in out
    assert "Logistic Regression" in out and "XGBoost" in out
    assert all(f in out for f in FEATURE_COLUMNS)
    assert "cat__" not in out and "num__" not in out


def test_report_skips_permutation_on_single_class(data, tmp_path, capsys):
    path = tmp_path / "one_class.csv"
    one_class = data[data[TARGET_COLUMN] == 1].assign(**{TARGET_COLUMN: ">50K"})
    one_class.to_csv(path, index=False)

    assert main([str(path), "--models", "Logistic Regression"]) == 0
    assert "both income classes" in capsys.readouterr().out


def test_report_rejects_invalid_csv(tmp_path, capsys):
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n")

    assert main([str(bad)]) == 1
    assert "Invalid CSV" in capsys.readouterr().err


def test_report_rejects_missing_file(tmp_path, capsys):
    assert main([str(tmp_path / "missing.csv")]) == 1
    assert "Cannot read CSV" in capsys.readouterr().err


def test_report_does_not_hide_unrelated_errors(sample_csv, monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("incompatible model")

    monkeypatch.setattr("src.explainability.report.permutation_importances", broken)

    with pytest.raises(ValueError, match="incompatible model"):
        main([str(sample_csv), "--models", "Logistic Regression"])
