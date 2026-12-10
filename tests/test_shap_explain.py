import numpy as np
import pandas as pd
import pytest
import shap

from config.settings import EXPLAIN_BACKGROUND_SIZE, FEATURE_COLUMNS
from src.data.loader import load_data
from src.explainability.report import main
from src.explainability.shap_explain import (
    agreement, explain, mean_abs_shap, reference_rows
)
from src.models import MODEL_FACTORIES, load_model

MODEL_NAMES = list(MODEL_FACTORIES)


@pytest.fixture(scope="module")
def data(sample_csv):
    return load_data(sample_csv)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_shap_is_over_original_features_and_additive(name, data):
    pipeline = load_model(name)
    X = data[FEATURE_COLUMNS].iloc[:5]

    exp = explain(pipeline, X, data[FEATURE_COLUMNS].iloc[5:25])

    assert list(exp.feature_names) == FEATURE_COLUMNS
    assert exp.values.shape == (5, len(FEATURE_COLUMNS))
    np.testing.assert_allclose(
        exp.base_values + exp.values.sum(axis=1), pipeline.predict_proba(X)[:, 1], atol=0.02
    )


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_shap_handles_tiny_upload_unseen_category_and_missing_values(name, data):
    X = data[FEATURE_COLUMNS].iloc[:3].copy()
    X.iloc[0, X.columns.get_loc("occupation")] = "Astronaut"
    X.iloc[1, X.columns.get_loc("age")] = np.nan
    X.iloc[2, X.columns.get_loc("workclass")] = np.nan

    exp = explain(load_model(name), X, X)

    assert exp.values.shape == (3, len(FEATURE_COLUMNS))
    assert np.isfinite(exp.values).all()


def test_mean_abs_shap_and_agreement():
    exp = shap.Explanation(
        values=np.array([[1.0, -3.0] + [0.0] * 12, [-1.0, 1.0] + [0.0] * 12]),
        base_values=np.zeros(2), feature_names=FEATURE_COLUMNS
    )
    imp = mean_abs_shap(exp)
    assert imp.index[0] == FEATURE_COLUMNS[1] and imp.iloc[0] == 2.0

    ranks = pd.Series(range(14), index=FEATURE_COLUMNS, dtype=float)
    assert agreement(ranks, ranks * 10) == pytest.approx(1.0)
    assert agreement(ranks, -ranks) == pytest.approx(-1.0)
    assert np.isnan(agreement(ranks, ranks * 0))


def test_shap_handles_categorical_column_that_is_entirely_missing(data):
    X = data[FEATURE_COLUMNS].iloc[:3].copy()
    X["workclass"] = np.nan

    exp = explain(load_model("Logistic Regression"), X, X)

    assert np.isfinite(exp.values).all()


def test_report_prints_shap_and_agreement(sample_csv, capsys):
    assert main([str(sample_csv), "--models", "Logistic Regression"]) == 0

    out = capsys.readouterr().out
    assert "Mean |SHAP| (average contribution to P(>50K))" in out
    assert "SHAP vs permutation agreement (Spearman rank correlation)" in out


def test_report_shows_agreement_as_na_without_permutation(data, tmp_path, capsys):
    path = tmp_path / "one_class.csv"
    data[data["income"] == 1].assign(income=">50K").to_csv(path, index=False)

    assert main([str(path), "--models", "Logistic Regression"]) == 0

    out = capsys.readouterr().out
    assert "Mean |SHAP|" in out
    assert "n/a" in out


def test_report_saves_plots(sample_csv, tmp_path):
    args = [str(sample_csv), "--models", "Logistic Regression", "--out", str(tmp_path), "--row", "1"]
    assert main(args) == 0

    assert (tmp_path / "logistic_regression_beeswarm.png").exists()
    assert (tmp_path / "logistic_regression_row1_waterfall.png").exists()


@pytest.mark.parametrize("row", ["0", "100000"])
def test_report_rejects_out_of_range_row(sample_csv, tmp_path, row, capsys):
    with pytest.raises(SystemExit) as exc:
        main([str(sample_csv), "--models", "Logistic Regression", "--out", str(tmp_path), "--row", row])

    assert exc.value.code == 2
    assert "--row must be between 1 and" in capsys.readouterr().err


def test_report_requires_out_for_row(sample_csv, capsys):
    with pytest.raises(SystemExit) as exc:
        main([str(sample_csv), "--models", "Logistic Regression", "--row", "1"])

    assert exc.value.code == 2
    assert "--row requires --out" in capsys.readouterr().err


def test_shap_is_reproducible(data):
    pipeline = load_model("XGBoost")
    X, background = data[FEATURE_COLUMNS].iloc[:10], data[FEATURE_COLUMNS].iloc[10:30]

    np.testing.assert_array_equal(
        explain(pipeline, X, background).values, explain(pipeline, X, background).values
    )


def test_reference_rows_are_a_fixed_holdout_sample():
    a, b = reference_rows(), reference_rows()

    pd.testing.assert_frame_equal(a, b)
    assert len(a) == EXPLAIN_BACKGROUND_SIZE
    assert list(a.columns) == FEATURE_COLUMNS


def test_report_explains_single_row_upload_against_holdout(data, tmp_path, capsys):
    path = tmp_path / "one_row.csv"
    data.iloc[:1].assign(income=">50K" if data["income"].iloc[0] else "<=50K").to_csv(path, index=False)

    assert main([str(path), "--models", "Logistic Regression"]) == 0

    out = capsys.readouterr().out
    shap_table = out.split("Mean |SHAP|")[1].split("SHAP vs permutation")[0]
    assert any(float(v) > 0 for v in shap_table.split() if v.replace(".", "").isdigit())
    assert "reference rows" not in out


def test_report_rejects_unwritable_out(sample_csv, tmp_path, capsys):
    not_a_dir = tmp_path / "file.txt"
    not_a_dir.write_text("x")

    assert main([str(sample_csv), "--models", "Logistic Regression", "--out", str(not_a_dir)]) == 1
    assert "Cannot write plots" in capsys.readouterr().err
