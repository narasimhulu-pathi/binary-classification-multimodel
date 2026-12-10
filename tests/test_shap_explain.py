import numpy as np
import pandas as pd
import pytest
import shap

from config.settings import FEATURE_COLUMNS
from src.data.loader import load_data
from src.explainability.shap_explain import agreement, explain, mean_abs_shap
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
