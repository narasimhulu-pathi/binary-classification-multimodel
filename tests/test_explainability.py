import pandas as pd
import pytest

from config.settings import FEATURE_COLUMNS, TARGET_COLUMN
from src.data.loader import load_data
from src.explainability.permutation import permutation_importances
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
