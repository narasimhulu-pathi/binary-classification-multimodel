import numpy as np
import pytest

from src.data.loader import load_data, split_data
from src.evaluation.metrics import evaluate_model
from src.models import MODEL_FACTORIES


@pytest.fixture(scope="module")
def splits(sample_csv):
    return split_data(load_data(sample_csv))


@pytest.mark.parametrize("name", list(MODEL_FACTORIES))
def test_factory_trains_and_evaluates(name, splits):
    X_train, X_test, y_train, y_test = splits
    pipeline = MODEL_FACTORIES[name]()
    pipeline.fit(X_train, y_train)

    output = evaluate_model(name, pipeline, X_test, y_test)

    assert output["Model Name"] == name
    assert 0 <= output["Accuracy"] <= 1
    assert 0 <= output["AUC"] <= 1
    assert output["confusion_matrix"].sum() == len(y_test)
    assert len(output["y_proba"]) == len(y_test)


def test_factories_do_not_share_preprocessors():
    first = MODEL_FACTORIES["Logistic Regression"]()
    second = MODEL_FACTORIES["Logistic Regression"]()
    assert first.named_steps["prep"] is not second.named_steps["prep"]


def test_predicts_unseen_categories(splits):
    X_train, X_test, y_train, _ = splits
    pipeline = MODEL_FACTORIES["Logistic Regression"]().fit(X_train, y_train)

    X_new = X_test.head(3).copy()
    X_new["native_country"] = "Atlantis"
    X_new["workclass"] = np.nan

    assert len(pipeline.predict(X_new)) == 3


def test_evaluate_handles_single_class_labels(splits):
    X_train, X_test, y_train, y_test = splits
    pipeline = MODEL_FACTORIES["Logistic Regression"]().fit(X_train, y_train)

    negatives = y_test == 0
    output = evaluate_model("LR", pipeline, X_test[negatives], y_test[negatives])

    assert not output["has_both_classes"]
    assert np.isnan(output["AUC"])
    assert "<=50K" in output["classification_report"]
