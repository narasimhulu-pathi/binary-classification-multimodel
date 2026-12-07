import numpy as np
import pytest

from src.data.loader import load_data, split_data
from src.evaluation.metrics import evaluate_model
from src.models import MODEL_FACTORIES, check_artifact_versions, load_metadata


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


RUNTIME = {"python": "3.12.0", "scikit-learn": "1.8.0", "xgboost": "3.1.3", "numpy": "2.4.1", "joblib": "1.5.3"}


def test_versions_match_on_major_minor():
    trained = {**RUNTIME, "scikit-learn": "1.8.2", "python": "3.12.7"}
    assert check_artifact_versions({"versions": trained}, RUNTIME) == ([], [])


def test_model_library_mismatch_is_an_error():
    trained = {**RUNTIME, "scikit-learn": "1.7.2", "xgboost": "2.1.0"}
    errors, warnings = check_artifact_versions({"versions": trained}, RUNTIME)

    assert errors == [
        "scikit-learn: trained with 1.7.2, running 1.8.0",
        "xgboost: trained with 2.1.0, running 3.1.3"
    ]
    assert warnings == []


def test_other_mismatches_are_warnings():
    trained = {**RUNTIME, "python": "3.11.9", "numpy": "1.26.4"}
    errors, warnings = check_artifact_versions({"versions": trained}, RUNTIME)

    assert errors == []
    assert warnings == [
        "python: trained with 3.11.9, running 3.12.0",
        "numpy: trained with 1.26.4, running 2.4.1"
    ]


def test_legacy_metadata_checks_sklearn_version():
    errors, _ = check_artifact_versions({"sklearn_version": "1.6.1"}, RUNTIME)
    assert errors == ["scikit-learn: trained with 1.6.1, running 1.8.0"]


def test_bundled_artifacts_match_installed_versions():
    errors, _ = check_artifact_versions(load_metadata())
    assert errors == []
