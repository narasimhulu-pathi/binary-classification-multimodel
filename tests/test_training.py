import pandas as pd

from config.settings import HOLDOUT_FILE
from src.data.loader import load_data, split_data
from src.evaluation.metrics import evaluate_model
from src.models import MODEL_FACTORIES, load_metadata, load_model, runtime_versions
from src.training.train import train


def test_train_saves_artifacts_and_independent_holdout(sample_csv, tmp_path):
    names = ["Logistic Regression", "Naive Bayes (Gaussian)"]
    results = train(sample_csv, tmp_path, model_names=names)

    assert set(results) == set(names)

    metadata = load_metadata(tmp_path)
    assert metadata["train_rows"] + metadata["holdout_rows"] == 300
    assert metadata["holdout_metrics"] == results

    # Holdout is uploadable through the normal loader and disjoint from training
    holdout = load_data(tmp_path / HOLDOUT_FILE)
    X_train, X_test, _, y_test = split_data(load_data(sample_csv))
    assert X_train.index.intersection(X_test.index).empty
    pd.testing.assert_frame_equal(holdout.drop(columns="income"), X_test.reset_index(drop=True))
    assert holdout["income"].tolist() == y_test.tolist()

    # A reloaded model reproduces the metrics recorded at training time
    for name in names:
        model = load_model(name, tmp_path)
        output = evaluate_model(name, model, holdout.drop(columns="income"), holdout["income"])
        assert round(output["AUC"], 4) == results[name]["AUC"]


def test_bundled_artifacts_cover_every_model():
    for name in MODEL_FACTORIES:
        assert load_model(name) is not None
    assert load_metadata() is not None


def test_headerless_training_data_exports_aligned_holdout(sample_csv, tmp_path):
    headerless = tmp_path / "headerless.csv"
    raw = pd.read_csv(sample_csv)
    raw.to_csv(headerless, index=False, header=False)

    train(headerless, tmp_path / "artifacts", model_names=["Logistic Regression"])

    # No record is lost to header detection and holdout rows map to the original data
    metadata = load_metadata(tmp_path / "artifacts")
    assert metadata["train_rows"] + metadata["holdout_rows"] == len(raw)

    holdout = load_data(tmp_path / "artifacts" / HOLDOUT_FILE)
    _, X_test, _, y_test = split_data(load_data(headerless))
    pd.testing.assert_frame_equal(holdout.drop(columns="income"), X_test.reset_index(drop=True))
    assert holdout["income"].tolist() == y_test.tolist()


def test_training_records_runtime_versions(sample_csv, tmp_path):
    train(sample_csv, tmp_path, model_names=["Logistic Regression"])

    assert load_metadata(tmp_path)["versions"] == runtime_versions()
