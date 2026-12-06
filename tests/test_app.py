import io
from pathlib import Path

import pytest
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest

from config.settings import ARTIFACTS_DIR, HOLDOUT_FILE
from src.models import MODEL_FACTORIES, load_metadata

APP_PATH = str(Path(__file__).parent.parent / "app.py")
RUN_BUTTON = "Run Selected Models for Comparison"


def run_app(monkeypatch, upload=None):
    """Run the app with the sidebar uploader returning `upload` (AppTest has no uploader support)."""
    monkeypatch.setattr(
        DeltaGenerator, "file_uploader",
        lambda self, *args, **kwargs: io.BytesIO(upload) if upload is not None else None
    )
    return AppTest.from_file(APP_PATH, default_timeout=60).run()


@pytest.fixture(scope="module")
def holdout_bytes():
    return (ARTIFACTS_DIR / HOLDOUT_FILE).read_bytes()


def click_run(at):
    next(b for b in at.button if b.label == RUN_BUTTON).click().run()
    assert not at.exception
    return at


def test_app_starts_in_inference_mode(monkeypatch):
    at = run_app(monkeypatch)

    assert not at.exception
    assert not at.error
    # Nothing is trained or evaluated until a labelled test CSV is uploaded
    assert len(at.button) == 0
    assert "Upload a labelled test CSV" in at.info[0].value


def test_app_reports_missing_artifacts(monkeypatch):
    monkeypatch.setattr("src.models.load_metadata", lambda *args, **kwargs: None)
    at = run_app(monkeypatch)

    assert not at.exception
    assert "No trained models found" in at.error[0].value
    assert len(at.sidebar.toggle) == 0


def test_app_rejects_invalid_csv(monkeypatch):
    at = run_app(monkeypatch, upload=b"1,2,3\n4,5,6\n")

    assert not at.exception
    assert "Invalid CSV" in at.sidebar.error[0].value
    assert len(at.button) == 0


def test_app_evaluates_holdout_without_retraining(monkeypatch, holdout_bytes):
    def no_training(*args, **kwargs):
        raise AssertionError("the app must not train models")

    for factory in MODEL_FACTORIES:
        monkeypatch.setitem(MODEL_FACTORIES, factory, no_training)

    at = run_app(monkeypatch, upload=holdout_bytes)
    assert "Loaded 6513 test rows" in at.sidebar.success[0].value

    click_run(at)

    results = at.dataframe[0].value
    assert results["Model"].tolist() == list(MODEL_FACTORIES)

    # Metrics match those recorded on the same holdout at training time
    expected = load_metadata()["holdout_metrics"]
    for _, row in results.iterrows():
        assert round(row["AUC"], 4) == expected[row["Model"]]["AUC"]

    assert len(at.expander) == len(MODEL_FACTORIES)


def test_app_evaluates_only_selected_models(monkeypatch, holdout_bytes):
    at = run_app(monkeypatch, upload=holdout_bytes)
    at.sidebar.checkbox(key="select_all").uncheck().run()
    at.sidebar.toggle(key="XGBoost").set_value(True).run()

    click_run(at)

    assert at.dataframe[0].value["Model"].tolist() == ["XGBoost"]


def test_app_falls_back_to_all_models_when_none_selected(monkeypatch, holdout_bytes):
    at = run_app(monkeypatch, upload=holdout_bytes)
    at.sidebar.checkbox(key="select_all").uncheck().run()

    assert not at.exception
    assert "all models will be evaluated" in at.sidebar.warning[0].value
    click_run(at)

    assert at.dataframe[0].value["Model"].tolist() == list(MODEL_FACTORIES)
