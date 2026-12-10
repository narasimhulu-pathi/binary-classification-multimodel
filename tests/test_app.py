import io
from pathlib import Path

import os
import shutil

import pandas as pd
import pytest
import streamlit as st
from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest

from config.settings import ARTIFACTS_DIR, HOLDOUT_FILE
from src.data.loader import load_data
from src.models import MODEL_FACTORIES, load_metadata, model_filename

APP_PATH = str(Path(__file__).parent.parent / "app.py")
RUN_BUTTON = "Run Selected Models for Comparison"
EXPLAIN_BUTTON = "Explain selected models"
EXPLAIN_ROW_BUTTON = "Explain this row"
MODEL_NAMES = list(MODEL_FACTORIES)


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


def test_app_stops_on_incompatible_artifacts(monkeypatch):
    runtime = {**load_metadata()["versions"], "scikit-learn": "0.24.2"}
    monkeypatch.setattr("src.models.runtime_versions", lambda: runtime)
    at = run_app(monkeypatch)

    assert not at.exception
    assert "incompatible with this environment" in at.error[0].value
    assert "scikit-learn: trained with" in at.error[0].value
    assert len(at.sidebar.toggle) == 0


def test_app_warns_on_minor_environment_drift(monkeypatch):
    runtime = {**load_metadata()["versions"], "python": "3.99.0"}
    monkeypatch.setattr("src.models.runtime_versions", lambda: runtime)
    at = run_app(monkeypatch)

    assert not at.exception
    assert not at.error
    assert "python: trained with" in at.warning[0].value
    assert len(at.sidebar.toggle) == len(MODEL_FACTORIES)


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

    # One diagnostics expander per model plus the predictions expander
    assert len(at.expander) == len(MODEL_FACTORIES) + 1
    reports = [c.value for c in at.code]
    assert len(reports) == len(MODEL_FACTORIES)
    assert all(">50K" in r for r in reports)

    predictions = at.dataframe[1].value
    assert len(predictions) == 6513
    assert predictions["actual_income"].isin(["<=50K", ">50K"]).all()
    assert predictions["XGBoost – predicted"].isin(["<=50K", ">50K"]).all()
    assert predictions["XGBoost – P(>50K)"].between(0, 1).all()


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


def test_app_rejects_unreadable_file(monkeypatch):
    at = run_app(monkeypatch, upload=b"\xff\xfe\x00\x81binary\x00data")

    assert not at.exception
    assert "Invalid CSV" in at.sidebar.error[0].value


def test_app_handles_single_class_upload(monkeypatch, holdout_bytes):
    holdout = pd.read_csv(io.BytesIO(holdout_bytes))
    negatives = holdout[holdout["income"] == "<=50K"].head(50)

    at = run_app(monkeypatch, upload=negatives.to_csv(index=False).encode())
    click_run(at)

    assert "only one income class" in at.warning[0].value
    assert at.dataframe[0].value["AUC"].isna().all()


def test_retrained_artifact_is_reloaded(monkeypatch, tmp_path, holdout_bytes):
    import src.models

    artifact = tmp_path / model_filename("XGBoost")
    shutil.copy(ARTIFACTS_DIR / artifact.name, artifact)
    monkeypatch.setattr("config.settings.ARTIFACTS_DIR", tmp_path)

    loads = []
    real_load_model = src.models.load_model

    def counting_load_model(name, artifacts_dir=tmp_path):
        loads.append(name)
        return real_load_model(name, artifacts_dir)

    monkeypatch.setattr("src.models.load_model", counting_load_model)
    st.cache_resource.clear()

    def evaluate_xgboost():
        at = run_app(monkeypatch, upload=holdout_bytes)
        at.sidebar.checkbox(key="select_all").uncheck().run()
        at.sidebar.toggle(key="XGBoost").set_value(True).run()
        click_run(at)

    evaluate_xgboost()
    evaluate_xgboost()
    assert loads == ["XGBoost"]  # cached between runs

    # Simulate retraining by updating the artifact's modification time
    mtime = artifact.stat().st_mtime + 10
    os.utime(artifact, (mtime, mtime))
    evaluate_xgboost()
    assert loads == ["XGBoost", "XGBoost"]


def click(at, label):
    next(b for b in at.button if b.label == label).click().run(timeout=180)
    assert not at.exception
    return at


def select_only(at, names):
    for name in MODEL_NAMES:
        at.sidebar.toggle(key=name).set_value(name in names)
    return at.run()


def single_class_upload(holdout_bytes):
    holdout = pd.read_csv(io.BytesIO(holdout_bytes))
    return holdout[holdout["income"] == "<=50K"].head(50).to_csv(index=False).encode()


def test_explainability_tab_renders(monkeypatch, holdout_bytes):
    at = run_app(monkeypatch, upload=holdout_bytes)
    assert [t.label for t in at.tabs] == ["Model comparison", "Explainability"]

    at = click(select_only(at, ["Logistic Regression", "XGBoost"]), EXPLAIN_BUTTON)

    headings = {s.value for s in at.subheader}
    assert {"Feature importance by model", "Cross-model comparison"} <= headings
    assert len(at.expander) == 2


def test_explainability_runs_nothing_until_clicked(monkeypatch, holdout_bytes):
    import src.explainability.shap_explain

    def no_explaining(*args, **kwargs):
        raise AssertionError("explanations must wait for a click")

    monkeypatch.setattr(src.explainability.shap_explain, "explain", no_explaining)
    at = run_app(monkeypatch, upload=holdout_bytes)

    assert not at.exception
    assert "Explain a single prediction" in {s.value for s in at.subheader}


def test_explainability_on_single_class_upload(monkeypatch, holdout_bytes):
    at = run_app(monkeypatch, upload=single_class_upload(holdout_bytes))
    at = click(select_only(at, ["Logistic Regression"]), EXPLAIN_BUTTON)

    assert any("both income classes" in m.value for m in at.info)
    assert "Cross-model comparison" in {s.value for s in at.subheader}


def test_row_picker_is_bounded_to_upload(monkeypatch, holdout_bytes):
    at = run_app(monkeypatch, upload=holdout_bytes)

    picker = at.number_input(key="explain_row")
    assert picker.min == 1
    assert picker.max == len(load_data(io.BytesIO(holdout_bytes)))


def test_single_row_explanation(monkeypatch, holdout_bytes):
    at = run_app(monkeypatch, upload=holdout_bytes)
    at.selectbox(key="explain_model").set_value("XGBoost")
    at.number_input(key="explain_row").set_value(3)
    at = click(at.run(), EXPLAIN_ROW_BUTTON)

    assert any("Row 3" in m.value and "P(>50K)" in m.value for m in at.markdown)


def comparison_shown(at):
    return any("Model comparison completed" in s.value for s in at.success)


def test_comparison_survives_explaining(monkeypatch, holdout_bytes):
    at = select_only(run_app(monkeypatch, upload=holdout_bytes), ["Logistic Regression"])
    at = click(at, RUN_BUTTON)
    at = click(at, EXPLAIN_BUTTON)

    assert comparison_shown(at)
    assert {"Feature importance by model", "Cross-model comparison"} <= {s.value for s in at.subheader}


def test_global_explanation_survives_row_explanation(monkeypatch, holdout_bytes):
    at = select_only(run_app(monkeypatch, upload=holdout_bytes), ["Logistic Regression"])
    at = click(at, EXPLAIN_BUTTON)
    at = click(at, EXPLAIN_ROW_BUTTON)

    assert len(at.expander) == 1
    assert any("Row 1" in m.value for m in at.markdown)


def test_row_explanation_follows_picker_after_first_click(monkeypatch, holdout_bytes):
    at = select_only(run_app(monkeypatch, upload=holdout_bytes), ["Logistic Regression"])
    at = click(at, EXPLAIN_ROW_BUTTON)
    at.number_input(key="explain_row").set_value(7).run()

    assert not at.exception
    assert any("Row 7" in m.value for m in at.markdown)


def test_changing_selected_models_clears_results(monkeypatch, holdout_bytes):
    at = select_only(run_app(monkeypatch, upload=holdout_bytes), ["Logistic Regression"])
    at = click(at, RUN_BUTTON)
    at = select_only(at, ["Logistic Regression", "XGBoost"])

    assert not comparison_shown(at)


def test_new_upload_clears_results(monkeypatch, holdout_bytes):
    upload = {"bytes": holdout_bytes}
    monkeypatch.setattr(
        DeltaGenerator, "file_uploader", lambda self, *args, **kwargs: io.BytesIO(upload["bytes"])
    )
    at = select_only(AppTest.from_file(APP_PATH, default_timeout=60).run(), ["Logistic Regression"])
    at = click(at, RUN_BUTTON)

    upload["bytes"] = single_class_upload(holdout_bytes)
    at.run()

    assert not comparison_shown(at)
