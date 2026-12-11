from datetime import datetime

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

import shap

from config.settings import (
    ARTIFACTS_DIR, EXPLAIN_SAMPLE_SIZE, FEATURE_COLUMNS, PERMUTATION_SAMPLE_SIZE, TARGET_COLUMN
)
from src.data.loader import load_data
from src.data.validation import DataValidationError
from src.evaluation.metrics import CLASS_NAMES, evaluate_model
from src.explainability.permutation import permutation_importances
from src.explainability.report import importance_table
from src.explainability.sampling import sample_rows
from src.explainability.shap_explain import agreement, explain, mean_abs_shap, reference_rows
from src.models import (
    MODEL_FACTORIES, check_artifact_versions, load_metadata, load_model, model_filename
)

# Page config
st.set_page_config(
    page_title="Adult Income – Model Comparison",
    layout="wide"
)

st.title("Adult Income Dataset – ML Classification Models Comparison")
st.caption("Evaluate pre-trained classification models on your own labelled test data")

MODEL_NAMES = list(MODEL_FACTORIES.keys())


# Caching (important): fitted pipelines are loaded once and only used for prediction


@st.cache_resource
def get_trained_model(name, modified_time):
    # modified_time is part of the cache key so retrained artifacts are reloaded
    return load_model(name)


def model_mtime(name):
    path = ARTIFACTS_DIR / model_filename(name)
    return path.stat().st_mtime if path.exists() else None


def trained_model(name):
    return get_trained_model(name, model_mtime(name))


# Evaluations and explanations are cached per model artifact and data, so showing them again is instant


@st.cache_data(show_spinner=False)
def get_evaluation(name, modified_time, X, y):
    return evaluate_model(name, trained_model(name), X, y)


@st.cache_data(show_spinner=False)
def get_permutation_importance(name, modified_time, X, y):
    return permutation_importances(trained_model(name), X, y)["importance_mean"]


@st.cache_data(show_spinner=False)
def get_shap_explanation(name, modified_time, X):
    return explain(trained_model(name), X, reference_rows())


def show_shap_plot(plot, explanation):
    plt.figure()
    plot(explanation, max_display=len(FEATURE_COLUMNS), show=False)
    st.pyplot(plt.gcf())
    plt.close("all")


metadata = load_metadata()
if metadata is None:
    st.error("No trained models found. Run `python -m src.training.train` to generate the model artifacts.")
    st.stop()

version_errors, version_warnings = check_artifact_versions(metadata)
if version_errors:
    st.error(
        "The trained models are incompatible with this environment:\n\n"
        + "\n".join(f"- {e}" for e in version_errors)
        + "\n\nInstall the versions pinned in `requirements.txt`, "
          "or retrain with `python -m src.training.train` in this environment."
    )
    st.stop()

for warning in version_warnings:
    st.warning(f"Version differs from training environment – {warning}")

trained_with = ", ".join(
    f"{package} {version}" for package, version in metadata.get("versions", {}).items()
)
st.caption(
    f"Models trained on {metadata['train_rows']} rows at {metadata['trained_at']}"
    + (f" ({trained_with})" if trained_with else "")
)


# Sidebar – Fancy selector
st.sidebar.markdown("Model Playground")
st.sidebar.caption("Toggle models to include/exclude")
st.sidebar.divider()

# Session state initialization
if "select_all" not in st.session_state:
    st.session_state.select_all = True

for name in MODEL_NAMES:
    if name not in st.session_state:
        st.session_state[name] = True  # each toggle


# Select All checkbox (derived state)
def on_select_all_change():
    for name in MODEL_NAMES:
        st.session_state[name] = st.session_state.select_all


# Compute select_all from individual toggles
all_selected = all(st.session_state[name] for name in MODEL_NAMES)
st.session_state.select_all = all_selected

st.sidebar.checkbox(
    "Select all models",
    key="select_all",
    on_change=on_select_all_change
)

# Individual toggles (ordered)
selected_models = []

for name in MODEL_NAMES:
    st.sidebar.toggle(name, key=name)
    if st.session_state[name]:
        selected_models.append(name)

# Safety fallback: none selected → evaluate all
# (widget state can't be modified once the toggles are rendered)
if not selected_models:
    st.sidebar.warning("No models selected – all models will be evaluated")
    selected_models = MODEL_NAMES.copy()

# File upload section
uploaded_file = st.sidebar.file_uploader(
    "Upload a labelled CSV file for testing",
    type=["csv"],
    help="Use artifacts/holdout_test.csv to reproduce the reported results. "
         "A header row is optional; columns must be in this order: "
         + ", ".join(FEATURE_COLUMNS + [TARGET_COLUMN])
)

test_df = None
if uploaded_file:
    try:
        test_df = load_data(uploaded_file)
        st.sidebar.success(f"Loaded {len(test_df)} test rows")
    except DataValidationError as e:
        st.sidebar.error(f"Invalid CSV: {e}")

# Run models
if test_df is None:
    st.info("👈 Upload a labelled test CSV, select models in the sidebar, then run the comparison")
    st.stop()

# Buttons are only true for one rerun, so each section remembers that it was
# requested and keeps rendering (from cache) until the data or models change
RESULT_FLAGS = ("show_comparison", "show_explanations", "show_row_explanation")

inputs = (int(pd.util.hash_pandas_object(test_df).sum()), tuple(selected_models))
if st.session_state.get("results_for") != inputs:
    st.session_state.results_for = inputs
    for flag in RESULT_FLAGS:
        st.session_state[flag] = False


def request(flag):
    st.session_state[flag] = True


tab_compare, tab_explain = st.tabs(["Model comparison", "Explainability"])

with tab_compare:
    st.button("Run Selected Models for Comparison", on_click=request, args=("show_comparison",))

    if st.session_state.show_comparison:

        with st.spinner("Evaluating trained models..."):

            X_test = test_df[FEATURE_COLUMNS]
            y_test = test_df[TARGET_COLUMN]

            results = []
            model_outputs = {}

            for name in selected_models:
                output = get_evaluation(name, model_mtime(name), X_test, y_test)

                model_outputs[name] = output

                results.append({
                    "Model": output["Model Name"],
                    "Accuracy": output["Accuracy"],
                    "AUC": output["AUC"],
                    "Precision": output["Precision"],
                    "F1": output["F1"],
                    "Recall": output["Recall"],
                    "MCC": output["MCC"]
                })

            df_results = (
                pd.DataFrame(results)
                # .sort_values("AUC", ascending=False)
                # .reset_index(drop=True)
            )

        st.success("Model comparison completed")

        if y_test.nunique() < 2:
            st.warning(
                "The uploaded file contains only one income class, "
                "so AUC and ROC curves cannot be computed."
            )

        # Comparison table
        st.markdown("Models Comparison Table")

        # Add serial number column starting from 1
        df_display = df_results.copy()
        df_display.insert(0, "S.No", range(1, len(df_display) + 1))

        numeric_cols = df_display.select_dtypes(include="number").columns

        st.dataframe(
            df_display.style.format(
                {c: "{:.4f}" for c in numeric_cols if c != "S.No"},
                na_rep="n/a"
            ),
            width="stretch",
            hide_index=True
        )

        # Download CSV
        csv = df_display.round(4).to_csv(index=False).encode("utf-8")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_name = f"model_comparison_{timestamp}.csv"

        st.download_button(
            "Download metrics as CSV",
            data=csv,
            file_name=file_name,
            mime="text/csv",
            on_click="ignore"
        )

        # Per-row predictions
        label_names = dict(enumerate(CLASS_NAMES))
        predictions = test_df[FEATURE_COLUMNS].copy()
        predictions["actual_income"] = y_test.map(label_names)
        for name, output in model_outputs.items():
            predictions[f"{name} – predicted"] = pd.Series(
                output["y_pred"], index=predictions.index
            ).map(label_names)
            predictions[f"{name} – P(>50K)"] = output["y_proba"]

        with st.expander("Predictions", expanded=False):
            st.dataframe(predictions, width="stretch", hide_index=True)

        st.download_button(
            "Download predictions as CSV",
            data=predictions.to_csv(index=False).encode("utf-8"),
            file_name=f"predictions_{timestamp}.csv",
            mime="text/csv",
            on_click="ignore"
        )

        # Diagnostics
        st.markdown("Model Diagnostics")

        for name, output in model_outputs.items():
            with st.expander(f" {name}", expanded=False):
                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("Confusion Matrix")
                    fig, ax = plt.subplots()
                    ConfusionMatrixDisplay(
                        output["confusion_matrix"],
                        display_labels=CLASS_NAMES
                    ).plot(ax=ax, colorbar=False)
                    st.pyplot(fig)
                    plt.close(fig)

                with col2:
                    st.subheader("ROC Curve")
                    if output["has_both_classes"]:
                        fig, ax = plt.subplots()
                        RocCurveDisplay.from_predictions(
                            output["y_test"],
                            output["y_proba"],
                            ax=ax
                        )
                        st.pyplot(fig)
                        plt.close(fig)
                    else:
                        st.caption("Not available: the uploaded labels contain only one class")

                st.subheader("Classification Report")
                st.code(output["classification_report"])

    else:
        st.info("👈 Select models in the sidebar and click **Run Selected Models for Comparison**")

with tab_explain:
    st.caption(
        "Explains the models selected in the sidebar on the uploaded data. "
        "`sex` and `race` are model inputs, so their influence shows here; "
        "fairness is evaluated separately (P3.2)."
    )

    st.button("Explain selected models", on_click=request, args=("show_explanations",))

    if st.session_state.show_explanations:
        permutation_sample = sample_rows(test_df, PERMUTATION_SAMPLE_SIZE)
        X_perm = permutation_sample[FEATURE_COLUMNS]
        y_perm = permutation_sample[TARGET_COLUMN]
        explained = sample_rows(test_df[FEATURE_COLUMNS], EXPLAIN_SAMPLE_SIZE)

        permutation, shap_importance = {}, {}

        st.subheader("Feature importance by model")
        if y_perm.nunique() < 2:
            st.info("Permutation importance skipped: it needs both income classes in the labels")

        for name in selected_models:
            with st.spinner(f"Explaining {name}..."):
                mtime = model_mtime(name)
                if y_perm.nunique() == 2:
                    permutation[name] = get_permutation_importance(name, mtime, X_perm, y_perm)
                explanation = get_shap_explanation(name, mtime, explained)
                shap_importance[name] = mean_abs_shap(explanation)

            with st.expander(f" {name}", expanded=False):
                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("**Permutation importance** – drop in ROC AUC when shuffled")
                    if name in permutation:
                        fig, ax = plt.subplots()
                        permutation[name].sort_values().plot.barh(ax=ax)
                        ax.set_xlabel("Drop in ROC AUC")
                        st.pyplot(fig)
                        plt.close(fig)
                    else:
                        st.caption("Skipped: needs both income classes")

                with col2:
                    st.markdown("**Mean |SHAP|** – average effect on P(>50K)")
                    show_shap_plot(shap.plots.bar, explanation)

                st.markdown(f"**SHAP summary** – one dot per explained row ({len(explained)} rows)")
                show_shap_plot(shap.plots.beeswarm, explanation)
                st.caption(
                    "Position: effect on the predicted probability of >50K. "
                    "Colour: feature value; categorical features appear grey."
                )

        st.subheader("Cross-model comparison")
        st.markdown("**Mean |SHAP|** (probability of >50K, same units for every model)")
        st.dataframe(importance_table(shap_importance).style.format("{:.4f}"), width="stretch")

        if permutation:
            st.markdown("**Permutation importance** (drop in ROC AUC)")
            st.dataframe(importance_table(permutation).style.format("{:.4f}"), width="stretch")

        scores = {
            name: agreement(shap_importance[name], permutation[name]) if name in permutation else np.nan
            for name in selected_models
        }
        st.markdown("**SHAP vs permutation agreement** (Spearman rank correlation)")
        st.dataframe(
            pd.DataFrame({"Model": list(scores), "Spearman": list(scores.values())})
            .style.format({"Spearman": "{:.2f}"}, na_rep="n/a"),
            hide_index=True
        )
        st.caption(
            "SHAP measures each feature's contribution to the predicted probability; permutation "
            "importance measures the drop in ROC AUC when the feature is shuffled. A high correlation "
            "means both methods rank the features similarly."
        )

    else:
        st.info("Click **Explain selected models** to compute explanations (K-Nearest Neighbors takes longest)")

    st.subheader("Explain a single prediction")
    col1, col2 = st.columns(2)
    model_name = col1.selectbox("Model to explain", selected_models, key="explain_model")
    row = col2.number_input(
        "Row in uploaded file", min_value=1, max_value=len(test_df), value=1, step=1, key="explain_row"
    )

    st.button("Explain this row", on_click=request, args=("show_row_explanation",))

    if st.session_state.show_row_explanation:
        row_data = test_df.iloc[[row - 1]]
        X_row = row_data[FEATURE_COLUMNS]

        with st.spinner(f"Explaining row {row}..."):
            explanation = get_shap_explanation(model_name, model_mtime(model_name), X_row)
        probability = trained_model(model_name).predict_proba(X_row)[0, 1]
        actual = CLASS_NAMES[row_data[TARGET_COLUMN].iloc[0]]

        st.markdown(
            f"**Row {row}** – {model_name} predicts P(>50K) = {probability:.3f}; actual income: {actual}"
        )
        show_shap_plot(shap.plots.waterfall, explanation[0])
        st.caption(
            "Each bar shows how a feature moves this prediction away from the baseline: the model's "
            "average prediction over 20 reference rows from the training holdout."
        )

