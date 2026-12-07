from datetime import datetime

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

from config.settings import ARTIFACTS_DIR, FEATURE_COLUMNS, TARGET_COLUMN
from src.data.loader import load_data
from src.data.validation import DataValidationError
from src.evaluation.metrics import CLASS_NAMES, evaluate_model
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


def trained_model(name):
    path = ARTIFACTS_DIR / model_filename(name)
    return get_trained_model(name, path.stat().st_mtime if path.exists() else None)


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

elif st.button("Run Selected Models for Comparison"):

    with st.spinner("Evaluating trained models..."):

        X_test = test_df[FEATURE_COLUMNS]
        y_test = test_df[TARGET_COLUMN]

        results = []
        model_outputs = {}

        for name in selected_models:
            output = evaluate_model(
                name, trained_model(name), X_test, y_test
            )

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
