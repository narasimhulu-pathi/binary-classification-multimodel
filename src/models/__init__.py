import json
import platform
import re
from importlib.metadata import version
from pathlib import Path

import joblib

from config.settings import ARTIFACTS_DIR, METADATA_FILE
from src.models.logistic_regression import lr_model
from src.models.decision_tree import dt_model
from src.models.knn import knn_model
from src.models.naive_bayes import nb_model
from src.models.random_forest import rf_model
from src.models.xgboost import xgb_custom_model

# Model registry: display name -> factory returning an unfitted pipeline
MODEL_FACTORIES = {
    "Logistic Regression": lr_model,
    "Decision Tree": dt_model,
    "K-Nearest Neighbors": knn_model,
    "Naive Bayes (Gaussian)": nb_model,
    "Random Forest": rf_model,
    "XGBoost": xgb_custom_model
}


def model_filename(name):
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return f"{slug}.joblib"


def save_model(pipeline, name, output_dir=ARTIFACTS_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / model_filename(name)
    joblib.dump(pipeline, path, compress=3)
    return path


def load_model(name, artifacts_dir=ARTIFACTS_DIR):
    path = Path(artifacts_dir) / model_filename(name)
    if not path.exists():
        raise FileNotFoundError(
            f"No trained artifact for '{name}' at {path}. "
            "Run `python -m src.training.train` first."
        )
    return joblib.load(path)


def save_metadata(metadata, output_dir=ARTIFACTS_DIR):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / METADATA_FILE
    path.write_text(json.dumps(metadata, indent=2))
    return path


def load_metadata(artifacts_dir=ARTIFACTS_DIR):
    path = Path(artifacts_dir) / METADATA_FILE
    if not path.exists():
        return None
    return json.loads(path.read_text())


# Pickled pipelines contain these libraries' objects; a different minor version
# can fail to unpickle or silently change predictions, so the app refuses to run
STRICT_PACKAGES = ("scikit-learn", "xgboost")
ARTIFACT_PACKAGES = STRICT_PACKAGES + ("numpy", "joblib")


def runtime_versions():
    """Versions of the packages a saved pipeline depends on, recorded in metadata.json."""
    return {"python": platform.python_version()} | {p: version(p) for p in ARTIFACT_PACKAGES}


def check_artifact_versions(metadata, runtime=None):
    """
    Compare the versions recorded at training time with the running environment
    (major.minor only, matching the ~= pins in requirements.txt).

    Returns (errors, warnings): mismatches in STRICT_PACKAGES are errors,
    any other mismatch is a warning.
    """
    runtime = runtime or runtime_versions()
    # Artifacts trained before versions were recorded only stored scikit-learn
    recorded = metadata.get("versions") or {"scikit-learn": metadata.get("sklearn_version")}

    errors, warnings = [], []
    for package, trained in recorded.items():
        current = runtime.get(package)
        if not trained or not current or trained.split(".")[:2] == current.split(".")[:2]:
            continue
        message = f"{package}: trained with {trained}, running {current}"
        (errors if package in STRICT_PACKAGES else warnings).append(message)

    return errors, warnings
