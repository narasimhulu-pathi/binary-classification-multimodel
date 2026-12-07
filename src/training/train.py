"""
Offline training: fit every model on the training split, save the fitted
pipelines and an untouched holdout CSV that the Streamlit app evaluates on.

Usage:
    python -m src.training.train [--data data/adult_income.csv] [--output artifacts]
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path

from tabulate import tabulate

from config.settings import (
    ARTIFACTS_DIR, DEFAULT_DATA_PATH, HOLDOUT_FILE, RANDOM_STATE, TEST_SIZE
)
from src.data.loader import clean_data, read_raw, split_data
from src.evaluation.metrics import evaluate_model
from src.models import MODEL_FACTORIES, runtime_versions, save_metadata, save_model

METRIC_COLUMNS = ["Accuracy", "AUC", "Precision", "F1", "Recall", "MCC"]


def train(data_path=DEFAULT_DATA_PATH, output_dir=ARTIFACTS_DIR, model_names=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_names = model_names or list(MODEL_FACTORIES)

    # Read the file once; header detection and row indices are shared with the cleaned data
    raw = read_raw(data_path)
    X_train, X_test, y_train, y_test = split_data(clean_data(raw))

    # Save the holdout in the original raw format so it can be uploaded as-is
    raw.loc[X_test.index].to_csv(output_dir / HOLDOUT_FILE, index=False)

    results = {}
    for name in model_names:
        pipeline = MODEL_FACTORIES[name]()
        pipeline.fit(X_train, y_train)
        save_model(pipeline, name, output_dir)

        output = evaluate_model(name, pipeline, X_test, y_test)
        results[name] = {m: round(float(output[m]), 4) for m in METRIC_COLUMNS}
        print(f"Trained {name}")

    save_metadata({
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_file": Path(data_path).name,
        "train_rows": len(X_train),
        "holdout_rows": len(X_test),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "versions": runtime_versions(),
        "holdout_metrics": results
    }, output_dir)

    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DEFAULT_DATA_PATH, type=Path)
    parser.add_argument("--output", default=ARTIFACTS_DIR, type=Path)
    args = parser.parse_args()

    results = train(args.data, args.output)

    table = [[name] + [metrics[m] for m in METRIC_COLUMNS] for name, metrics in results.items()]
    print(tabulate(table, headers=["Model"] + METRIC_COLUMNS, floatfmt=".4f"))


if __name__ == "__main__":
    main()
