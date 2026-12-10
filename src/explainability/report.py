import argparse
import sys

import pandas as pd
from tabulate import tabulate

from config.settings import (
    ARTIFACTS_DIR, FEATURE_COLUMNS, HOLDOUT_FILE, PERMUTATION_SAMPLE_SIZE, TARGET_COLUMN
)
from src.data.loader import load_data
from src.data.validation import DataValidationError
from src.explainability.permutation import permutation_importances
from src.explainability.sampling import sample_rows
from src.models import MODEL_FACTORIES, load_model


def importance_table(results):
    """Features x models, features ordered by their mean importance across models."""
    table = pd.DataFrame(results).reindex(FEATURE_COLUMNS)
    order = table.mean(axis=1).sort_values(ascending=False).index
    return table.loc[order]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Explain the trained models on labelled data.")
    parser.add_argument(
        "csv", nargs="?", default=str(ARTIFACTS_DIR / HOLDOUT_FILE),
        help="labelled CSV to explain (default: the training holdout)"
    )
    parser.add_argument(
        "--models", nargs="+", choices=list(MODEL_FACTORIES), default=list(MODEL_FACTORIES),
        metavar="NAME", help="models to explain (default: all)"
    )
    args = parser.parse_args(argv)

    try:
        data = load_data(args.csv)
    except DataValidationError as e:
        print(f"Invalid CSV: {e}", file=sys.stderr)
        return 1
    except OSError as e:
        print(f"Cannot read CSV: {e}", file=sys.stderr)
        return 1

    sample = sample_rows(data, PERMUTATION_SAMPLE_SIZE)
    X, y = sample[FEATURE_COLUMNS], sample[TARGET_COLUMN]

    print("Permutation importance (drop in ROC AUC when the feature is shuffled)")
    if y.nunique() < 2:
        print("Skipped: permutation importance needs both income classes in the labels")
    else:
        results = {
            name: permutation_importances(load_model(name), X, y)["importance_mean"]
            for name in args.models
        }
        print(tabulate(importance_table(results), headers="keys", floatfmt=".4f"))

    print("\nNote: sex and race are model inputs; fairness is evaluated separately (P3.2).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
