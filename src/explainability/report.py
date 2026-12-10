import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from tabulate import tabulate

from config.settings import (
    ARTIFACTS_DIR, EXPLAIN_BACKGROUND_SIZE, EXPLAIN_SAMPLE_SIZE, FEATURE_COLUMNS,
    HOLDOUT_FILE, PERMUTATION_SAMPLE_SIZE, TARGET_COLUMN
)
from src.data.loader import load_data
from src.data.validation import DataValidationError
from src.explainability.permutation import permutation_importances
from src.explainability.sampling import sample_rows
from src.explainability.shap_explain import agreement, explain, mean_abs_shap
from src.models import MODEL_FACTORIES, load_model, model_filename

UNITS = "probability of >50K"


def importance_table(results):
    """Features x models, features ordered by their mean importance across models."""
    table = pd.DataFrame(results).reindex(FEATURE_COLUMNS)
    order = table.mean(axis=1).sort_values(ascending=False).index
    return table.loc[order]


def save_plot(path, title):
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close("all")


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
    parser.add_argument("--out", type=Path, help="directory to save SHAP plots (PNG) into")
    parser.add_argument(
        "--row", type=int, help="also save a waterfall plot explaining this data row (1-based)"
    )
    args = parser.parse_args(argv)

    if args.row is not None and args.out is None:
        parser.error("--row requires --out")

    try:
        data = load_data(args.csv)
    except DataValidationError as e:
        print(f"Invalid CSV: {e}", file=sys.stderr)
        return 1
    except OSError as e:
        print(f"Cannot read CSV: {e}", file=sys.stderr)
        return 1

    if args.row is not None and not 1 <= args.row <= len(data):
        parser.error(f"--row must be between 1 and {len(data)}")

    if args.out:
        try:
            args.out.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            print(f"Cannot write plots: {e}", file=sys.stderr)
            return 1

    models = {name: load_model(name) for name in args.models}

    # Permutation importance
    sample = sample_rows(data, PERMUTATION_SAMPLE_SIZE)
    X, y = sample[FEATURE_COLUMNS], sample[TARGET_COLUMN]

    print("Permutation importance (drop in ROC AUC when the feature is shuffled)")
    permutation = {}
    if y.nunique() < 2:
        print("Skipped: permutation importance needs both income classes in the labels")
    else:
        permutation = {
            name: permutation_importances(pipeline, X, y)["importance_mean"]
            for name, pipeline in models.items()
        }
        print(tabulate(importance_table(permutation), headers="keys", floatfmt=".4f"))

    # SHAP
    features = data[FEATURE_COLUMNS]
    explained = sample_rows(features, EXPLAIN_SAMPLE_SIZE)
    background = sample_rows(features, EXPLAIN_BACKGROUND_SIZE)
    explanations = {name: explain(pipeline, explained, background) for name, pipeline in models.items()}
    shap_importance = {name: mean_abs_shap(exp) for name, exp in explanations.items()}

    print(f"\nMean |SHAP| (average contribution to P(>50K)) over {len(explained)} rows")
    if len(background) < EXPLAIN_BACKGROUND_SIZE:
        print(
            f"Note: this file has only {len(background)} reference rows, so SHAP values are "
            "relative to those rows; a feature with the same value in all of them shows 0."
        )
    print(tabulate(importance_table(shap_importance), headers="keys", floatfmt=".4f"))

    print("\nSHAP vs permutation agreement (Spearman rank correlation)")
    rows = []
    for name in models:
        score = agreement(shap_importance[name], permutation[name]) if name in permutation else np.nan
        rows.append([name, "n/a" if np.isnan(score) else f"{score:.2f}"])
    print(tabulate(rows, headers=["Model", "Spearman"]))

    if args.out:
        for name, exp in explanations.items():
            stem = Path(model_filename(name)).stem
            shap.plots.beeswarm(exp, max_display=len(FEATURE_COLUMNS), show=False)
            save_plot(args.out / f"{stem}_beeswarm.png", f"{name} – SHAP values ({UNITS})")

            if args.row is not None:
                row = explain(models[name], features.iloc[[args.row - 1]], background)
                shap.plots.waterfall(row[0], max_display=len(FEATURE_COLUMNS), show=False)
                save_plot(args.out / f"{stem}_row{args.row}_waterfall.png", f"{name} – row {args.row} ({UNITS})")
        print(f"\nPlots saved to {args.out}")

    print("\nNote: sex and race are model inputs; fairness is evaluated separately (P3.2).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
