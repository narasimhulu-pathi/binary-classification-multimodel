import pandas as pd
from sklearn.inspection import permutation_importance

from config.settings import FEATURE_COLUMNS, PERMUTATION_REPEATS, RANDOM_STATE


def permutation_importances(pipeline, X, y):
    """
    Drop in ROC AUC when each original feature is shuffled. The pipeline is
    scored on raw rows, so importances are per original feature, not per
    one-hot column.
    """
    if y.nunique() < 2:
        raise ValueError("Permutation importance needs both income classes in the labels")

    result = permutation_importance(
        pipeline, X[FEATURE_COLUMNS], y,
        scoring="roc_auc",
        n_repeats=PERMUTATION_REPEATS,
        random_state=RANDOM_STATE
    )

    return pd.DataFrame(
        {"importance_mean": result.importances_mean, "importance_std": result.importances_std},
        index=FEATURE_COLUMNS
    ).sort_values("importance_mean", ascending=False)
