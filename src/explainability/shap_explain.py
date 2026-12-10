import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from config.settings import (
    ARTIFACTS_DIR, CATEGORICAL_COLUMNS, EXPLAIN_BACKGROUND_SIZE, EXPLAIN_MAX_EVALS,
    FEATURE_COLUMNS, HOLDOUT_FILE, NUMERIC_COLUMNS, RANDOM_STATE
)
from src.data.loader import load_data
from src.explainability.sampling import sample_rows


def reference_rows():
    """
    Fixed SHAP reference rows: a seeded sample of the training holdout, so
    explanations don't depend on the size of the data being explained.
    """
    holdout = load_data(ARTIFACTS_DIR / HOLDOUT_FILE)[FEATURE_COLUMNS]
    return sample_rows(holdout, EXPLAIN_BACKGROUND_SIZE)


def explain(pipeline, X, background):
    """
    SHAP values of P(>50K) for each row of X over the 14 original features,
    using the model-agnostic PermutationExplainer with `background` as the
    reference rows. Works the same way for every pipeline.
    """
    X = X[FEATURE_COLUMNS]
    background = background[FEATURE_COLUMNS]

    # SHAP's masker only handles numbers, so categories are masked as integer
    # codes (-1 = missing) and decoded back to strings before the pipeline sees them
    categories = {
        col: pd.unique(pd.concat([background[col], X[col]]).dropna())
        for col in CATEGORICAL_COLUMNS
    }

    def encode(df):
        encoded = df.copy()
        for col, values in categories.items():
            codes = pd.Categorical(df[col], categories=values).codes
            encoded[col] = codes.astype(float)
        return encoded.to_numpy(dtype=float)

    def predict(rows):
        df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
        for col, values in categories.items():
            decoded = pd.Categorical.from_codes(df[col].astype(int), categories=values)
            df[col] = decoded.astype(object)
        df[NUMERIC_COLUMNS] = df[NUMERIC_COLUMNS].astype(float)
        return pipeline.predict_proba(df)[:, 1]

    explainer = shap.PermutationExplainer(
        predict, shap.maskers.Independent(encode(background)), seed=RANDOM_STATE
    )
    result = explainer(encode(X), max_evals=EXPLAIN_MAX_EVALS, silent=True)

    return shap.Explanation(
        values=result.values,
        base_values=result.base_values,
        data=X.to_numpy(dtype=object),
        feature_names=FEATURE_COLUMNS
    )


def mean_abs_shap(explanation):
    """Mean absolute SHAP value per feature, largest first."""
    return pd.Series(
        np.abs(explanation.values).mean(axis=0), index=explanation.feature_names
    ).sort_values(ascending=False)


def agreement(shap_importance, permutation_importance):
    """Spearman rank correlation of two importance rankings over the original features."""
    a = shap_importance.reindex(FEATURE_COLUMNS)
    b = permutation_importance.reindex(FEATURE_COLUMNS)
    if a.nunique() < 2 or b.nunique() < 2:
        return np.nan
    return spearmanr(a, b).statistic
