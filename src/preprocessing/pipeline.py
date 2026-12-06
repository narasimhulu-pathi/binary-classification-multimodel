from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config.settings import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS


def get_preprocessor(dense=False):
    """
    Build a fresh, unfitted preprocessor. Missing values are imputed inside
    the pipeline so the same treatment is applied at training and inference.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense))
    ])

    return ColumnTransformer([
        ("num", numeric, NUMERIC_COLUMNS),
        ("cat", categorical, CATEGORICAL_COLUMNS)
    ])
