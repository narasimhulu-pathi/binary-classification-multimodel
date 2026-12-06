from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing.pipeline import get_preprocessor


def xgb_custom_model():
    return Pipeline([
        ("prep", get_preprocessor()),
        ("clf", XGBClassifier(
            eval_metric="logloss",
            random_state=42
        ))
    ])
