from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing.pipeline import get_preprocessor


def rf_model():
    return Pipeline([
        ("prep", get_preprocessor()),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ))
    ])
