from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing.pipeline import get_preprocessor


def lr_model():
    return Pipeline([
        ("prep", get_preprocessor()),
        ("clf", LogisticRegression(max_iter=1000))
    ])
