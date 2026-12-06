from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing.pipeline import get_preprocessor


def dt_model():
    return Pipeline([
        ("prep", get_preprocessor()),
        ("clf", DecisionTreeClassifier(random_state=42))
    ])
