from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing.pipeline import get_preprocessor


def knn_model():
    return Pipeline([
        ("prep", get_preprocessor()),
        ("clf", KNeighborsClassifier(n_neighbors=5))
    ])
