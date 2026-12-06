from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline

from src.preprocessing.pipeline import get_preprocessor


def nb_model():
    # GaussianNB does not accept sparse input
    return Pipeline([
        ("prep", get_preprocessor(dense=True)),
        ("clf", GaussianNB())
    ])
