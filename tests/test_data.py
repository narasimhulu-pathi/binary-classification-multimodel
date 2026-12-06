import io

import numpy as np
import pandas as pd
import pytest

from config.settings import (
    CATEGORICAL_COLUMNS, DEFAULT_COLUMNS, NUMERIC_COLUMNS, TARGET_COLUMN
)
from src.data.loader import load_data, split_data
from src.data.validation import DataValidationError
from src.preprocessing.pipeline import get_preprocessor

ROW = "39, State-gov, 77516, Bachelors, 13, Never-married, Adm-clerical, Not-in-family, White, Male, 2174, 0, 40, United-States, <=50K"
ROW_MISSING = "20, ?, 201490, Some-college, 10, Never-married, ?, Own-child, White, Male, 0, 0, 40, ?, >50K"


def csv(*lines):
    return io.StringIO("\n".join(lines) + "\n")


def test_loads_default_dataset():
    df = load_data()
    assert list(df.columns) == DEFAULT_COLUMNS
    assert len(df) == 32561
    assert set(df[TARGET_COLUMN].unique()) == {0, 1}


def test_default_dataset_missing_markers_become_nan():
    df = load_data()
    assert not (df[CATEGORICAL_COLUMNS] == "?").any().any()
    assert df["workclass"].isna().sum() == 1836


def test_header_and_headerless_give_same_result():
    with_header = load_data(csv(",".join(DEFAULT_COLUMNS), ROW, ROW_MISSING))
    without_header = load_data(csv(ROW, ROW_MISSING))
    pd.testing.assert_frame_equal(with_header, without_header)


def test_cleans_values():
    df = load_data(csv(ROW, ROW_MISSING))
    assert df.loc[0, "workclass"] == "State-gov"
    assert df[TARGET_COLUMN].tolist() == [0, 1]
    assert df.loc[1, ["workclass", "occupation", "native_country"]].isna().all()
    assert df[NUMERIC_COLUMNS].dtypes.eq(float).all()


def test_accepts_uci_test_label_suffix():
    df = load_data(csv(ROW.replace("<=50K", "<=50K."), ROW_MISSING.replace(">50K", ">50K.")))
    assert df[TARGET_COLUMN].tolist() == [0, 1]


def test_rejects_wrong_column_count():
    with pytest.raises(DataValidationError, match="expected 15 columns"):
        load_data(csv("1,2,3", "4,5,6"))


def test_rejects_non_numeric_value():
    bad = ROW.replace("39,", "thirty-nine,", 1)
    with pytest.raises(DataValidationError, match="'age' must be numeric"):
        load_data(csv(bad))


def test_rejects_unknown_target_label():
    with pytest.raises(DataValidationError, match="income"):
        load_data(csv(ROW.replace("<=50K", "maybe")))


def test_rejects_missing_target_label():
    with pytest.raises(DataValidationError, match="income"):
        load_data(csv(ROW.replace("<=50K", "?")))


def test_rejects_empty_file():
    with pytest.raises(DataValidationError, match="empty"):
        load_data(io.StringIO(""))


def test_rejects_unreadable_file():
    with pytest.raises(DataValidationError, match="could not be read"):
        load_data(io.BytesIO(b"\xff\xfe\x00\x81binary\x00data"))


def test_preprocessor_is_fresh_each_call():
    assert get_preprocessor() is not get_preprocessor()


def test_preprocessor_imputes_missing_values():
    df = load_data(csv(ROW, ROW_MISSING))
    X = get_preprocessor(dense=True).fit_transform(df.drop(columns=TARGET_COLUMN))
    assert not np.isnan(X).any()


def test_split_is_stratified_and_reproducible(sample_csv):
    df = load_data(sample_csv)
    X_train, X_test, y_train, y_test = split_data(df)
    X_train2, X_test2, _, _ = split_data(df)

    assert TARGET_COLUMN not in X_train.columns
    assert len(X_test) == pytest.approx(0.2 * len(df), abs=1)
    assert y_test.mean() == pytest.approx(y_train.mean(), abs=0.02)
    assert X_test.index.equals(X_test2.index)
