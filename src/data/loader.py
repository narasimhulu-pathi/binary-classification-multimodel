import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config.settings import (
    CATEGORICAL_COLUMNS, DEFAULT_COLUMNS, DEFAULT_DATA_PATH, FEATURE_COLUMNS,
    NUMERIC_COLUMNS, RANDOM_STATE, TARGET_COLUMN, TARGET_LABELS, TEST_SIZE
)
from src.data.validation import (
    DataValidationError, has_header, validate_column_count, validate_numeric,
    validate_target
)


def load_data(source=None):
    """
    Load the Adult Income dataset from a path or file-like object
    (with or without a header row). Defaults to the bundled training CSV.

    Returns a validated, cleaned DataFrame with a 0/1 income column.
    Raises DataValidationError if the schema is wrong.
    """
    return clean_data(read_raw(source))


def read_raw(source=None):
    """
    Read the CSV as raw strings with the expected column names, dropping the
    header row if there is one. Row i of the result is data row i of the file,
    and load_data() keeps the same index, so rows can be mapped back to the
    original values (e.g. to export the holdout in its raw format).
    """
    if source is None:
        source = DEFAULT_DATA_PATH

    try:
        df = pd.read_csv(source, header=None, dtype=str, skipinitialspace=True)
    except pd.errors.EmptyDataError:
        raise DataValidationError("The CSV file is empty.")
    except (pd.errors.ParserError, UnicodeDecodeError) as e:
        raise DataValidationError(f"The file could not be read as CSV: {e}")

    if not df.empty and has_header(df.iloc[0]):
        df = df.iloc[1:].reset_index(drop=True)

    validate_column_count(df)
    df.columns = DEFAULT_COLUMNS

    return df


def clean_data(df):
    """Strip whitespace, mark '?' as missing, coerce types and encode target."""
    df = df.copy()

    for col in DEFAULT_COLUMNS:
        df[col] = df[col].astype("string").str.strip()
    df = df.replace({"?": np.nan, "": np.nan})

    validate_numeric(df)
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col]).astype(float)

    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)

    labels = df[TARGET_COLUMN].str.rstrip(".")
    validate_target(labels)
    df[TARGET_COLUMN] = labels.map(TARGET_LABELS).astype(int)

    return df


def split_data(df):
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
