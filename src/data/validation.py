import pandas as pd

from config.settings import DEFAULT_COLUMNS, NUMERIC_COLUMNS, TARGET_COLUMN, TARGET_LABELS


class DataValidationError(ValueError):
    """Raised when a CSV does not match the expected Adult Income schema."""


def has_header(first_row):
    return [str(v).strip() for v in first_row] == DEFAULT_COLUMNS


def validate_column_count(df):
    if df.empty:
        raise DataValidationError("The CSV file is empty.")

    if df.shape[1] != len(DEFAULT_COLUMNS):
        raise DataValidationError(
            f"CSV has {df.shape[1]} columns, but expected "
            f"{len(DEFAULT_COLUMNS)} columns in this order: {DEFAULT_COLUMNS}"
        )


def validate_numeric(df):
    """Raise if a numeric column contains non-numeric (non-missing) values."""
    for col in NUMERIC_COLUMNS:
        numeric = pd.to_numeric(df[col], errors="coerce")
        bad_rows = numeric.isna() & df[col].notna()
        if bad_rows.any():
            examples = df.loc[bad_rows, col].unique()[:3].tolist()
            raise DataValidationError(
                f"Column '{col}' must be numeric; found values such as {examples}"
            )


def validate_target(labels):
    unknown = labels[~labels.isin(TARGET_LABELS.keys())]
    if not unknown.empty:
        raise DataValidationError(
            f"Column '{TARGET_COLUMN}' must contain only {list(TARGET_LABELS)}; "
            f"found values such as {unknown.unique()[:3].tolist()}"
        )
