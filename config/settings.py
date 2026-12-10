from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
DEFAULT_DATA_PATH = ROOT_DIR / "data" / "adult_income.csv"

# Trained pipelines, holdout CSV and metadata
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
METADATA_FILE = "metadata.json"
HOLDOUT_FILE = "holdout_test.csv"

NUMERIC_COLUMNS = [
    "age", "fnlwgt", "education_num",
    "capital_gain", "capital_loss", "hours_per_week"
]
CATEGORICAL_COLUMNS = [
    "workclass", "education", "marital_status", "occupation",
    "relationship", "race", "sex", "native_country"
]
TARGET_COLUMN = "income"

# Expected column names in order
FEATURE_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race",
    "sex", "capital_gain", "capital_loss", "hours_per_week",
    "native_country"
]
DEFAULT_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]

# Raw labels; the original UCI test file appends a trailing "."
TARGET_LABELS = {"<=50K": 0, ">50K": 1}

TEST_SIZE = 0.2
RANDOM_STATE = 42

# Explainability: rows sampled from the uploaded data and shuffles per feature
PERMUTATION_SAMPLE_SIZE = 2000
PERMUTATION_REPEATS = 5
# SHAP: explained rows, reference rows and model evaluations per explained row
# (cost grows with background x max_evals; tuned so KNN stays near 30 s)
EXPLAIN_SAMPLE_SIZE = 50
EXPLAIN_BACKGROUND_SIZE = 20
EXPLAIN_MAX_EVALS = 100
