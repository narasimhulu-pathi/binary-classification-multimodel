import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import DEFAULT_DATA_PATH  # noqa: E402


@pytest.fixture(scope="session")
def sample_csv(tmp_path_factory):
    """A small stratified sample of the real dataset in its raw format."""
    raw = pd.read_csv(DEFAULT_DATA_PATH)
    sample = raw.groupby("income", group_keys=False).sample(n=150, random_state=0)
    path = tmp_path_factory.mktemp("data") / "sample.csv"
    sample.to_csv(path, index=False)
    return path
