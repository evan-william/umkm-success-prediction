import pandas as pd
import pytest

from src.validate_dataset import DATASET_PATH, EXPECTED_COLUMNS, validate_dataset


@pytest.fixture
def valid_frame():
    frame = pd.DataFrame(0, columns=EXPECTED_COLUMNS, index=range(250))
    frame.loc[188:, "Success"] = 1
    return frame


def test_accepts_competition_schema(valid_frame):
    validate_dataset(valid_frame)


def test_rejects_missing_column(valid_frame):
    with pytest.raises(ValueError, match="columns"):
        validate_dataset(valid_frame.drop(columns="Age"))


def test_rejects_short_dataset(valid_frame):
    with pytest.raises(ValueError, match="250 rows"):
        validate_dataset(valid_frame.iloc[:-1])


def test_rejects_missing_value(valid_frame):
    valid_frame.loc[0, "Age"] = None
    with pytest.raises(ValueError, match="missing values"):
        validate_dataset(valid_frame)


def test_rejects_nonbinary_target(valid_frame):
    valid_frame.loc[0, "Success"] = 2
    with pytest.raises(ValueError, match="binary"):
        validate_dataset(valid_frame)


@pytest.mark.skipif(not DATASET_PATH.is_file(), reason="Official dataset is supplied separately.")
def test_official_dataset():
    validate_dataset(pd.read_csv(DATASET_PATH))
