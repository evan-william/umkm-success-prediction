"""Validate the official competition CSV before running the notebooks."""

from pathlib import Path

import pandas as pd


DATASET_PATH = Path(__file__).resolve().parents[1] / "data" / "umkm_success.csv"
EXPECTED_COLUMNS = (
    "Age",
    "Education",
    "Initial_Capital",
    "Financial_Record_Keeping",
    "Internet_Usage",
    "Business_Plan",
    "Marketing_Effort",
    "Partnership",
    "Parent_Business_Experience",
    "Industry_Experience",
    "Owner_Gender",
    "Professional_Advice",
    "Success",
)


def validate_dataset(frame: pd.DataFrame) -> None:
    if tuple(frame.columns) != EXPECTED_COLUMNS:
        raise ValueError("The CSV columns do not match the competition schema.")
    if len(frame) != 250:
        raise ValueError(f"Expected 250 rows, got {len(frame)}.")
    if frame.isna().any().any():
        raise ValueError("The CSV contains missing values.")
    if set(frame["Success"].unique()) != {0, 1}:
        raise ValueError("Success must contain both binary labels, 0 and 1.")


def main() -> None:
    if not DATASET_PATH.is_file():
        raise SystemExit("Place the official dataset at data/umkm_success.csv.")

    frame = pd.read_csv(DATASET_PATH)
    try:
        validate_dataset(frame)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    print("shape:", frame.shape)
    print("columns:", frame.columns.tolist())
    print("target distribution:")
    print(frame["Success"].value_counts())
    print("correlation with Success:")
    print(frame.corr(numeric_only=True)["Success"].sort_values(ascending=False))


if __name__ == "__main__":
    main()
