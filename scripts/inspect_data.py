import hashlib
import json
import platform
import sys
from pathlib import Path

import pandas as pd


# Locate the project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Define input and output paths
DATA_FILE = PROJECT_ROOT / "data" / "raw" / "telco.csv"
REPORT_FILE = PROJECT_ROOT / "reports" / "data_overview.json"


def calculate_sha256(file_path):
    """Calculate the SHA-256 hash of a file."""
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def inspect_dataset():
    """Inspect the original dataset and generate a JSON report."""

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    # Load the dataset without modifying the original CSV
    df = pd.read_csv(DATA_FILE)

    # Identify missing values, including empty and whitespace-only cells
    blank_cells = df.apply(
        lambda column: column.astype("string").str.strip().eq("").fillna(False)
    )

    missing_cells = df.isna() | blank_cells

    missing_values = {
        column: int(count)
        for column, count in missing_cells.sum().items()
    }

    # Inspect the target column
    churn_counts = df["Churn"].value_counts(dropna=False)
    churn_proportions = df["Churn"].value_counts(
        normalize=True, dropna=False
    )

    # Inspect duplicate customer IDs
    duplicate_rows = int(df["customerID"].duplicated().sum())
    duplicate_groups = int(
        (df["customerID"].value_counts() > 1).sum()
    )

    # Build the report
    report = {
        "dataset": {
            "file": str(DATA_FILE.relative_to(PROJECT_ROOT)),
            "file_size_bytes": DATA_FILE.stat().st_size,
            "sha256": calculate_sha256(DATA_FILE),
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": list(df.columns),
            "data_types": {
                column: str(dtype)
                for column, dtype in df.dtypes.items()
            },
        },
        "target": {
            "column": "Churn",
            "counts": {
                str(label): int(count)
                for label, count in churn_counts.items()
            },
            "proportions": {
                str(label): round(float(proportion), 4)
                for label, proportion in churn_proportions.items()
            },
        },
        "duplicates": {
            "customerID_rows_beyond_first": duplicate_rows,
            "customerID_duplicate_groups": duplicate_groups,
        },
        "missing_values": {
            "count_by_column": missing_values,
            "total_missing_cells": int(missing_cells.sum().sum()),
        },
        "environment": {
            "python_version": sys.version.split()[0],
            "pandas_version": pd.__version__,
            "platform": platform.platform(),
        },
    }

    # Save the report
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("Dataset inspection completed!")
    print(f"Dataset shape: {df.shape}")
    print(f"Report saved to: {REPORT_FILE}")


if __name__ == "__main__":
    inspect_dataset()