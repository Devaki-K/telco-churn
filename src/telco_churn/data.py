
import pandas as pd

NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_FEATURES = [
    "Contract",
    "InternetService",
    "PaymentMethod",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_data(path):
    """Load the Telco dataset and validate numeric feature types."""

    df = pd.read_csv(path)

    # Normalize whitespace-only TotalCharges values
    total_charges = df["TotalCharges"].astype("string").str.strip()
    total_charges = total_charges.mask(total_charges.eq(""))

    # Convert to numeric; malformed nonblank values raise an error
    df["TotalCharges"] = pd.to_numeric(
        total_charges,
        errors="raise"
    )

    # Validate the other numeric features
    for column in ["tenure", "MonthlyCharges"]:
        df[column] = pd.to_numeric(df[column], errors="raise")

    return df
