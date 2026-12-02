
import mlflow
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

# 1. Connect to MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# 2. Load the registered model using its alias
model_uri = "models:/telco-churn@candidate"
loaded_model = mlflow.pyfunc.load_model(model_uri)

print("Registered model loaded successfully!")

# 3. Recreate the validation dataset
df = pd.read_csv("data/raw/telco.csv")

FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "InternetService",
    "PaymentMethod",
]

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Recreate the original 60/20/20 stratified split
train_df, temp_df = train_test_split(
    df,
    test_size=0.4,
    random_state=42,
    stratify=df["Churn"],
)

valid_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=42,
    stratify=temp_df["Churn"],
)

X_valid = valid_df[FEATURES]

# 4. Predict using the registered model
new_predictions = loaded_model.predict(X_valid.iloc[:10])

# 5. Read the original predictions
reference_predictions = np.loadtxt(
    "reports/reload_reference.txt",
    dtype=int,
)

# 6. Compare predictions
print("\nOriginal predictions:", reference_predictions)
print("Reloaded predictions:", new_predictions)

if np.array_equal(
    reference_predictions,
    np.asarray(new_predictions, dtype=int),
):
    print("\nSUCCESS: All 10 predictions match!")
else:
    print("\nERROR: Predictions do not match!")
