import joblib
import pandas as pd

# Load the saved fitted pipeline
pipeline = joblib.load("models/selected_pipeline.joblib")

# Load predictions recorded before saving the model
reference_predictions = pd.read_csv(
    "reports/reload_reference.txt",
    header=None
).iloc[:, 0].to_numpy(dtype=int)

# Record scaler statistics before prediction
preprocessor = pipeline.named_steps["preprocessor"]
numeric_pipeline = preprocessor.named_transformers_["num"]
scaler = numeric_pipeline.named_steps["scaler"]

means_before = scaler.mean_.copy()

# Your existing new_customers DataFrame comes next

# Create two sample customers using the six required features
new_customers = pd.DataFrame([
    {
        "tenure": 12,
        "MonthlyCharges": 70.0,
        "TotalCharges": 840.0,
        "Contract": "Month-to-month",
        "InternetService": "Fiber optic",
        "PaymentMethod": "Electronic check",
    },
    {
        "tenure": 60,
        "MonthlyCharges": 45.0,
        "TotalCharges": 2700.0,
        "Contract": "Two year",
        "InternetService": "DSL",
        "PaymentMethod": "Bank transfer (automatic)",
    },
])
# Test a customer with a missing categorical value
missing_category_customer = new_customers.iloc[[0]].copy()
missing_category_customer["Contract"] = None

missing_prediction = pipeline.predict(missing_category_customer)

print("\nPrediction with missing Contract:")
print(missing_prediction)

# Test an unseen category
unseen_category_customer = new_customers.iloc[[0]].copy()
unseen_category_customer["Contract"] = "Lifetime"

unseen_prediction = pipeline.predict(unseen_category_customer)

print("\nPrediction with unseen Contract category:")
print(unseen_prediction)

# Test a missing required feature
incomplete_customer = new_customers.drop(columns=["Contract"])

try:
    pipeline.predict(incomplete_customer)
except ValueError as error:
    print("\nMissing required feature detected:")
    print(error)

# Predict without fitting or retraining
predictions = pipeline.predict(new_customers)
probabilities = pipeline.predict_proba(new_customers)

print("Predictions:", predictions)
print("Churn probabilities:", probabilities[:, 1])

# Check scaler statistics after prediction
means_after = scaler.mean_.copy()

print("\nScaler means before prediction:", means_before)
print("Scaler means after prediction:", means_after)

print(
    "Scaler unchanged:",
    (means_before == means_after).all()
)

# Recreate the same validation split
from telco_churn.data import load_data, FEATURES
from telco_churn.splitting import create_splits

df = load_data("data/raw/telco.csv")
_, valid_df, _ = create_splits(df, seed=42)

X_valid = valid_df[FEATURES]

# Predict on the same first 10 validation customers
reloaded_predictions = pipeline.predict(X_valid.iloc[:10])

print("\nOriginal predictions:", reference_predictions)
print("Reloaded predictions:", reloaded_predictions)

print(
    "Predictions match:",
    (reference_predictions == reloaded_predictions).all()
)