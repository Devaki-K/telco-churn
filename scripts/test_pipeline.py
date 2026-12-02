
from sklearn.model_selection import train_test_split

from telco_churn.data import (
    load_data,
    FEATURES,
)
from telco_churn.pipeline import build_pipeline

# Load dataset
df = load_data("data/raw/telco.csv")

# Reproduce the same splits
train_df, remaining_df = train_test_split(
    df,
    test_size=0.4,
    stratify=df["Churn"],
    random_state=42,
)

valid_df, test_df = train_test_split(
    remaining_df,
    test_size=0.5,
    stratify=remaining_df["Churn"],
    random_state=42,
)

# Prepare six input features and target
X_train = train_df[FEATURES]
X_valid = valid_df[FEATURES]

y_train = train_df["Churn"].map({"No": 0, "Yes": 1})
y_valid = valid_df["Churn"].map({"No": 0, "Yes": 1})

# Build and fit the complete pipeline
pipeline = build_pipeline()
pipeline.fit(X_train, y_train)

# Predict validation customers
predictions = pipeline.predict(X_valid)

print("Pipeline training successful!")
print("Training customers:", len(X_train))
print("Validation customers:", len(X_valid))
print("Predictions generated:", len(predictions))
print("First 10 predictions:", predictions[:10])
