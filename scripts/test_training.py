
from sklearn.linear_model import LogisticRegression
from telco_churn.training import evaluate_pipeline
from telco_churn.data import load_data, FEATURES
from telco_churn.splitting import create_splits
from telco_churn.training import train_pipeline


# Load and split data
df = load_data("data/raw/telco.csv")
train_df, valid_df, test_df = create_splits(df, seed=42)

# Prepare training features and target
X_train = train_df[FEATURES]
y_train = train_df["Churn"].map({"No": 0, "Yes": 1})

# Train a Logistic Regression pipeline
classifier = LogisticRegression(max_iter=1000)

fitted_pipeline, duration = train_pipeline(
    X_train,
    y_train,
    classifier
)

print("Training successful!")
print("Pipeline fitted:", fitted_pipeline)
print(f"Training duration: {duration:.4f} seconds")

# Prepare validation data
X_valid = valid_df[FEATURES]
y_valid = valid_df["Churn"].map({"No": 0, "Yes": 1})

# Evaluate the fitted pipeline
metrics = evaluate_pipeline(
    fitted_pipeline,
    X_valid,
    y_valid
)

print("\nValidation Results:")
for metric, value in metrics.items():
    print(f"{metric}: {value}")