import pandas as pd
import joblib
import hashlib
import json
import platform
import subprocess
import sklearn
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# --------------------------------------------------
# MLflow configuration
# --------------------------------------------------

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("telco-churn-tp03")

THRESHOLD = 0.5

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from pathlib import Path
from telco_churn.splitting import create_splits
from telco_churn.training import train_pipeline, evaluate_pipeline

from telco_churn.data import load_data, FEATURES
from telco_churn.pipeline import build_pipeline

# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

df = load_data("data/raw/telco.csv")

# --------------------------------------------------
# 2. Create reproducible train/validation/test split
# --------------------------------------------------

SEED = 42

train_df, valid_df, test_df = create_splits(df, seed=SEED)

print("Dataset loaded successfully!")
print("Training rows:", len(train_df))
print("Validation rows:", len(valid_df))
print("Test rows:", len(test_df))

# --------------------------------------------------
# Dataset and code provenance
# --------------------------------------------------

dataset_hash = hashlib.sha256(
    Path("data/raw/telco.csv").read_bytes()
).hexdigest()

try:
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()
except (subprocess.CalledProcessError, FileNotFoundError):
    git_commit = "Not available"

print("Dataset SHA256:", dataset_hash)
print("Git commit:", git_commit)

# --------------------------------------------------
# 3. Prepare features and target labels
# --------------------------------------------------

X_train = train_df[FEATURES]
X_valid = valid_df[FEATURES]

y_train = train_df["Churn"].map({"No": 0, "Yes": 1})
y_valid = valid_df["Churn"].map({"No": 0, "Yes": 1})

print("\nFeature preparation complete!")
print("Training feature shape:", X_train.shape)
print("Validation feature shape:", X_valid.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

# --------------------------------------------------
# 4. Define candidate classifiers
# --------------------------------------------------

models = {
    "Majority Baseline": DummyClassifier(strategy="most_frequent"),

    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=SEED,
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=SEED,
        n_jobs=-1,
    ),
}

print("\nModels defined:")
for name, model in models.items():
    print("-", name)

   
# --------------------------------------------------
# 5. Train and evaluate all models with MLflow
# --------------------------------------------------

fitted_models = {}
results = []

# Create dataset records for MLflow.
# These include Churn as the target, but the model
# receives only the six FEATURES defined above.
train_dataset = mlflow.data.from_pandas(
    train_df,
    name="telco_train",
    targets="Churn",
)

valid_dataset = mlflow.data.from_pandas(
    valid_df,
    name="telco_validation",
    targets="Churn",
)

for name, classifier in models.items():

    print(f"\nTraining: {name}")

    with mlflow.start_run(run_name=name) as run:

        # Record the datasets used in this run
        mlflow.log_input(train_dataset, context="training")
        mlflow.log_input(valid_dataset, context="validation")

        # Record model configuration
        model_params = {
            "model_type": classifier.__class__.__name__,
            "random_state": SEED,
            "decision_threshold": THRESHOLD,
        }

        # Record the actual classifier hyperparameters
        model_params.update({
            f"model_{key}": str(value)
            for key, value in classifier.get_params().items()
        })

        mlflow.log_params(model_params)

        # Record code and dataset provenance
        mlflow.set_tags({
            "git_commit": git_commit,
            "data_sha256": dataset_hash,
            "candidate_name": name,
            "positive_class": "1 (Yes)",
        })

        # Train the complete preprocessing + classifier pipeline
        fitted_pipeline, fit_duration = train_pipeline(
            X_train,
            y_train,
            classifier,
        )

        fitted_models[name] = fitted_pipeline

        # Evaluate on validation data
        metrics = evaluate_pipeline(
            fitted_pipeline,
            X_valid,
            y_valid,
        )

        # Log numeric metrics
        mlflow_metrics = {
            "val_average_precision": metrics["Average Precision"],
            "val_precision": metrics["Precision"],
            "val_recall": metrics["Recall"],
            "val_f1": metrics["F1"],
            "val_accuracy": metrics["Accuracy"],
            "fit_duration_seconds": fit_duration,
        }

        mlflow.log_metrics(mlflow_metrics)

        # Save validation confusion matrix as an artifact
        confusion_matrix_path = Path("reports") / f"confusion_matrix_{run.info.run_id}.png"
        confusion_matrix_path.parent.mkdir(parents=True, exist_ok=True)

        display = ConfusionMatrixDisplay(
            confusion_matrix=metrics["Confusion Matrix"],
            display_labels=["No (0)", "Yes (1)"],
        )

        display.plot()
        plt.title(f"Validation Confusion Matrix - {name}")
        plt.savefig(confusion_matrix_path, dpi=150, bbox_inches="tight")
        plt.close()

        mlflow.log_artifact(str(confusion_matrix_path))

        # Save compact provenance/configuration JSON
        provenance = {
            "candidate": name,
            "dataset_path": "data/raw/telco.csv",
            "dataset_sha256": dataset_hash,
            "git_commit": git_commit,
            "random_seed": SEED,
            "split_counts": {
                "train": len(train_df),
                "validation": len(valid_df),
                "test": len(test_df),
            },
            "features": FEATURES,
            "excluded_features": ["customerID", "Churn"],
            "class_mapping": {"No": 0, "Yes": 1},
            "decision_threshold": THRESHOLD,
            "selection_metric": "val_average_precision",
            "confusion_matrix_labels": [0, 1],
            "validation_metrics": mlflow_metrics,
        }

        mlflow.log_dict(provenance, "provenance.json")

        # Store results for the existing comparison report
        results.append({
            "Model": name,
            **metrics,
            "Fit Duration (seconds)": fit_duration,
            "Model Parameters": classifier.get_params(),
        })

        print("Run ID:", run.info.run_id)

        for metric, value in metrics.items():
            print(f"{metric}: {value}")

        print(f"Fit duration: {fit_duration:.4f} seconds")


# 6. Create and save comparison report
# --------------------------------------------------

results_df = pd.DataFrame(results)

# Sort models by our primary metric
results_df = results_df.sort_values(
    by="Average Precision",
    ascending=False,
).reset_index(drop=True)

# Select the model with the highest validation Average Precision
best_model_name = results_df.iloc[0]["Model"]

# Retrieve its fitted pipeline
best_pipeline = fitted_models[best_model_name]

print("\nSelected Model:", best_model_name)
print(
    "Validation Average Precision:",
    results_df.iloc[0]["Average Precision"]
)


# Create reports folder if it doesn't exist
Path("reports").mkdir(parents=True, exist_ok=True)

# Save results in CSV and JSON formats
results_df.to_csv(
    "reports/model_comparison.csv",
    index=False,
)

results_df.to_json(
    "reports/model_comparison.json",
    orient="records",
    indent=2,
)

print("\nFinal Model Comparison:")
print(
    results_df[
        [
            "Model",
            "Average Precision",
            "Precision",
            "Recall",
            "F1",
            "Accuracy",
            "Fit Duration (seconds)",
        ]
    ].to_string(index=False)
)

print("\nReports saved successfully!")
# Create models folder if it doesn't exist
Path("models").mkdir(parents=True, exist_ok=True)

# Save the complete fitted pipeline
model_path = "models/selected_pipeline.joblib"

joblib.dump(best_pipeline, model_path)
# Save predictions for reload consistency check
reference_predictions = best_pipeline.predict(X_valid[:10])

Path("reports/reload_reference.txt").write_text(
    "\n".join(map(str, reference_predictions))
)

print(f"\nSelected pipeline saved to: {model_path}")
# --------------------------------------------------
# Save model metadata
# --------------------------------------------------

# Calculate SHA256 hash of the original dataset
dataset_hash = hashlib.sha256(
    Path("data/raw/telco.csv").read_bytes()
).hexdigest()

# Get the selected model's row from the comparison results
selected_row = results_df.iloc[0]

# Get the current Git commit, if available
try:
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()
except (subprocess.CalledProcessError, FileNotFoundError):
    git_commit = "Not available"

metadata = {
    "dataset": {
        "path": "data/raw/telco.csv",
        "sha256": dataset_hash,
        "rows": len(df),
    },

    "split": {
        "random_seed": SEED,
        "allocation": {
            "train": len(train_df),
            "validation": len(valid_df),
            "test": len(test_df),
        },
        "customer_ids": {
            "train": train_df["customerID"].tolist(),
            "validation": valid_df["customerID"].tolist(),
            "test": test_df["customerID"].tolist(),
        },
    },

    "features": {
        "numeric": ["tenure", "MonthlyCharges", "TotalCharges"],
        "categorical": [
            "Contract",
            "InternetService",
            "PaymentMethod",
        ],
        "excluded": ["customerID", "Churn"],
    },

    "preprocessing": {
        "numeric_imputation": "median",
        "numeric_scaling": "StandardScaler",
        "categorical_imputation": "most_frequent",
        "categorical_encoding": "OneHotEncoder",
        "unknown_categories": "ignore",
    },

    "model": {
        "name": selected_row["Model"],
        "parameters": best_pipeline.named_steps[
            "classifier"
        ].get_params(),
    },

    "validation": {
        "positive_class": 1,
        "positive_class_label": "Yes",
        "decision_threshold": 0.5,
        "metrics": json.loads(selected_row.to_json()),
        "selection_metric": "Average Precision",
    },

    "environment": {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "git_commit": git_commit,
    },
}

# Write metadata to JSON
metadata_path = Path("models/model_metadata.json")

metadata_path.write_text(
    json.dumps(metadata, indent=2, default=str)
)

print(f"Model metadata saved to: {metadata_path}")

# Inspect the fitted numeric imputer
preprocessor = best_pipeline.named_steps["preprocessor"]

numeric_pipeline = preprocessor.named_transformers_["num"]

imputer = numeric_pipeline.named_steps["imputer"]

print("\nImputer statistics (learned from training data):")
print(imputer.statistics_)
print("\nActual medians from training data:")
print(X_train[["tenure", "MonthlyCharges", "TotalCharges"]].median())

# Inspect the fitted numeric scaler
scaler = numeric_pipeline.named_steps["scaler"]

print("\nScaler means (learned from training data):")
print(scaler.mean_)

# Calculate training means after median imputation
X_train_numeric = X_train[
    ["tenure", "MonthlyCharges", "TotalCharges"]
].copy()

X_train_imputed = pd.DataFrame(
    imputer.transform(X_train_numeric),
    columns=["tenure", "MonthlyCharges", "TotalCharges"],
)

print("\nTraining means after imputation:")
print(X_train_imputed.mean())

# --------------------------------------------------
# Final evaluation on the reserved test set
# --------------------------------------------------

# Prepare test features and target
X_test = test_df[FEATURES]

y_test = test_df["Churn"].map({
    "No": 0,
    "Yes": 1,
})

# Evaluate the already-fitted selected pipeline
test_metrics = evaluate_pipeline(
    best_pipeline,
    X_test,
    y_test,
)

print("\nFinal Test Set Evaluation:")
for metric, value in test_metrics.items():
    print(f"{metric}: {value}")

# Save final test results separately
Path("reports/final_test_metrics.json").write_text(
    json.dumps(test_metrics, indent=2)
)

print("\nFinal test metrics saved successfully!")