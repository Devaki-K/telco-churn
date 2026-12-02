
import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

# Connect to the existing MLflow tracking server
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Load the already-trained winning pipeline
model_path = "models/selected_pipeline.joblib"
best_pipeline = joblib.load(model_path)

# Register the fitted pipeline
with mlflow.start_run(run_name="Register Best Random Forest"):
    model_info = mlflow.sklearn.log_model(
    sk_model=best_pipeline,
    name="selected_pipeline",
    registered_model_name="telco-churn",
    skops_trusted_types=[
        "numpy.dtype",
        "sklearn.tree._tree.Tree",
    ],
)

    print("Registered model URI:", model_info.model_uri)

# Assign the candidate alias
client = MlflowClient()

versions = client.search_model_versions("name='telco-churn'")

candidate_version = max(
    versions,
    key=lambda version: int(version.version)
)

client.set_registered_model_alias(
    name="telco-churn",
    alias="candidate",
    version=candidate_version.version,
)

print(
    f"Registered telco-churn version {candidate_version.version} "
    "with alias 'candidate'."
)
