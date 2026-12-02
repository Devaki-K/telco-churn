import mlflow

# Connect to our local MLflow server
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Create or select an experiment
mlflow.set_experiment("telco-churn-tp03")

# Start our first run
with mlflow.start_run(run_name="first-test-run") as run:

    # Record one parameter
    mlflow.log_param("model_type", "LogisticRegression")

    print("Experiment ID:", run.info.experiment_id)
    print("Run ID:", run.info.run_id)

print("First MLflow run completed!")