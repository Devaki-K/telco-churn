# TP03 — Track, Compare and Recover ML Experiments with MLflow

## 1. Objective

The objective of TP03 was to extend the TP02 customer churn prediction workflow with MLflow experiment tracking, model comparison, model registration and model recovery.

The implementation uses MLflow 3.x with a local SQLite backend and local artifact storage.

## 2. Experiment Configuration

| Setting | Value |
|---|---|
| MLflow version | 3.x (3.18.0) |
| Experiment name | `telco-churn-tp03` |
| Experiment ID | `1` |
| Tracking URI | `http://127.0.0.1:5000` |
| Backend store | `sqlite:///mlflow.db` |
| Artifact directory | `mlartifacts/` |
| Random seed | `42` |
| Decision threshold | `0.5` |
| Dataset | IBM Telco Customer Churn |

### Dataset provenance

SHA-256:

`16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`

Git commit used for the successful comparison:

`23f87776b03ca4c7f90dde7593a4609003affb45`

### Dataset split

| Split | Records |
|---|---:|
| Training | 4,225 |
| Validation | 1,409 |
| Test | 1,409 |

The original TP02 feature set, stratified split and training-only preprocessing were preserved.

## 3. Experiment Tracking

Four candidate models were evaluated and tracked as separate MLflow runs.

The experiment logged:
- Model type and hyperparameters
- Random seed and decision threshold
- Validation metrics
- Model fitting duration
- Git commit and dataset SHA-256
- Training and validation dataset inputs
- Confusion matrix images
- Provenance JSON artifact

### MLflow run IDs

| Model | Run ID |
|---|---|
| Majority Baseline | `4eb51de0f21e4baf932ae06d8989c3c8` |
| Logistic Regression | `0cb8ceb1f7df4e4787924397226e88a6` |
| Decision Tree | `f61d628f07be4a4ea778f39ca149e0c0` |
| Random Forest | `cc9ad1bc9bfc4740a25f7e8291dff03f` |

## 4. Model Comparison

Average Precision on the validation set was used as the primary model-selection metric.

| Model | Average Precision | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.657901 | 0.664384 | 0.518717 | 0.582583 | 0.802697 |
| Logistic Regression | 0.647466 | 0.664430 | 0.529412 | 0.589286 | 0.804116 |
| Decision Tree | 0.603324 | 0.630252 | 0.601604 | 0.615595 | 0.800568 |
| Majority Baseline | 0.265436 | 0.000000 | 0.000000 | 0.000000 | 0.734564 |

### Model selection

Random Forest was selected because it achieved the highest validation Average Precision of **0.657901**.

Although Logistic Regression achieved a slightly higher F1-score, Average Precision was the predefined primary selection criterion.

## 5. Final Test Evaluation

The selected Random Forest pipeline was evaluated on the reserved test set.

| Metric | Result |
|---|---:|
| Average Precision | 0.614514 |
| Precision | 0.585209 |
| Recall | 0.486631 |
| F1-score | 0.531387 |
| Accuracy | 0.772179 |

Confusion matrix:

```text
[[906, 129],
 [192, 182]]
```

The test set was reserved for final evaluation and was not used for model selection.

## 6. Model Registration

The selected fitted Random Forest pipeline was registered in the MLflow Model Registry.

| Property | Value |
|---|---|
| Registered model | `telco-churn` |
| Model version | `1` |
| Alias | `candidate` |
| Registration run | `9b547bfeaca74a038f31469aa95229b0` |

The model was registered using `mlflow.sklearn.log_model()`.

The alias was assigned using the MLflow client.

The registered model URI used for inference was:

`models:/telco-churn@candidate`

## 7. Fresh-Process Model Recovery

A separate script, `scripts/test_registered_model.py`, was created to verify model recovery.

The script:
1. Connects to the MLflow tracking server.
2. Loads the registered model using the `candidate` alias.
3. Recreates the original validation split.
4. Predicts the first ten validation records.
5. Compares the predictions with the reference predictions saved from the original fitted pipeline.

### Prediction comparison

| Original predictions | Reloaded predictions |
|---|---|
| 1 | 1 |
| 0 | 0 |
| 0 | 0 |
| 1 | 1 |
| 0 | 0 |
| 0 | 0 |
| 0 | 0 |
| 0 | 0 |
| 0 | 0 |
| 0 | 0 |

**Result: 10 out of 10 predictions matched successfully.**

The test confirmed that the registered model could be loaded and used independently of the original training process.

## 8. Persistence Verification

The MLflow tracking server was stopped and restarted using the same SQLite backend and artifact directory.

After restarting the server, `scripts/test_registered_model.py` was executed again.

The registered model loaded successfully, and all ten predictions matched the original reference predictions.

This verified the persistence of the registered model and its alias across a server restart.

## 9. Project Outputs

Important generated files include:

| File or directory | Purpose |
|---|---|
| `mlflow.db` | MLflow tracking and registry backend |
| `mlartifacts/` | MLflow artifacts |
| `reports/model_comparison.csv` | Model comparison results |
| `reports/model_comparison.json` | Model comparison results in JSON |
| `reports/final_test_metrics.json` | Final test metrics |
| `reports/reload_reference.txt` | Original reference predictions |
| `models/selected_pipeline.joblib` | Locally saved fitted pipeline |
| `models/model_metadata.json` | Selected model metadata |
| `scripts/compare_models.py` | Experiment tracking and comparison |
| `scripts/register_model.py` | Model registration and alias assignment |
| `scripts/test_registered_model.py` | Fresh-process model recovery test |

## 10. Conclusion

TP03 successfully extended the TP02 machine-learning workflow with MLflow experiment tracking and model registry functionality.

Four candidate models were compared using validation Average Precision. Random Forest achieved the highest score and was selected.

The fitted pipeline was registered as `telco-churn`, version `1`, with the alias `candidate`.

Fresh-process inference reproduced all ten reference predictions. The same result was obtained after restarting the MLflow server.

The experiment tracking, model registration, recovery and persistence requirements implemented in this workflow were successfully verified.
