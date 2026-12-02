# Telco Customer Churn

## 1. Project Overview

This project establishes a reproducible data science workflow using the IBM Telco Customer Churn dataset.

The objective is to build a reliable foundation for future customer churn analysis and machine learning.

**TP01 focuses on project setup, data provenance, dataset inspection, and environment reproducibility. No data cleaning or model training is performed at this stage.**

## 2. Project Structure

telco-churn/
├── data/
│   └── raw/
│       └── telco.csv
├── evidence/
│   └── tp01/
├── models/
│   ├── selected_pipeline.joblib
│   └── model_metadata.json
├── references/
│   └── data_source.md
├── reports/
│   ├── figures/
│   ├── data_overview.json
│   ├── model_comparison.csv
│   ├── model_comparison.json
│   ├── model_selection.md
│   ├── final_test_metrics.json
│   └── reload_reference.txt
├── scripts/
│   ├── inspect_data.py
│   ├── split_data.py
│   ├── first_model.py
│   ├── test_pipeline.py
│   ├── compare_models.py
│   ├── test_training.py
│   └── test_reload.py
├── src/
│   └── telco_churn/
│       ├── __init__.py
│       ├── data.py
│       ├── splitting.py
│       ├── pipeline.py
│       └── training.py
├── .gitignore
├── README.md
├── pyproject.toml
└── uv.lock

## 3. Requirements

- Python 3.12
- Git
- uv package manager

## 4. Environment Setup

Clone the repository:

```powershell
git clone https://github.com/Devaki-K/telco-churn.git
cd telco-churn
```

Install the dependencies using the lock file:

```powershell
uv sync --locked
```

Verify Python:

```powershell
uv run python --version
```

## 5. Dataset

The project uses the IBM Telco Customer Churn dataset.

**Source repository:**

https://github.com/IBM/telco-customer-churn-on-icp4d

**Dataset download:**

https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/1fd6fd70906479be1712e64cfc0ea89f58466629/data/Telco-Customer-Churn.csv

Save the downloaded file as:

`data/raw/telco.csv`

The original dataset is excluded from Git and should remain unchanged.

**Expected SHA-256:**

`16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91`

Verify the dataset:

```powershell
Get-FileHash .\data\raw\telco.csv -Algorithm SHA256
```

See `references/data_source.md` for dataset provenance and details.

## 6. Dataset Inspection

Run the inspection script:

```powershell
uv run python .\scripts\inspect_data.py
```

The script generates:

`reports/data_overview.json`

The inspection includes:

- Dataset dimensions and column data types
- Target variable distribution
- Duplicate customer identifiers
- Missing and empty values
- Dataset SHA-256 hash
- Python and environment information

## 7. Reproducibility

The project uses `uv.lock` to record exact dependency versions.

Recreate the environment using:

```powershell
uv sync --locked
```

Run the inspection script again to verify that the dataset and inspection results remain consistent.

## 8. Current Scope: TP01

- Project and environment setup
- Dataset provenance and integrity verification
- Initial dataset inspection
- Reproducible environment recreation
- Git workflow and project documentation

Data cleaning, feature engineering, data splitting, and model training are outside the scope of TP01.

## 9. TP02: Machine Learning Workflow

TP02 extends the initial dataset inspection workflow into a reusable machine-learning pipeline for customer churn prediction.

The workflow includes:

- Data loading and numeric validation
- Reproducible stratified train, validation and test splitting
- Feature preparation
- Numerical and categorical preprocessing
- Baseline and classifier training
- Model comparison and selection
- Final evaluation on the reserved test set
- Saving and reloading the fitted pipeline for inference

## 10. Data Splitting

The dataset is divided using stratified sampling with random seed `42`.

| Split | Records | Allocation |
|---|---:|---:|
| Training | 4,225 | 60% |
| Validation | 1,409 | 20% |
| Test | 1,409 | 20% |

Customer IDs are retained for split verification but excluded from model features. The three splits have no overlapping customer IDs.

## 11. Features and Preprocessing

Six features are used for model training.

**Numerical features**
- `tenure`
- `MonthlyCharges`
- `TotalCharges`

**Categorical features**
- `Contract`
- `InternetService`
- `PaymentMethod`

Preprocessing is implemented using scikit-learn pipelines and a `ColumnTransformer`.

| Feature type | Processing |
|---|---|
| Numerical | Median imputation |
| Numerical | Standard scaling |
| Categorical | Most-frequent imputation |
| Categorical | One-hot encoding |

The encoder uses `handle_unknown="ignore"` to support previously unseen categories.

All preprocessing steps are fitted on training data only.

## 12. Model Comparison and Selection

Four approaches are compared using the same feature set and data splits:

- Majority-class baseline (`DummyClassifier`)
- Logistic Regression
- Decision Tree
- Random Forest

Average Precision is selected as the primary model-selection metric because the positive class is customer churn (`Yes`).

The Random Forest achieved the highest validation Average Precision and was selected.

| Model | Validation Average Precision |
|---|---:|
| Random Forest | 0.6579 |
| Logistic Regression | 0.6475 |
| Decision Tree | 0.6033 |
| Majority Baseline | 0.2654 |

Additional metrics include precision, recall, F1-score, accuracy, confusion matrix and fitting duration.

## 13. Final Test Evaluation

The selected Random Forest pipeline was evaluated on the reserved test set after model selection.

| Metric | Test result |
|---|---:|
| Average Precision | 0.6145 |
| Precision | 0.5852 |
| Recall | 0.4866 |
| F1-score | 0.5314 |
| Accuracy | 0.7722 |

Confusion matrix (labels `[0, 1]`):

```text
[[906, 129],
 [192, 182]]
```

The test set was not used for model selection.

## 14. Saved Model and Inference

The selected fitted pipeline is saved at:

`models/selected_pipeline.joblib`

Model metadata is saved at:

`models/model_metadata.json`

The complete pipeline contains both preprocessing and the trained classifier. It can be loaded in a separate Python process and used for predictions without retraining.

Run the training and comparison workflow:

```powershell
uv run python scripts/compare_models.py
```

Run the saved-model inference and reload checks:

```powershell
uv run python scripts/test_reload.py
```

New customer data must contain the six required model features.

## 15. Reliability Checks

The workflow includes checks for:

- Disjoint customer IDs across the three splits
- Imputation statistics learned from training data only
- Scaling statistics learned from training data only
- Predictions without refitting preprocessing
- Missing categorical values
- Previously unseen categorical values
- Missing required input columns
- Agreement between predictions from the original and reloaded pipeline

## 16. Project Scope

**TP01 — Project Setup and Data Inspection**
- Project and environment setup
- Dataset provenance and integrity verification
- Initial dataset inspection
- Reproducible environment configuration

**TP02 — Reusable Machine Learning Workflow**
- Data validation and splitting
- Preprocessing pipeline construction
- Baseline and classifier comparison
- Validation-based model selection
- Final test evaluation
- Model persistence, metadata and inference verification

Future work may include threshold analysis, feature engineering and further model improvements using validation data.

## 17. TP03: Experiment Tracking and Model Registry with MLflow

TP03 extends the machine-learning workflow with experiment tracking, model comparison, model registration and reproducible model recovery using MLflow 3.x.

### 17.1 MLflow Configuration

The project uses a local MLflow tracking server with:

- Backend store: SQLite (`mlflow.db`)
- Artifact storage: `mlartifacts/`
- Tracking URI: `http://127.0.0.1:5000`
- Experiment name: `telco-churn-tp03`

Start the MLflow server from the project root:

```powershell
uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts
```

Open the MLflow UI at:

`http://127.0.0.1:5000`

Keep the server running in a separate terminal while executing the experiment scripts.

### 17.2 Experiment Tracking

Four candidate models are evaluated and logged as separate MLflow runs:

- Majority Baseline
- Logistic Regression
- Decision Tree
- Random Forest

The experiment logs:

- Model type and hyperparameters
- Random seed and decision threshold
- Validation metrics and fitting duration
- Git commit hash and dataset SHA-256
- Training and validation dataset inputs
- Confusion matrix images
- Provenance information

Average Precision on the validation set is the primary model-selection metric.

### 17.3 Validation Results

| Model | Average Precision | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.657901 | 0.664384 | 0.518717 | 0.582583 | 0.802697 |
| Logistic Regression | 0.647466 | 0.664430 | 0.529412 | 0.589286 | 0.804116 |
| Decision Tree | 0.603324 | 0.630252 | 0.601604 | 0.615595 | 0.800568 |
| Majority Baseline | 0.265436 | 0.000000 | 0.000000 | 0.000000 | 0.734564 |

Random Forest is selected because it achieved the highest validation Average Precision.

### 17.4 Model Registration

The selected Random Forest pipeline is registered in the MLflow Model Registry under the name `telco-churn`.

- Registered model: `telco-churn`
- Model version: `1`
- Alias: `candidate`

The alias provides a stable reference for loading the selected model:

```python
model = mlflow.pyfunc.load_model("models:/telco-churn@candidate")
```

### 17.5 Model Recovery Verification

A separate Python process loads the registered model using the `candidate` alias and compares its predictions with the predictions saved from the original fitted pipeline.

All 10 validation predictions matched.

The MLflow server was then stopped and restarted using the same SQLite backend and artifact directory. The registered model was loaded again, and all 10 predictions still matched.

This verifies model recovery and persistence across server restarts.

### 17.6 Reproducing TP03

From the project root:

1. Start the MLflow tracking server using the command in Section 17.1.
2. Run the experiment comparison:

```powershell
uv run python scripts/compare_models.py
```

3. Register the selected pipeline:

```powershell
uv run python scripts/register_model.py
```

4. Verify the registered model in a fresh process:

```powershell
uv run python scripts/test_registered_model.py
```

### 17.7 TP03 Outputs

- `mlflow.db` — local MLflow tracking database (not committed).
- `mlartifacts/` — MLflow artifacts (not committed).
- `scripts/register_model.py` — registers the selected pipeline.
- `scripts/test_registered_model.py` — verifies model recovery.
- `reports/model_comparison.csv` and `reports/model_comparison.json` — candidate comparison results.
- `reports/tp03_summary.md` — experiment summary and evidence.
- `reports/reload_reference.txt` — reference predictions for recovery verification.

The local tracking database and artifact directory are excluded from Git. The scripts and reports provide the reproducible workflow and recorded results.