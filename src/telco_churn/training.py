
import time

from .pipeline import build_pipeline
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def train_pipeline(X_train, y_train, classifier):
    """
    Build and train a preprocessing + classifier pipeline.

    Parameters:
        X_train: Training features
        y_train: Training target
        classifier: A scikit-learn classifier

    Returns:
        fitted_pipeline: The trained pipeline
        fit_duration: Time taken to train the pipeline
    """

    # Build a fresh, unfitted pipeline
    pipeline = build_pipeline(classifier)

    # Measure training time
    start_time = time.perf_counter()

    # Fit preprocessing and classifier using training data only
    pipeline.fit(X_train, y_train)

    fit_duration = time.perf_counter() - start_time

    return pipeline, fit_duration


def evaluate_pipeline(pipeline, X_valid, y_valid):
    """
    Evaluate a fitted pipeline using validation data.

    Returns:
        A dictionary containing evaluation metrics.
    """

    # Predict class labels
    predictions = pipeline.predict(X_valid)

    # Predict probabilities
    probabilities = pipeline.predict_proba(X_valid)

    # Identify the probability column for positive class (Churn = 1)
    positive_class_index = list(pipeline.classes_).index(1)
    churn_probabilities = probabilities[:, positive_class_index]

    # Calculate metrics
    metrics = {
        "Average Precision": average_precision_score(
            y_valid, churn_probabilities
        ),
        "Precision": precision_score(
            y_valid, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_valid, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_valid, predictions, zero_division=0
        ),
        "Accuracy": accuracy_score(
            y_valid, predictions
        ),
        "Confusion Matrix": confusion_matrix(
            y_valid, predictions, labels=[0, 1]
        ).tolist(),
    }

    return metrics
    
