from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
import pandas as pd

def train_and_evaluate(model, X_train, X_test, y_train, y_test, threshold=None):
    """
    Train a classification model and evaluate its performance.

    Parameters:
        model: Scikit-learn classification estimator
        X_train, X_test: Training and testing features
        y_train, y_test: Training and testing targets
        threshold: Optional classification threshold.
                   If None, uses the model's default prediction threshold.

    Returns:
        Fitted model, predictions, probabilities, metrics and confusion matrix.
    """

    # 1. Train the model
    model.fit(X_train, y_train)

    # 2. Generate predictions
    y_train_pred = model.predict(X_train)

    if hasattr(model, "predict_proba"):
        positive_class_index = list(model.classes_).index(1)
        y_test_proba = model.predict_proba(X_test)[:, positive_class_index]

        # Apply custom threshold if provided
        if threshold is not None:
            y_test_pred = (y_test_proba >= threshold).astype(int)
        else:
            y_test_pred = model.predict(X_test)

    else:
        y_test_proba = None
        y_test_pred = model.predict(X_test)

    # 3. Calculate metrics
    metrics = {
        "Training Accuracy": accuracy_score(y_train, y_train_pred),
        "Testing Accuracy": accuracy_score(y_test, y_test_pred),
        "Testing Precision": precision_score(y_test, y_test_pred, zero_division=0),
        "Testing Recall": recall_score(y_test, y_test_pred, zero_division=0),
        "Testing F1-score": f1_score(y_test, y_test_pred, zero_division=0),
        "Testing ROC-AUC": (
            roc_auc_score(y_test, y_test_proba)
            if y_test_proba is not None else None
        )
    }

    # 4. Format metrics
    metrics_df = pd.DataFrame(
        metrics.items(),
        columns=["Metric", "Score"]
    )

    # 5. Generate confusion matrix
    cm = confusion_matrix(y_test, y_test_pred)

    return {
        "model": model,
        "y_pred": y_test_pred,
        "y_pred_proba": y_test_proba,
        "metrics": metrics_df,
        "confusion_matrix": cm
    }