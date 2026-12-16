from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(y_true, y_pred):
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, pos_label="Approved", zero_division=0
        ),
        "Recall": recall_score(y_true, y_pred, pos_label="Approved", zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, pos_label="Approved", zero_division=0),
    }

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=["Rejected", "Approved"],
            zero_division=0,
        )
    )
    print("Confusion Matrix (Rejected, Approved):")
    print(confusion_matrix(y_true, y_pred, labels=["Rejected", "Approved"]))

    return metrics
