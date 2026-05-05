import numpy as np
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    hamming_loss,
)
from typing import Dict, List


def evaluate_model(
    predictions: np.ndarray,
    labels: np.ndarray,
    label_names: List[str],
    threshold: float = 0.5,
) -> Dict:
    """
    Evaluate multi-label classification model.

    Args:
        predictions: probability scores (N, num_conditions)
        labels: ground truth binary labels (N, num_conditions)
        label_names: condition names
        threshold: detection threshold

    Returns:
        Dictionary of metrics
    """
    binary_preds = (predictions >= threshold).astype(int)
    binary_labels = labels.astype(int)

    # Per-class metrics
    per_class = {}
    for i, name in enumerate(label_names):
        per_class[name] = {
            "precision": float(precision_score(binary_labels[:, i], binary_preds[:, i], zero_division=0)),
            "recall": float(recall_score(binary_labels[:, i], binary_preds[:, i], zero_division=0)),
            "f1": float(f1_score(binary_labels[:, i], binary_preds[:, i], zero_division=0)),
        }

    # Macro averages
    f1_macro = float(f1_score(binary_labels, binary_preds, average="macro", zero_division=0))
    precision_macro = float(precision_score(binary_labels, binary_preds, average="macro", zero_division=0))
    recall_macro = float(recall_score(binary_labels, binary_preds, average="macro", zero_division=0))
    h_loss = float(hamming_loss(binary_labels, binary_preds))

    return {
        "f1_macro": f1_macro,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "hamming_loss": h_loss,
        "per_class": per_class,
    }
