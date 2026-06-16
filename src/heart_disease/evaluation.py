"""Classification metrics and confusion matrix utilities."""

from dataclasses import dataclass
from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


@dataclass(frozen=True)
class Metrics:
    """Classification metrics for a single model or ensemble."""

    accuracy: float
    precision: float
    recall: float
    f1_score: float


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Metrics:
    """Compute accuracy, precision, recall and F1-score.

    Parameters
    ----------
    y_true:
        Ground-truth class labels.
    y_pred:
        Predicted class labels.

    Returns
    -------
    Metrics
        Container with the four classification metrics.
    """
    return Metrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1_score=float(f1_score(y_true, y_pred, zero_division=0)),
    )


def evaluate_models(
    y_true: np.ndarray, predictions: Dict[str, np.ndarray]
) -> Dict[str, Metrics]:
    """Compute metrics for every named set of predictions.

    Parameters
    ----------
    y_true:
        Ground-truth class labels.
    predictions:
        Mapping from model name to predicted class labels.

    Returns
    -------
    Dict[str, Metrics]
        Mapping from model name to its computed metrics.
    """
    return {
        name: evaluate_predictions(y_true, y_pred)
        for name, y_pred in predictions.items()
    }


def confusion_matrix_for(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return a confusion matrix for the given labels.

    Parameters
    ----------
    y_true:
        Ground-truth class labels.
    y_pred:
        Predicted class labels.

    Returns
    -------
    np.ndarray
        A 2x2 confusion matrix.
    """
    return confusion_matrix(y_true, y_pred)
