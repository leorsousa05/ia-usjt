"""Tests for heart_disease.evaluation."""

import numpy as np

from heart_disease.evaluation import confusion_matrix_for, evaluate_predictions


def test_evaluate_predictions_perfect():
    """Perfect predictions yield metrics equal to 1.0."""
    y = np.array([0, 0, 1, 1])
    metrics = evaluate_predictions(y, y)

    assert metrics.accuracy == 1.0
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.f1_score == 1.0


def test_evaluate_predictions_zeros():
    """Only negative labels -> precision/recall/f1 collapse to 0.0."""
    y_true = np.array([0, 0, 0, 0])
    y_pred = np.array([0, 0, 0, 0])
    metrics = evaluate_predictions(y_true, y_pred)

    assert metrics.accuracy == 1.0
    assert metrics.precision == 0.0
    assert metrics.recall == 0.0
    assert metrics.f1_score == 0.0


def test_confusion_matrix_shape():
    """Binary problems produce a 2x2 confusion matrix."""
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    cm = confusion_matrix_for(y_true, y_pred)

    assert cm.shape == (2, 2)
