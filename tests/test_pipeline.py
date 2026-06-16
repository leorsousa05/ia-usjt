"""Tests for heart_disease.pipeline."""

import pytest

from heart_disease.pipeline import run_experiment

EXPECTED_KEYS = {
    "KNN",
    "Naive Bayes",
    "SVM",
    "Rede Neural MLP",
    "Árvore de Decisão",
    "Comitê Hard Voting",
    "Comitê Soft Voting",
}

EXPECTED_METRICS = {
    "KNN": (0.8852, 0.8000, 1.0000, 0.8889),
    "Naive Bayes": (0.8689, 0.7941, 0.9643, 0.8710),
    "SVM": (0.8525, 0.8065, 0.8929, 0.8475),
    "Rede Neural MLP": (0.8525, 0.7714, 0.9643, 0.8571),
    "Árvore de Decisão": (0.7705, 0.7059, 0.8571, 0.7742),
    "Comitê Hard Voting": (0.8361, 0.7647, 0.9286, 0.8387),
    "Comitê Soft Voting": (0.8361, 0.7500, 0.9643, 0.8438),
}


def test_run_experiment_keys():
    """The experiment metrics must contain one entry per model/ensemble."""
    result = run_experiment()

    assert set(result.metrics.keys()) == EXPECTED_KEYS


def test_run_experiment_metrics_regression():
    """Metrics match the reference table within 1e-3."""
    result = run_experiment()

    for name, (accuracy, precision, recall, f1) in EXPECTED_METRICS.items():
        metrics = result.metrics[name]
        assert metrics.accuracy == pytest.approx(accuracy, abs=1e-3), name
        assert metrics.precision == pytest.approx(precision, abs=1e-3), name
        assert metrics.recall == pytest.approx(recall, abs=1e-3), name
        assert metrics.f1_score == pytest.approx(f1, abs=1e-3), name
