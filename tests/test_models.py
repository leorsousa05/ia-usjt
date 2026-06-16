"""Tests for heart_disease.models."""

from sklearn.datasets import make_classification
from sklearn.ensemble import VotingClassifier

from heart_disease.models import create_ensemble, create_individual_models

EXPECTED_NAMES = [
    "KNN",
    "Naive Bayes",
    "SVM",
    "Rede Neural MLP",
    "Árvore de Decisão",
]


def test_create_individual_models_count():
    """Factory returns exactly the five configured estimators."""
    models = create_individual_models()

    assert len(models) == 5
    assert list(models.keys()) == EXPECTED_NAMES


def test_create_ensemble_hard():
    """A hard-voting ensemble is a VotingClassifier configured as hard."""
    models = create_individual_models()
    ensemble = create_ensemble(models, voting="hard")

    assert isinstance(ensemble, VotingClassifier)
    assert ensemble.voting == "hard"


def test_create_ensemble_soft():
    """Soft voting with weights='train_accuracy' builds a weighted VotingClassifier."""
    models = create_individual_models()
    ensemble = create_ensemble(models, voting="soft", weights="train_accuracy")

    assert ensemble.voting == "soft"

    X, y = make_classification(
        n_samples=50,
        n_features=13,
        n_informative=10,
        n_classes=2,
        random_state=42,
    )
    ensemble.fit(X, y)

    internal = ensemble.voting_classifier_
    assert isinstance(internal, VotingClassifier)
    assert internal.voting == "soft"
    assert internal.weights is not None
    assert len(internal.weights) == len(models)
