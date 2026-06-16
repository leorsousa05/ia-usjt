"""Model factory and ensemble builder for the heart-disease classifier."""

import importlib
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score

from heart_disease.config import MODEL_CONFIG, RANDOM_STATE


def create_individual_models(
    random_state: int = RANDOM_STATE,
) -> Dict[str, BaseEstimator]:
    """Build the five configured individual classifiers.

    Estimators are instantiated from the entries in
    :data:`heart_disease.config.MODEL_CONFIG`. A ``random_state`` is injected
    only when the estimator supports it and the configuration did not already
    provide one.

    Parameters
    ----------
    random_state:
        Seed used for stochastic estimators.

    Returns
    -------
    Dict[str, BaseEstimator]
        Mapping from model name to an untrained scikit-learn estimator.
    """
    models: Dict[str, BaseEstimator] = {}
    for name, cfg in MODEL_CONFIG.items():
        module_path, class_name = cfg["class"].rsplit(".", 1)
        module = importlib.import_module(module_path)
        estimator_cls = getattr(module, class_name)

        params = dict(cfg.get("params", {}))
        if "random_state" not in params:
            # Only inject random_state if the estimator actually accepts it.
            try:
                estimator_cls(random_state=random_state)
                params["random_state"] = random_state
            except TypeError:
                pass

        models[name] = estimator_cls(**params)
    return models


class _TrainAccuracyWeightedVotingClassifier(BaseEstimator):
    """Voting classifier whose weights are the training accuracies.

    When ``weights="train_accuracy"`` is requested, each base estimator is
    trained, its accuracy on the training set is measured, and those
    accuracies are used as weights in a :class:`~sklearn.ensemble.VotingClassifier`.
    """

    def __init__(
        self,
        estimators: List[tuple],
        voting: str = "soft",
    ):
        self.estimators = estimators
        self.voting = voting
        self.voting_classifier_: Optional[VotingClassifier] = None

    def fit(self, X: Any, y: Any) -> "_TrainAccuracyWeightedVotingClassifier":
        """Fit base estimators, compute weights and fit the voting ensemble."""
        fitted_estimators: List[tuple] = []
        weights: List[float] = []

        for name, estimator in self.estimators:
            fitted = clone(estimator).fit(X, y)
            fitted_estimators.append((name, fitted))
            weights.append(float(accuracy_score(y, fitted.predict(X))))

        self.voting_classifier_ = VotingClassifier(
            estimators=fitted_estimators,
            voting=self.voting,
            weights=weights,
        )
        self.voting_classifier_.fit(X, y)
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict class labels."""
        if self.voting_classifier_ is None:
            raise RuntimeError("The estimator has not been fitted yet.")
        return self.voting_classifier_.predict(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict class probabilities."""
        if self.voting_classifier_ is None:
            raise RuntimeError("The estimator has not been fitted yet.")
        return self.voting_classifier_.predict_proba(X)

    @property
    def classes_(self) -> np.ndarray:
        if self.voting_classifier_ is None:
            raise RuntimeError("The estimator has not been fitted yet.")
        return self.voting_classifier_.classes_


def create_ensemble(
    models: Dict[str, BaseEstimator],
    voting: str = "hard",
    weights: Optional[Any] = None,
) -> BaseEstimator:
    """Build a voting ensemble from the supplied estimators.

    Parameters
    ----------
    models:
        Mapping from estimator name to a scikit-learn estimator.
    voting:
        Either ``"hard"`` for majority voting or ``"soft"`` for weighted
        probability averaging.
    weights:
        Optional list of weights or the literal ``"train_accuracy"``. When
        ``"train_accuracy"`` is passed, each estimator is fit on the training
        data and its accuracy is used as its weight (useful for soft voting).

    Returns
    -------
    BaseEstimator
        An ensemble estimator ready to be fit on scaled training data.
    """
    estimators = list(models.items())

    if weights == "train_accuracy":
        return _TrainAccuracyWeightedVotingClassifier(
            estimators=estimators, voting=voting
        )

    return VotingClassifier(estimators=estimators, voting=voting, weights=weights)
