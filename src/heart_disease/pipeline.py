"""High-level experiment orchestration for the heart-disease classifier."""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from sklearn.base import BaseEstimator

from heart_disease.config import ENSEMBLE_CONFIG, RANDOM_STATE
from heart_disease.data import DataLoadError, load_heart_disease_data
from heart_disease.evaluation import (
    Metrics,
    confusion_matrix_for,
    evaluate_models,
)
from heart_disease.models import create_ensemble, create_individual_models
from heart_disease.preprocessing import (
    Dataset,
    PreprocessingError,
    SplitData,
    clean_dataset,
    split_and_scale,
)


@dataclass(frozen=True)
class ModelResult:
    """Predictions and fitted estimator for one model or ensemble."""

    name: str
    estimator: BaseEstimator
    predictions: np.ndarray
    probabilities: np.ndarray | None


@dataclass(frozen=True)
class ExperimentResult:
    """Complete structured output of a heart-disease experiment."""

    dataset: Dataset
    split: SplitData
    individual_results: List[ModelResult]
    ensemble_results: List[ModelResult]
    metrics: Dict[str, Metrics]
    confusion_matrices: Dict[str, np.ndarray]


_ENSEMBLE_DISPLAY_NAMES = {
    "hard": "Comitê Hard Voting",
    "soft": "Comitê Soft Voting",
}


def run_experiment(random_state: int = RANDOM_STATE) -> ExperimentResult:
    """Run the full heart-disease classification experiment.

    The pipeline executes, in order: data loading, cleaning, stratified
    train/test split with feature scaling, training of the five individual
    classifiers, training of hard- and soft-voting ensembles, and finally
    metric and confusion-matrix computation.

    Parameters
    ----------
    random_state:
        Seed controlling every stochastic step for reproducible results.

    Returns
    -------
    ExperimentResult
        A structured object holding the dataset, split, trained estimators,
        predictions, metrics and confusion matrices.

    Raises
    ------
    DataLoadError
        If the dataset cannot be downloaded or parsed.
    PreprocessingError
        If the dataset is missing required columns or cannot be cleaned.
    """
    raw_dataset = load_heart_disease_data()
    cleaned_dataset = clean_dataset(raw_dataset)
    split = split_and_scale(cleaned_dataset, random_state=random_state)

    models = create_individual_models(random_state=random_state)

    individual_results: List[ModelResult] = []
    predictions: Dict[str, np.ndarray] = {}

    for name, estimator in models.items():
        estimator.fit(split.X_train_scaled, split.y_train)
        y_pred = estimator.predict(split.X_test_scaled)
        probabilities = _positive_class_probabilities(estimator, split.X_test_scaled)

        individual_results.append(
            ModelResult(
                name=name,
                estimator=estimator,
                predictions=y_pred,
                probabilities=probabilities,
            )
        )
        predictions[name] = y_pred

    ensemble_results: List[ModelResult] = []
    for key, cfg in ENSEMBLE_CONFIG.items():
        display_name = _ENSEMBLE_DISPLAY_NAMES[key]
        ensemble = create_ensemble(
            models, voting=cfg["voting"], weights=cfg["weights"]
        )
        ensemble.fit(split.X_train_scaled, split.y_train)
        y_pred = ensemble.predict(split.X_test_scaled)
        probabilities = _positive_class_probabilities(
            ensemble, split.X_test_scaled
        ) if cfg["voting"] == "soft" else None

        ensemble_results.append(
            ModelResult(
                name=display_name,
                estimator=ensemble,
                predictions=y_pred,
                probabilities=probabilities,
            )
        )
        predictions[display_name] = y_pred

    metrics = evaluate_models(split.y_test, predictions)
    confusion_matrices = {
        name: confusion_matrix_for(split.y_test, y_pred)
        for name, y_pred in predictions.items()
    }

    return ExperimentResult(
        dataset=cleaned_dataset,
        split=split,
        individual_results=individual_results,
        ensemble_results=ensemble_results,
        metrics=metrics,
        confusion_matrices=confusion_matrices,
    )


def _positive_class_probabilities(
    estimator: BaseEstimator, X: np.ndarray
) -> np.ndarray | None:
    """Return the probability of the positive class when available."""
    if not hasattr(estimator, "predict_proba"):
        return None
    probabilities = estimator.predict_proba(X)
    if probabilities.shape[1] < 2:
        return None
    return probabilities[:, 1]
