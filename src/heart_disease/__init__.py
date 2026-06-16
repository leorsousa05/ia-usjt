"""Heart Disease Classifier package.

A modular Python package for the USJT A3 assignment that builds and evaluates
an ensemble of classifiers to predict heart disease from the Cleveland UCI
dataset.
"""

__version__ = "1.0.0"

from heart_disease.config import (
    COLUMNS,
    DATA_URL,
    ENSEMBLE_CONFIG,
    MISSING_MARKER,
    MODEL_CONFIG,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from heart_disease.data import DataLoadError, load_heart_disease_data
from heart_disease.evaluation import (
    Metrics,
    confusion_matrix_for,
    evaluate_models,
    evaluate_predictions,
)
from heart_disease.models import create_ensemble, create_individual_models
from heart_disease.pipeline import ExperimentResult, run_experiment
from heart_disease.presentation import to_slide_context
from heart_disease.preprocessing import PreprocessingError, clean_dataset, split_and_scale
from heart_disease.reporting import build_notebook_cells, format_metrics_table

__all__ = [
    "COLUMNS",
    "DATA_URL",
    "ENSEMBLE_CONFIG",
    "MISSING_MARKER",
    "MODEL_CONFIG",
    "RANDOM_STATE",
    "TARGET_COLUMN",
    "TEST_SIZE",
    "build_notebook_cells",
    "clean_dataset",
    "confusion_matrix_for",
    "create_ensemble",
    "create_individual_models",
    "DataLoadError",
    "evaluate_models",
    "evaluate_predictions",
    "ExperimentResult",
    "format_metrics_table",
    "load_heart_disease_data",
    "Metrics",
    "PreprocessingError",
    "run_experiment",
    "split_and_scale",
    "to_slide_context",
]
