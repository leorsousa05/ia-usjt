# Design: Refactor Heart-Disease Classifier into a Modular Architecture

## Overview
We will reorganize the monolithic notebook/report/slide generators into a clean, layered Python package. The package exposes a single high-level pipeline that produces deterministic results. Generator scripts (notebook, PDF, slides) become thin presentation layers on top of the pipeline.

## Proposed Directory & File Structure

```
/home/arch/codes/usjt-AI/
├── .git/
├── README.md                                    (Modified)
├── requirements.txt                             (New)
├── pyproject.toml                               (New)
├── projeto_comite_classificadores.ipynb         (Modified - regenerated)
├── relatorio_comite_classificadores.pdf         (Modified - regenerated)
├── slides_apresentacao.html                     (Modified - regenerated)
├── abrir_slides.py                              (Modified - moved or kept at root)
├── gerar_notebook.py                            (Modified)
├── gerar_relatorio.py                           (Modified)
├── gerar_slides.py                              (New)
├── src/                                         (New)
│   └── heart_disease/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── preprocessing.py
│       ├── models.py
│       ├── evaluation.py
│       ├── reporting.py
│       ├── presentation.py
│       └── pipeline.py
├── tests/                                       (New)
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_data.py
│   ├── test_preprocessing.py
│   ├── test_models.py
│   ├── test_evaluation.py
│   └── test_pipeline.py
└── specs/                                       (New)
    ├── changes/001-refactor-modular-architecture/
    │   ├── .spec.yaml
    │   ├── proposal.md
    │   ├── specs/spec.md
    │   ├── design.md
    │   └── tasks.md
    └── decisions/001-why-modular-monolith.md
```

## Code Architecture & Design Patterns

- **Architecture Model:** Modular Monolith.
  - Each domain concern lives in its own module under `src/heart_disease/`.
  - No layer depends on presentation generators; generators depend only on `pipeline` and `reporting`/`presentation`.
  - This keeps the ML core testable without Jupyter, PDF, or HTML tooling.

- **Design Patterns Used:**
  - **Strategy:** model registry in `models.py` allows swapping classifiers without changing training/evaluation code.
  - **Factory:** `create_models()` and `create_ensemble()` build configured scikit-learn estimators from `config.py`.
  - **Pipeline:** scikit-learn `Pipeline` objects wrap scaling + model for deterministic, reproducible training.
  - **Template Method:** `pipeline.run_experiment()` defines the fixed high-level steps while delegating details to domain modules.

## Data Model

```python
from dataclasses import dataclass
from typing import Dict, List
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator


@dataclass(frozen=True)
class Dataset:
    """Raw or cleaned tabular data."""
    df: pd.DataFrame
    target_column: str = "target"


@dataclass(frozen=True)
class SplitData:
    """Train/test split with optionally scaled features."""
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    scaler: object  # fitted StandardScaler or None


@dataclass(frozen=True)
class ModelResult:
    """Predictions and fitted estimator for one model/ensemble."""
    name: str
    estimator: BaseEstimator
    predictions: np.ndarray
    probabilities: np.ndarray | None


@dataclass(frozen=True)
class Metrics:
    """Classification metrics for one model."""
    accuracy: float
    precision: float
    recall: float
    f1_score: float


@dataclass(frozen=True)
class ExperimentResult:
    """Complete output of the experiment."""
    dataset: Dataset
    split: SplitData
    individual_results: List[ModelResult]
    ensemble_results: List[ModelResult]
    metrics: Dict[str, Metrics]
    confusion_matrices: Dict[str, np.ndarray]
```

## API Contracts

```python
# src/heart_disease/config.py
DATA_URL: str
COLUMNS: List[str]
RANDOM_STATE: int
TEST_SIZE: float
MODEL_CONFIG: Dict[str, Dict[str, Any]]

# src/heart_disease/data.py
def load_heart_disease_data(url: str = DATA_URL, columns: List[str] = COLUMNS) -> Dataset:
    """Download or load the Cleveland dataset and return a typed Dataset."""

# src/heart_disease/preprocessing.py
def clean_dataset(dataset: Dataset) -> Dataset:
    """Replace '?' with NaN, coerce to numeric, binarize target."""

def split_and_scale(dataset: Dataset, test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE) -> SplitData:
    """Stratified train/test split + StandardScaler fit on train."""

# src/heart_disease/models.py
def create_individual_models(random_state: int = RANDOM_STATE) -> Dict[str, BaseEstimator]:
    """Return a dict of named scikit-learn estimators."""

def create_ensemble(models: Dict[str, BaseEstimator], voting: str = "hard", weights: List[float] | None = None) -> BaseEstimator:
    """Build a VotingClassifier from the provided estimators."""

# src/heart_disease/evaluation.py
def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Metrics:
    """Compute accuracy, precision, recall, F1."""

def evaluate_models(y_true: np.ndarray, predictions: Dict[str, np.ndarray]) -> Dict[str, Metrics]:
    """Compute metrics for every model."""

def confusion_matrix_for(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return a scikit-learn confusion matrix."""

# src/heart_disease/pipeline.py
def run_experiment(random_state: int = RANDOM_STATE) -> ExperimentResult:
    """Run the complete experiment and return structured results."""
```

## Flow Diagrams

### Full Experiment Pipeline
1. `load_heart_disease_data()` downloads/loads the raw CSV.
2. `clean_dataset()` replaces missing markers, converts types, binarizes target.
3. `split_and_scale()` produces stratified train/test sets and a fitted scaler.
4. `create_individual_models()` builds the five base classifiers.
5. For each classifier:
   - Fit on scaled training data.
   - Predict on scaled test data.
   - Store predictions and estimator.
6. `create_ensemble()` builds hard-voting and soft-voting ensembles.
7. Fit ensembles and store predictions.
8. `evaluate_models()` computes metrics for every model and ensemble.
9. `confusion_matrix_for()` computes confusion matrices.
10. Return `ExperimentResult`.

### Notebook Generation
1. `pipeline.run_experiment()` produces `ExperimentResult`.
2. `reporting.build_notebook_cells(result)` creates Markdown/code cells from data.
3. `nbformat` writes `projeto_comite_classificadores.ipynb`.

### PDF Generation
1. `pipeline.run_experiment()` produces `ExperimentResult`.
2. `reporting.format_metrics_table(result.metrics)` creates table rows.
3. `reporting.format_text_sections()` returns section paragraphs.
4. `fpdf2` writes `relatorio_comite_classificadores.pdf`.

### Slide Generation
1. `pipeline.run_experiment()` produces `ExperimentResult`.
2. `presentation.to_slide_context(result)` serializes metrics into a JSON/dict.
3. A Jinja2 template renders `slides_apresentacao.html`.

## State Management
- No persistent application state.
- All intermediate state is held in `ExperimentResult` and passed explicitly.
- `random_state` is injected from `config.py` and propagated to every stochastic estimator.

## Error Handling
- `load_heart_disease_data()` raises `DataLoadError` if the network request fails or the file is malformed.
- `clean_dataset()` raises `PreprocessingError` if required columns are missing.
- Tests assert expected shapes and metric ranges; any regression fails the build.

## Performance Considerations
- Dataset is tiny (303 rows × 14 columns); vectorized scikit-learn operations are instantaneous.
- No caching layer required.
- HTML/PDF generation remains synchronous and local.

## Security Considerations
- Dataset is public UCI data; no PII or secrets.
- No network exposure beyond the local `abrir_slides.py` server on `localhost:8000`.
- No user input is evaluated; all parameters come from `config.py`.
