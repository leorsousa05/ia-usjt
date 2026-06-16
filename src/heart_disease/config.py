"""Global configuration and constants for the heart-disease classifier."""

from typing import Any, Dict, List

DATA_URL: str = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

COLUMNS: List[str] = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]

TARGET_COLUMN: str = "target"
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
MISSING_MARKER: str = "?"

MODEL_CONFIG: Dict[str, Dict[str, Any]] = {
    "KNN": {
        "class": "sklearn.neighbors.KNeighborsClassifier",
        "params": {"n_neighbors": 5},
    },
    "Naive Bayes": {
        "class": "sklearn.naive_bayes.GaussianNB",
        "params": {},
    },
    "SVM": {
        "class": "sklearn.svm.SVC",
        "params": {"probability": True, "random_state": RANDOM_STATE},
    },
    "Rede Neural MLP": {
        "class": "sklearn.neural_network.MLPClassifier",
        "params": {
            "hidden_layer_sizes": (64, 32),
            "max_iter": 1000,
            "random_state": RANDOM_STATE,
        },
    },
    "Árvore de Decisão": {
        "class": "sklearn.tree.DecisionTreeClassifier",
        "params": {"random_state": RANDOM_STATE, "max_depth": 5},
    },
}

ENSEMBLE_CONFIG: Dict[str, Dict[str, Any]] = {
    "hard": {"voting": "hard", "weights": None},
    "soft": {"voting": "soft", "weights": "train_accuracy"},
}
