"""Tests for heart_disease.preprocessing."""

import pandas as pd
import pytest

from heart_disease import COLUMNS
from heart_disease.preprocessing import (
    Dataset,
    PreprocessingError,
    clean_dataset,
    split_and_scale,
)


def test_clean_dataset_replaces_missing():
    """Missing markers '?' are imputed and the target is binarized."""
    df = pd.DataFrame(
        {
            "age": [63, 67, 67],
            "sex": [1, 1, 1],
            "cp": [1, 4, 4],
            "trestbps": [145, 160, 120],
            "chol": [233, 286, 229],
            "fbs": [1, 0, 0],
            "restecg": [2, 2, 2],
            "thalach": [150, 108, 129],
            "exang": [0, 1, 1],
            "oldpeak": [2.3, 1.5, 2.6],
            "slope": [3, 2, 2],
            "ca": ["?", 3, 2],
            "thal": [3, 2, 3],
            "target": [0, 2, 1],
        }
    )
    dataset = Dataset(df=df, target_column="target")
    cleaned = clean_dataset(dataset)

    assert not cleaned.df.isnull().values.any()
    assert cleaned.df["target"].tolist() == [0, 1, 1]


def test_clean_dataset_missing_columns():
    """A required column is missing -> PreprocessingError."""
    df = pd.DataFrame({col: [0] for col in COLUMNS if col != "ca"})
    dataset = Dataset(df=df, target_column="target")

    with pytest.raises(PreprocessingError):
        clean_dataset(dataset)


def test_split_and_scale_shapes(split_data):
    """The stratified 80/20 split yields 242 train and 61 test samples."""
    assert split_data.X_train.shape == (242, 13)
    assert split_data.X_test.shape == (61, 13)
    assert len(split_data.y_train) == 242
    assert len(split_data.y_test) == 61
    assert hasattr(split_data.scaler, "mean_")


def test_split_and_scale_stratify(cleaned_dataset, split_data):
    """Class proportions in train/test are close to the overall proportion."""
    overall = cleaned_dataset.df["target"].mean()
    train_prop = split_data.y_train.mean()
    test_prop = split_data.y_test.mean()

    assert abs(train_prop - overall) < 0.05
    assert abs(test_prop - overall) < 0.05
