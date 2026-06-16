"""Tests for heart_disease.data."""

import pytest

from heart_disease import COLUMNS
from heart_disease.data import DataLoadError, load_heart_disease_data


def test_load_heart_disease_data_shape():
    """The Cleveland dataset must have 303 rows, 14 columns and the expected names."""
    dataset = load_heart_disease_data()
    assert dataset.df.shape == (303, 14)
    assert list(dataset.df.columns) == COLUMNS


def test_load_heart_disease_data_invalid_url():
    """An unreachable/bad URL must raise DataLoadError."""
    with pytest.raises(DataLoadError):
        load_heart_disease_data(url="http://invalid.localhost/heart.data")
