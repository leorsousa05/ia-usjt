"""Shared pytest fixtures for the heart_disease package."""

import pytest

from heart_disease.data import load_heart_disease_data
from heart_disease.preprocessing import clean_dataset, split_and_scale


@pytest.fixture(scope="module")
def raw_dataset():
    """Real raw Cleveland heart-disease dataset."""
    return load_heart_disease_data()


@pytest.fixture(scope="module")
def cleaned_dataset(raw_dataset):
    """Cleaned version of the real dataset."""
    return clean_dataset(raw_dataset)


@pytest.fixture(scope="module")
def split_data(cleaned_dataset):
    """Stratified train/test split with scaled features."""
    return split_and_scale(cleaned_dataset)
