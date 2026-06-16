"""Preprocessing utilities for the heart-disease dataset."""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from heart_disease.config import COLUMNS, RANDOM_STATE, TARGET_COLUMN, TEST_SIZE


class PreprocessingError(Exception):
    """Raised when cleaning or transforming the dataset fails."""


@dataclass(frozen=True)
class Dataset:
    """Raw or cleaned tabular data."""

    df: pd.DataFrame
    target_column: str = "target"


@dataclass(frozen=True)
class SplitData:
    """Train/test split with scaled and unscaled features.

    The base contract fields are kept for callers that only need the split
    and scaler. The additional ``X_train_scaled``/``X_test_scaled`` fields
    hold :class:`pandas.DataFrame` versions of the scaled data so column
    names are preserved.
    """

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    scaler: object
    X_train_scaled: pd.DataFrame
    X_test_scaled: pd.DataFrame


def clean_dataset(dataset: Dataset) -> Dataset:
    """Clean a heart-disease dataset.

    Steps performed:

    1. Validate that all expected columns are present.
    2. Replace the ``"?"`` missing marker with ``NaN``.
    3. Coerce every column to a numeric dtype.
    4. Impute remaining missing values with the column median.
    5. Binarize the target: ``0`` stays ``0`` and any value ``> 0`` becomes ``1``.

    Parameters
    ----------
    dataset:
        The dataset to clean.

    Returns
    -------
    Dataset
        A new dataset with a cleaned :class:`pandas.DataFrame`.

    Raises
    ------
    PreprocessingError
        If required columns are missing.
    """
    df = dataset.df.copy()
    missing = [col for col in COLUMNS if col not in df.columns]
    if missing:
        raise PreprocessingError(f"Missing required columns: {missing}")

    df = df.replace("?", np.nan)

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    feature_cols = [col for col in df.columns if col != dataset.target_column]
    for col in feature_cols:
        median = df[col].median()
        df[col] = df[col].fillna(median)

    df[dataset.target_column] = (df[dataset.target_column] > 0).astype(int)

    return Dataset(df=df, target_column=dataset.target_column)


def split_and_scale(
    dataset: Dataset,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> SplitData:
    """Create a stratified train/test split and scale features.

    The scaler is fit on the training set and applied to both splits.
    Scaled data is returned as :class:`pandas.DataFrame` objects so feature
    names and indices are retained.

    Parameters
    ----------
    dataset:
        Cleaned dataset to split.
    test_size:
        Fraction of the data to reserve for testing.
    random_state:
        Seed for reproducible splitting.

    Returns
    -------
    SplitData
        Train/test split containing both scaled and unscaled features, the
        target series and the fitted scaler.
    """
    df = dataset.df
    X = df.drop(columns=[dataset.target_column])
    y = df[dataset.target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled_arr = scaler.fit_transform(X_train)
    X_test_scaled_arr = scaler.transform(X_test)

    X_train_scaled = pd.DataFrame(
        X_train_scaled_arr, index=X_train.index, columns=X_train.columns
    )
    X_test_scaled = pd.DataFrame(
        X_test_scaled_arr, index=X_test.index, columns=X_test.columns
    )

    return SplitData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        scaler=scaler,
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
    )
