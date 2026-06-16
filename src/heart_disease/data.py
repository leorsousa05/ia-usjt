"""Data loading utilities for the heart-disease classifier."""

from typing import List

import pandas as pd

from heart_disease.config import COLUMNS, DATA_URL
from heart_disease.preprocessing import Dataset


class DataLoadError(Exception):
    """Raised when the dataset cannot be downloaded or parsed."""


def load_heart_disease_data(
    url: str = DATA_URL, columns: List[str] = COLUMNS
) -> Dataset:
    """Download the Cleveland heart-disease dataset from ``url``.

    The UCI file is headerless, so ``columns`` is used to name the fields.
    Any failure during download or parsing is wrapped in a
    :class:`DataLoadError`.

    Parameters
    ----------
    url:
        Location of the raw ``processed.cleveland.data`` file.
    columns:
        Ordered list of column names to apply to the CSV.

    Returns
    -------
    Dataset
        A typed container holding the raw tabular data.
    """
    try:
        df = pd.read_csv(url, names=columns)
    except Exception as exc:  # pragma: no cover - depends on network
        raise DataLoadError(f"Failed to load dataset from {url}: {exc}") from exc
    return Dataset(df=df, target_column="target")
