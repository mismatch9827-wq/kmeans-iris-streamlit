"""Data loading utilities for the Iris dataset."""

from sklearn.datasets import load_iris
import pandas as pd


FEATURE_COLUMNS = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]


def load_iris_dataframe() -> pd.DataFrame:
    """Load the Iris dataset into a pandas DataFrame."""
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df.columns = FEATURE_COLUMNS + ["target"]
    return df
