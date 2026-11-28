from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def build_preprocessor(
    features: pd.DataFrame,
    categorical_columns: Sequence[str] | None = None,
    max_categories: int | None = None,
) -> ColumnTransformer:
    """Build a train-fitted transformer while preserving readable feature names."""
    if categorical_columns is None:
        categorical = features.select_dtypes(
            include=["object", "str", "category", "bool"]
        ).columns.tolist()
    else:
        categorical = list(categorical_columns)
        missing = sorted(set(categorical) - set(features.columns))
        if missing:
            raise ValueError(f"Configured categorical columns are missing: {missing}")
    numeric = [column for column in features.columns if column not in categorical]

    numeric_pipeline = Pipeline(
        [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist" if max_categories else "ignore",
                    max_categories=max_categories,
                    sparse_output=True,
                    dtype="float32",
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ],
        remainder="drop",
        sparse_threshold=1.0,
        verbose_feature_names_out=False,
    )
