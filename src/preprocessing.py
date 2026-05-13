"""Preprocessing utilities for routing policies."""

from __future__ import annotations

from typing import List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURE_COLUMNS: List[str] = [
    "sensor_type",
    "region",
    "hour",
    "rush_hour",
    "event_burst",
    "packet_kb",
    "compute_units",
    "edge_load",
    "wireless_ms",
    "cloud_network_ms",
    "deadline_ms",
]

NUMERIC_COLUMNS: List[str] = [
    "region",
    "hour",
    "rush_hour",
    "event_burst",
    "packet_kb",
    "compute_units",
    "edge_load",
    "wireless_ms",
    "cloud_network_ms",
    "deadline_ms",
]

CATEGORICAL_COLUMNS: List[str] = ["sensor_type"]


def build_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn preprocessing pipeline."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLUMNS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
        ]
    )


def split_workload(df: pd.DataFrame, test_size: float = 0.35, random_seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split workload into train and test sets."""
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_seed, shuffle=True)
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
