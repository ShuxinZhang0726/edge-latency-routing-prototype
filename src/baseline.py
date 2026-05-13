"""Baseline routing policy."""

from __future__ import annotations

import numpy as np
import pandas as pd


def nearest_edge_baseline(df: pd.DataFrame, overload_threshold: float = 0.78) -> np.ndarray:
    """Route jobs to edge unless the nearest edge node appears overloaded.

    This reflects a simple engineering heuristic: prefer the low network latency
    of a local edge node, but fall back to cloud when load is visibly high.
    """
    return np.where(df["edge_load"].to_numpy() > overload_threshold, "cloud", "edge")
