"""Evaluation metrics for routing policies."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def realized_latency(df: pd.DataFrame, routes: np.ndarray) -> np.ndarray:
    """Return realized latency from simulated ground truth for chosen routes."""
    return np.where(routes == "edge", df["edge_latency_ms"].to_numpy(), df["cloud_latency_ms"].to_numpy())


def realized_cost(df: pd.DataFrame, routes: np.ndarray) -> np.ndarray:
    """Return a simple normalized compute/network cost for chosen routes.

    Edge processing has lower network cost but can become inefficient under load.
    Cloud processing has a fixed transfer premium.
    """
    edge_cost = 1.0 + 0.7 * df["edge_load"].to_numpy() + 0.002 * df["packet_kb"].to_numpy()
    cloud_cost = 1.25 + 0.004 * df["packet_kb"].to_numpy()
    return np.where(routes == "edge", edge_cost, cloud_cost)


def evaluate_policy(df: pd.DataFrame, routes: np.ndarray, method_name: str) -> Dict[str, float | str]:
    """Compute latency, deadline, and cost metrics."""
    latency = realized_latency(df, routes)
    cost = realized_cost(df, routes)
    violations = latency > df["deadline_ms"].to_numpy()
    cloud_share = np.mean(routes == "cloud")
    return {
        "method": method_name,
        "avg_latency_ms": float(np.mean(latency)),
        "p95_latency_ms": float(np.percentile(latency, 95)),
        "violation_rate": float(np.mean(violations)),
        "avg_cost": float(np.mean(cost)),
        "cloud_share": float(cloud_share),
    }


def compare_policies(df: pd.DataFrame, route_map: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Evaluate multiple policies and return a tidy metrics table."""
    rows = [evaluate_policy(df, routes, name) for name, routes in route_map.items()]
    return pd.DataFrame(rows).sort_values("violation_rate").reset_index(drop=True)
