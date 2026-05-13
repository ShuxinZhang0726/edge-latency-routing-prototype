"""Improved latency-aware routing model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from .preprocessing import FEATURE_COLUMNS, build_preprocessor


@dataclass
class LearnedLatencyRouter:
    """Predict edge/cloud latency and choose the route with lower penalized risk."""

    random_seed: int = 42
    deadline_penalty: float = 1.25
    edge_model: Pipeline | None = None
    cloud_model: Pipeline | None = None

    def fit(self, train_df: pd.DataFrame) -> "LearnedLatencyRouter":
        """Train separate lightweight regressors for edge and cloud latency."""
        self.edge_model = Pipeline(
            steps=[
                ("prep", build_preprocessor()),
                (
                    "reg",
                    RandomForestRegressor(
                        n_estimators=80,
                        max_depth=9,
                        min_samples_leaf=8,
                        random_state=self.random_seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        self.cloud_model = Pipeline(
            steps=[
                ("prep", build_preprocessor()),
                (
                    "reg",
                    RandomForestRegressor(
                        n_estimators=80,
                        max_depth=9,
                        min_samples_leaf=8,
                        random_state=self.random_seed + 1,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        x_train = train_df[FEATURE_COLUMNS]
        self.edge_model.fit(x_train, train_df["edge_latency_ms"])
        self.cloud_model.fit(x_train, train_df["cloud_latency_ms"])
        return self

    def predict_latencies(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return predicted edge and cloud latency for each job."""
        if self.edge_model is None or self.cloud_model is None:
            raise RuntimeError("Router must be fitted before prediction.")
        x = df[FEATURE_COLUMNS]
        return pd.DataFrame(
            {
                "pred_edge_latency_ms": self.edge_model.predict(x),
                "pred_cloud_latency_ms": self.cloud_model.predict(x),
            }
        )

    def route(self, df: pd.DataFrame) -> np.ndarray:
        """Choose edge or cloud using predicted latency plus deadline penalty."""
        preds = self.predict_latencies(df)
        deadline = df["deadline_ms"].to_numpy()
        edge_pred = preds["pred_edge_latency_ms"].to_numpy()
        cloud_pred = preds["pred_cloud_latency_ms"].to_numpy()

        edge_score = edge_pred + self.deadline_penalty * np.maximum(edge_pred - deadline, 0)
        cloud_score = cloud_pred + self.deadline_penalty * np.maximum(cloud_pred - deadline, 0)
        return np.where(edge_score <= cloud_score, "edge", "cloud")
