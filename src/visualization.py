"""Visualization helpers for experiment outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def save_metric_barplot(metrics: pd.DataFrame, output_path: str | Path, metric: str = "violation_rate") -> None:
    """Save a bar plot for one metric."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(metrics["method"], metrics[metric])
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_title(f"Policy comparison: {metric}")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_latency_distribution(df: pd.DataFrame, output_path: str | Path) -> None:
    """Save a compact latency distribution plot for edge and cloud ground truth."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["edge_latency_ms"], bins=35, alpha=0.65, label="edge")
    ax.hist(df["cloud_latency_ms"], bins=35, alpha=0.65, label="cloud")
    ax.set_xlabel("latency ms")
    ax.set_ylabel("job count")
    ax.set_title("Synthetic latency distributions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
