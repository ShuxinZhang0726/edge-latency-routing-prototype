"""Run the reproducible edge/cloud routing experiment."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# Allow running from repository root without package installation.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.baseline import nearest_edge_baseline
from src.data_generator import GeneratorConfig, generate_workload
from src.evaluation import compare_policies
from src.model import LearnedLatencyRouter
from src.preprocessing import split_workload
from src.visualization import save_latency_distribution, save_metric_barplot


def main() -> None:
    output_dir = REPO_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    df = generate_workload(GeneratorConfig(n_jobs=5000, random_seed=42))
    train_df, test_df = split_workload(df, test_size=0.35, random_seed=42)

    baseline_routes = nearest_edge_baseline(test_df)

    router = LearnedLatencyRouter(random_seed=42, deadline_penalty=1.25)
    router.fit(train_df)
    learned_routes = router.route(test_df)

    metrics = compare_policies(
        test_df,
        {
            "nearest_edge_baseline": baseline_routes,
            "learned_latency_policy": learned_routes,
        },
    )

    metrics_path = output_dir / "metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    save_metric_barplot(metrics, output_dir / "violation_rate.png", metric="violation_rate")
    save_metric_barplot(metrics, output_dir / "p95_latency_ms.png", metric="p95_latency_ms")
    save_latency_distribution(test_df, output_dir / "latency_distribution.png")

    pd.set_option("display.precision", 4)
    print("\nPolicy comparison on held-out synthetic jobs:\n")
    print(metrics.to_string(index=False))
    print(f"\nSaved metrics to: {metrics_path}")
    print(f"Saved figures to: {output_dir}")


if __name__ == "__main__":
    main()
