from src.baseline import nearest_edge_baseline
from src.data_generator import GeneratorConfig, generate_workload
from src.evaluation import compare_policies
from src.model import LearnedLatencyRouter
from src.preprocessing import split_workload


def test_generator_columns_and_size():
    df = generate_workload(GeneratorConfig(n_jobs=100, random_seed=7))
    assert len(df) == 100
    assert "edge_latency_ms" in df.columns
    assert "cloud_latency_ms" in df.columns
    assert (df["deadline_ms"] > 0).all()


def test_routing_pipeline_runs():
    df = generate_workload(GeneratorConfig(n_jobs=300, random_seed=11))
    train_df, test_df = split_workload(df, test_size=0.30, random_seed=11)
    baseline_routes = nearest_edge_baseline(test_df)
    router = LearnedLatencyRouter(random_seed=11).fit(train_df)
    learned_routes = router.route(test_df)
    metrics = compare_policies(
        test_df,
        {
            "nearest_edge_baseline": baseline_routes,
            "learned_latency_policy": learned_routes,
        },
    )
    assert set(metrics["method"]) == {"nearest_edge_baseline", "learned_latency_policy"}
    assert metrics["violation_rate"].between(0, 1).all()
    assert metrics["avg_latency_ms"].gt(0).all()
