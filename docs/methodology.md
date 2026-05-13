# Methodology

## Research question

This prototype studies a narrow routing question: whether a lightweight learned policy can reduce smart-city IoT deadline violations compared with a nearest-edge heuristic when local edge nodes experience variable load.

## Data generation

The workload generator creates synthetic jobs from four sensor categories: traffic cameras, air-quality monitors, parking sensors, and bridge-vibration sensors. Each category has different packet-size, compute-demand, and deadline tendencies. Jobs are also assigned a city region, hour of day, rush-hour indicator, event-burst indicator, local edge load, wireless delay, and cloud network delay.

The generator simulates two possible completion latencies for every job:

- `edge_latency_ms`: local wireless delay plus serialization and load-sensitive edge compute time.
- `cloud_latency_ms`: larger network delay plus more stable cloud compute time.

The routing policies do not directly optimize from hidden deployment state. They use the observable feature columns created before the route decision.

## Baseline method

The baseline is `nearest_edge_baseline`. It sends a job to the edge by default and uses cloud only when `edge_load` exceeds a fixed overload threshold. This is intentionally simple and interpretable.

## Improved method

The improved method is `LearnedLatencyRouter`. It trains two lightweight random-forest regressors, one for edge latency and one for cloud latency. For each held-out job, it estimates both latencies and chooses the route with the lower deadline-penalized score:

```text
score = predicted_latency + penalty * max(predicted_latency - deadline, 0)
```

This keeps the model small enough to run on a laptop while still adapting to nonlinear interactions among packet size, compute demand, load, and deadline pressure.

## Evaluation protocol

1. Generate 5,000 synthetic jobs with a fixed seed.
2. Split into train and held-out test sets.
3. Train the learned router on the training split.
4. Compare baseline and learned routes on the same held-out jobs.
5. Report average latency, p95 latency, deadline violation rate, average cost, and cloud routing share.

## Reproducibility

The experiment uses fixed random seeds in workload generation, data splitting, and model training. Run:

```bash
python experiments/run_experiment.py
```

Outputs are written to `outputs/` and include `metrics.csv` plus figures for violation rate, p95 latency, and latency distributions.
