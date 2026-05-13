# Edge Latency Routing Prototype

A lightweight research prototype for **latency-aware edge/cloud routing of smart-city IoT processing jobs**. The project uses synthetic but structured workload traces to compare a simple baseline routing policy against a learned latency-aware policy that accounts for network delay, compute demand, edge load, and deadline pressure.

This is a research prototype, not a production smart-city platform.

## Research problem

Smart-city IoT systems often collect many small sensor events from traffic cameras, environmental monitors, and infrastructure sensors. Some events should be processed at nearby edge nodes to reduce latency, while others can be sent to a regional cloud when edge nodes are overloaded. The narrow research question in this prototype is:

> Can a lightweight, data-driven routing policy reduce deadline violations for smart-city IoT jobs compared with a nearest-edge baseline under changing edge load?

## Why the topic matters

Ultra-low-latency IoT processing depends on where computation is placed. A nearest-edge strategy is simple and often effective, but it can fail when the closest edge node is congested. A small reproducible prototype helps evaluate whether a practical routing policy can adapt to load and deadline differences without relying on heavyweight deep learning frameworks.

## Repository structure

```text
edge-latency-routing-prototype/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data_generator.py
│   ├── preprocessing.py
│   ├── baseline.py
│   ├── model.py
│   ├── evaluation.py
│   └── visualization.py
├── experiments/
│   └── run_experiment.py
├── docs/
│   ├── methodology.md
│   ├── limitations.md
│   └── research_positioning.md
└── tests/
    └── test_basic.py
```

## Installation

```bash
git clone <your-repo-url>
cd edge-latency-routing-prototype
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the full reproducible experiment:

```bash
python experiments/run_experiment.py
```

Run tests:

```bash
python -m pytest tests
```

The experiment creates a synthetic dataset, trains the improved policy, evaluates both methods, and saves figures under `outputs/`.

## Methodology summary

The synthetic workload represents smart-city IoT processing jobs with features such as region, sensor type, packet size, compute demand, local edge load, cloud network latency, and job deadline. The baseline policy sends each job to the nearest edge node unless the edge load is above a fixed threshold. The improved method trains lightweight scikit-learn regressors to estimate edge and cloud completion latency, then chooses the route with the lowest predicted deadline-penalized latency.

Metrics include average latency, p95 latency, deadline violation rate, and simple compute cost. The experiment uses a fixed random seed for reproducibility.

## Example output

A typical run prints a table similar to:

```text
method                avg_latency_ms    p95_latency_ms    violation_rate    avg_cost
nearest_edge_baseline          82.10           171.40             0.187      1.31
learned_latency_policy         68.75           132.20             0.109      1.42
```

Exact values may differ slightly by Python and dependency versions, but the learned policy should usually reduce deadline violations on the generated workload.

## Limitations

The dataset is synthetic and cannot represent all operational constraints of real smart-city systems. The model does not include security, privacy, multi-tenant scheduling, energy consumption, queueing feedback loops, or actual network telemetry. See `docs/limitations.md` for details.

## Future work

Future extensions could use public traffic or sensor traces, introduce streaming evaluation, add energy-aware objectives, include fairness across city regions, or compare against queueing-theory policies.

## Disclaimer

This repository is a compact research prototype intended to demonstrate reproducible methodology and technical implementation. It is not a deployed system, benchmark standard, or claim of real-world operational performance.
