"""Synthetic workload generation for smart-city edge/cloud routing.

The generator intentionally uses transparent equations rather than hidden
simulation machinery. This keeps the prototype reproducible and easy to audit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GeneratorConfig:
    """Configuration for synthetic workload generation."""

    n_jobs: int = 5000
    random_seed: int = 42
    n_regions: int = 5


SENSOR_TYPES = ("traffic_camera", "air_quality", "parking", "bridge_vibration")


def _sensor_parameters() -> Dict[str, Tuple[float, float, float]]:
    """Return packet-size, compute-demand, and deadline tendencies by sensor type."""
    return {
        "traffic_camera": (900.0, 42.0, 120.0),
        "air_quality": (80.0, 10.0, 250.0),
        "parking": (120.0, 14.0, 180.0),
        "bridge_vibration": (220.0, 35.0, 100.0),
    }


def generate_workload(config: GeneratorConfig = GeneratorConfig()) -> pd.DataFrame:
    """Generate a synthetic smart-city IoT routing dataset.

    The returned dataframe contains both observable routing features and
    simulated ground-truth latencies for edge and cloud execution. The policy
    only sees features available before routing.
    """
    rng = np.random.default_rng(config.random_seed)
    params = _sensor_parameters()

    sensor_type = rng.choice(SENSOR_TYPES, size=config.n_jobs, p=[0.30, 0.25, 0.25, 0.20])
    region = rng.integers(0, config.n_regions, size=config.n_jobs)
    hour = rng.integers(0, 24, size=config.n_jobs)

    rush_hour = ((hour >= 7) & (hour <= 9)) | ((hour >= 16) & (hour <= 18))
    event_burst = rng.binomial(1, p=np.where(rush_hour, 0.22, 0.08), size=config.n_jobs)

    packet_base = np.array([params[s][0] for s in sensor_type])
    compute_base = np.array([params[s][1] for s in sensor_type])
    deadline_base = np.array([params[s][2] for s in sensor_type])

    packet_kb = np.clip(rng.normal(packet_base, packet_base * 0.18), 20, None)
    compute_units = np.clip(rng.normal(compute_base, compute_base * 0.22), 3, None)

    # Regional edge nodes have different normal load profiles.
    region_bias = np.linspace(0.05, 0.25, config.n_regions)
    time_pressure = np.where(rush_hour, 0.23, 0.03)
    edge_load = np.clip(
        rng.beta(2.0, 4.5, size=config.n_jobs) + region_bias[region] + time_pressure + 0.18 * event_burst,
        0.02,
        0.98,
    )

    wireless_ms = np.clip(rng.normal(8 + 1.6 * region, 3.0, size=config.n_jobs), 2, None)
    cloud_network_ms = np.clip(rng.normal(38 + 2.2 * region, 8.0, size=config.n_jobs), 15, None)
    deadline_ms = np.clip(rng.normal(deadline_base, deadline_base * 0.12), 60, 350)

    # Ground-truth latency equations: edge has lower network delay but is more
    # sensitive to local load; cloud has higher network latency but more stable compute.
    edge_compute_ms = compute_units * (1.15 + 2.8 * edge_load) + rng.normal(0, 4, config.n_jobs)
    cloud_compute_ms = compute_units * rng.normal(0.90, 0.08, config.n_jobs) + rng.normal(0, 3, config.n_jobs)
    serialization_ms = 0.025 * packet_kb

    edge_latency_ms = np.clip(wireless_ms + serialization_ms + edge_compute_ms, 1, None)
    cloud_latency_ms = np.clip(cloud_network_ms + 1.7 * serialization_ms + cloud_compute_ms, 1, None)

    return pd.DataFrame(
        {
            "job_id": np.arange(config.n_jobs),
            "sensor_type": sensor_type,
            "region": region,
            "hour": hour,
            "rush_hour": rush_hour.astype(int),
            "event_burst": event_burst,
            "packet_kb": packet_kb,
            "compute_units": compute_units,
            "edge_load": edge_load,
            "wireless_ms": wireless_ms,
            "cloud_network_ms": cloud_network_ms,
            "deadline_ms": deadline_ms,
            "edge_latency_ms": edge_latency_ms,
            "cloud_latency_ms": cloud_latency_ms,
        }
    )


if __name__ == "__main__":
    df = generate_workload()
    print(df.head())
    print(f"Generated {len(df)} jobs")
