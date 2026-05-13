# Research Positioning

## Relation to the person’s research field

The publication record shown by the user points to work around smart-city IoT networks, ultra-low-latency data processing, edge-cloud synergy, and adaptive data-driven systems. This prototype is positioned within that technical area: it studies how smart-city IoT jobs can be routed between edge and cloud resources when latency and workload pressure vary.

The project is deliberately narrow. Rather than attempting to build a full smart-city platform, it focuses on a small research question that is realistic for a laptop-scale repository: comparing a static nearest-edge heuristic with a lightweight learned routing policy on a reproducible workload.

## Practical relevance

In edge-cloud IoT settings, a nearby edge node is not always the best execution target. Local processing may reduce network delay, but congestion can increase queueing and compute time. Conversely, cloud processing has higher network latency but can be more stable for compute-intensive jobs. This trade-off is central to latency-sensitive IoT applications such as traffic monitoring, structural sensing, and city infrastructure telemetry.

The prototype captures this trade-off in a controlled setting and evaluates it with clear metrics: deadline violation rate, average latency, p95 latency, routing cost, and cloud share.

## Demonstration of technical implementation ability

The repository demonstrates the ability to translate a research idea into a reproducible implementation by including:

- a synthetic workload generator with documented assumptions;
- a clear baseline method;
- an improved learned method using lightweight scikit-learn models;
- evaluation metrics and reproducible experiment scripts;
- visualizations for result inspection;
- methodology, limitations, and positioning documentation;
- basic tests to verify that the core pipeline runs correctly.

The design avoids exaggerated claims. It presents a compact experimental framework that can be extended with real traces, additional routing policies, or richer system constraints.
