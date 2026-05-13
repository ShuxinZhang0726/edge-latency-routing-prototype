# Limitations

- The workload is synthetic. It is useful for controlled comparison but should not be interpreted as a real city-network benchmark.
- Edge and cloud latencies are generated from transparent equations, not measured network traces.
- The model assumes that edge load and network estimates are available at routing time.
- The prototype does not model multi-tenant interference, failures, privacy rules, security constraints, or energy consumption.
- It evaluates one-step routing decisions rather than a live streaming scheduler with feedback loops.
- The cost metric is a simple normalized proxy, not a cloud billing or infrastructure cost model.
- The learned method may overfit assumptions in the synthetic generator. Testing on public or private telemetry would be needed before making operational claims.
