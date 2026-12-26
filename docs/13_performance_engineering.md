# performance engineering

## Which computation benefits from native code?

Hold strike batch and precision fixed. Warm each engine before measuring repeated wall time. Divide reference median latency by candidate median. Compare with maximum absolute price difference to catch changes in the calculation.

$$speedup=t_{base}/t_{candidate}$$

For 128 strikes one transform can serve a whole maturity. Binding overhead matters for small workloads. The network is approximate and uses a different precision. Optional native rows require a local build.

[Run lesson 17](../notebooks/17_performance_benchmarks.ipynb)

**Check your reasoning** — Repeat with 16 and 1,024 strikes. Include warm-up and note the crossover.
