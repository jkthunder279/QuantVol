# Interview preparation
**Why did a good neural model give a bad calibration?** Average test error weights the synthetic distribution. Optimization searches correlated parameter directions and can exploit local bias. Both variance estimates hit their lower bounds. Show the exact repricing residuals.

**Why split by surface?** A row split leaks a parameter vector through neighboring strikes. Even whole-surface splits can be biased when sorted Sobol indices are assigned by periodic rules. Explain the v1 audit and v2 correction.

**What validates Heston?** Compare with independent QuantLib, the deterministic variance limit, two inversions and simulated payoff estimates. Grid convergence is a diagnostic, not a proof.

**What can be hedged?** Spot delta removes the locally linear stock component. A separate variance shock and discrete costs remain. For an index, futures variation margin and basis belong in the ledger.

## Verified résumé material
- Built a Python and C++20 Heston pricing platform and validated nine Fourier cases against QuantLib within 5.4 × 10⁻⁸ price units.
- Trained three PyTorch IV surrogates on 268,568 validated synthetic observations and evaluated exact repricing on 100 historical NIFTY contracts.
- Benchmarked a 128-strike OpenMP batch at 0.290 ms median versus 1.001 ms for vectorized NumPy on one CPU setup.

Use only statements you can personally explain and reproduce. Do not claim neural calibration acceleration or trading performance.