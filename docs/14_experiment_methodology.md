# experiment methodology

## How much can we infer from a single trading date?

Separate repeatability of runtime from uncertainty across financial regimes. For five repeated runs sort the latencies and take the middle value. A paired comparison on the same contracts removes sample differences but cannot establish future-day generalization.

$$\Delta_i=(C_i^A-y_i)^2-(C_i^B-y_i)^2$$

Positive bars favour the surrogate on that contract. The sign of the average is more informative than counting wins when outliers dominate. Verify the date and parameter bounds before interpreting the comparison.

[Run lesson 18](../notebooks/18_research_results.ipynb)

**Check your reasoning** — Design a paired block bootstrap by trading date once enough dates exist.

E01–05 test pricing and simulation. E06–07 use 80 calibration contracts and 20 conditional holdouts. E08–12 separate predictive error, grid consistency, inverse fit, shifted variance and derivative error. E13 uses common simulated shocks. E14 measures ten warm batches. E15 compares smoke and research runs with different validation/test sizes, so it is descriptive. E16 compares the baseline to a single positive weight. E17 needs several dates.

For the revised run, shuffle Sobol surfaces with seed 43 before assignment. In every 16 IDs the last three go to validation, test and shifted sets respectively. Add 0.16 only to the initial variance of the shifted surfaces. The grid contains 15 log strikes from −0.2 through 0.2 and eight maturities. Training uses accepted observations only. Report all failed filters. A surface-level bootstrap resamples IDs with replacement and forms an observation-weighted MAE from sums and counts. Its intervals are descriptive for this low-discrepancy design.
