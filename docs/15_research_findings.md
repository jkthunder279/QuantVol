# Interpreting the evidence
Use the [numerical report](../RESEARCH.md) with [the recorded calibration trials](broad_results.json). For each mode inspect parameters, singular values and residuals. The fitted flat volatility is an estimated comparator. A fixed 20% value appears only in worked examples.

The neural optimizer converged at both lower variance bounds. A low mean error across synthetic surfaces did not control the error where the optimizer searched. The held-out maturity stress test also challenges the classical model. Before a new study, pre-register a wider set of dates, fix selection and costs, and report paired differences by date. Do not tune against the current holdout and relabel it unseen.
## Which timing claim survives?

On the six second Wednesdays in 2024, the seed 42 neural fit was faster but its median pricing error was 4.967 points versus 3.853 direct. The predeclared relative tolerance was 5 percent. Dividing the two medians gives about 1.289, above the limit of 1.05.

In the separate fourth-Tuesday study, the first 12 evaluations produced an initial vector for exact refinement. Both methods attained 4.49359 points median error. After the build, hybrid latency was 495.29 ms versus 568.14 ms direct. The aggregate reduction is 1 minus 495.29 divided by 568.14, about 12.8 percent. Only three of six individual dates were faster. Never infer a speedup for each date from the ratio of medians.

Read [the paper](../paper/quantvol_broad.tex) alongside the [issue log](../PROBLEMS.md). The refinements were follow-ups to failures. The original scores remain in the record.
