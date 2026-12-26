# Does fast neural inference accelerate NIFTY calibration?

**The revised experiment did not demonstrate useful neural acceleration.** The standard network reproduced synthetic IV well in aggregate. Its inverse fit landed at the lower bounds for both variance parameters. Exact Heston repricing exposed large errors. Refinement recovered the classical fit and increased elapsed time.

## Evidence
Revised run (local artifact experiments/20261223T111857Z/environment.json) · Figure (local artifact experiments/20261223T111857Z/summary.png) · Raw comparisons (local artifact experiments/20261223T111857Z/E10.json) · Optimizer diagnostics (local artifact reports/optimizer_checks.json)

The supplied 15 December 2025 NSE file yielded 1,502 NIFTY options. 791 passed the implemented quality filters. The demonstration retained 25 paired strikes from each of 23 and 30 December. Twenty contracts were held out by strike. Forwards use the full matched chain. Rates were assumed at 5.5% continuously compounded. These are conditional end-of-day fits.

| Method | Held-out price RMSE in index points | Median ms | p95 ms |
|---|---:|---:|---:|
| Fitted constant volatility | 5.7042 | — | — |
| Separate constant by maturity | 5.6039 | — | — |
| Raw SVI by maturity | 2.2922 | — | — |
| Classical Heston | 2.0115 | 163.26 | 176.49 |
| MLP then exact repricing | 51.2020 | 159.08 | 167.98 |
| MLP then exact refinement | 2.0115 | 253.54 | 284.18 |

Each Heston pipeline had a nominal 80 least-squares evaluation budget, split 40/40 for hybrid. Finite-difference calls are counted separately in the recorded traces. Five repeats include loading, final Fourier repricing and Jacobian diagnostics. The nominal 1.026× ratio is too small to establish a reliable advantage. Even ignoring generation, the measured training cost would take roughly 26,473 fits to recover at that difference, without comparable accuracy. No practical break-even was established.

The classical solution hit the κ ceiling of 5. Its raw Jacobian condition number was approximately 268,000. Withholding the entire later maturity increased exact RMSE to 40.026. Under a separate 12-generation budget differential evolution did not converge. Huber, IV and vega-weighted objectives yielded 2.004, 2.754 and 3.039 held-out price RMSE respectively. These are sensitivity checks. No winner was substituted for the original protocol.

## Synthetic experiment
Dataset v2 generated 384,000 normalized contracts over 3,200 parameter vectors. 37,373 failed grid agreement, 10,526 failed the vega screen and 2,686 failed bounds or IV checks. The 333,415 accepted examples split into 268,568 train, 20,566 validation, 20,282 test and 23,999 shifted. The lower bounds on v₀ and θ were expanded to .003 and .005 to admit low-volatility NIFTY regimes. All three networks used seed 42 and 22 epochs.

| Network | IV MAE in percentage points | Shifted MAE in percentage points | Grid violation frequency |
|---|---:|---:|---:|
| MLP | 0.11050 | 0.85230 | 0.05164% |
| Residual | 0.11309 | 0.75357 | 0.03770% |
| Constrained | 0.11049 | 0.85281 | 0.05123% |

The MLP's descriptive 95% interval was 0.1023–0.1196 percentage points using 2,000 surface-level bootstrap draws. Finite differences on the independent 61 × 20 grid used a 1e−5 threshold. The constrained model changed the observed violation count by only one point out of 244,000. Single-seed comparisons and numerical noise preclude a general improvement claim. Independent test instruments share strike and maturity coordinates with the training grid.

The earlier run in experiments/20261223T110802Z used unshuffled modulo splits. Sobol ordering restricted test v₀ to approximately .101–.121. It is retained for audit and superseded by the seeded whole-surface permutation. V2 test v₀ spans approximately .0032–.1599.

## Numerics and hedging
Nine E04 reference comparisons had maximum absolute difference 5.39e−8 or less against QuantLib. For a batch of 128 calls, median NumPy time was 1.0005 ms, versus 0.4339 ms single-thread C++ and 0.29025 ms four-thread C++. Maximum native discrepancy was 2.36e−16. Scalar looping took 26.01 ms. Float32 network inference with Black conversion took 0.8244 ms and had 0.0003541 maximum normalized price error. These batch timings do not imply optimizer speedups.

Across 128 simulated tradable-asset paths with 20 steps, unhedged, Black, Heston and neural short-call hedge RMSE were 5.442, 0.967, 1.048 and 1.048 respectively. Risk-neutral paths, small samples, assumed costs and exact fallback near expiry prevent real-market interpretations. E17 remains pending because only one trading date was accessible. See [limitations](docs/16_limitations.md).

## 23 December continuation / local calibration

Keep v2 above as recorded. An isolated replay reproduced RMSE 2.011528, 51.201964 and 2.011529. The first two investigations below explain why we changed the follow-up protocol.

* **audit-20261223T140855Z**. Of 108 v2 train candidates with initial variance up to .015, long variance up to .02, T up to .04 and absolute log moneyness up to .04, just 14 passed. Grid disagreement rejected 93. At the v2 neural solution, maximum absolute price differences against QuantLib were 10.707 (192 nodes), 4.372 (320) and .0002855 or less (768 with cutoff 500/sqrt(T)). The neural pricing gap reached 100.11 points. Refining the integrator alone left neural RMSE at 51.017 in history-20261223T164650Z.
* **focused-20261223T140954Z**. The first local model failed in seven of eight runs, with test MAE above 12 IV percentage points. Its original generator and training source remain beside the artifacts. Retain this result when comparing approaches.
* **scaled-20261223T164354Z**. New model predicts a positive multiple of initial volatility. We reduced the learning rate to .0007, clipped gradient norm at one, divided squared IV error by initial variance and used validation MAE for selection over 24 epochs. Sobol seed 73 and permutation seed 74. Local ranges are v0 [.003,.025], theta [.005,.06], T [.02,.06], k [-.04,.04], with other v2 ranges unchanged. Whole-surface split 1536/256/256 with 76421/12745/12584 accepted labels. Generation took 10.87 s. Unpenalized full local fits took 21.77 and 22.58 s for seeds 42 and 43. The same synthetic split was reused after observing the first failure.
* **E15 and E16 extensions**. With 512 versus 1536 training surfaces, test IV MAE in percentage points fell from .20567 to .08423 (42) and .21058 to .08607 (43). Exact independent market RMSE fell from 4.024 to 1.940 and 4.935 to 2.338. At full local size, weights 0, .1 and 1 gave identical reported metrics within each seed. All had zero points above 1e-5 in 70,308 interior checks on represented test vectors. This narrow grid gives no evidence for a penalty advantage.
* **challenge-20261223T164738Z**. New Sobol seed 815 sampled 512 off-grid contracts with 8 to 21 days. Independent QuantLib calls gave 512 valid IVs. IV MAE in percentage points was 1.22925 for v2, .09305 for seed 42 and .09355 for seed 43. Normalized call MAE was .00063555, .00004021 and .00004053. Relative L2 errors for the kappa derivative at the classical fit were 37.97, 9.77 and 1.81. The derivative is weak, so relative errors can be large. The local study changes coverage, loss, architecture scaling and numerics together.

| Local run | QuantLib holdout RMSE | Median ms | p95 ms |
|---|---:|---:|---:|
| Classical | 1.96574 | 602.14 | 619.40 |
| Neural 42 | 1.94006 | 209.81 | 236.04 |
| Neural 43 | 2.33770 | 208.14 | 224.68 |
| Hybrid 42 | 1.96574 | 698.89 | 778.66 |
| Hybrid 43 | 1.96574 | 456.93 | 490.95 |

Five interleaved repeats after warmup. Common local bounds, 768-node integration, 80 nominal evaluations and existing strike split. Timers include Fourier rescoring and diagnostics, exclude model loading and independent QuantLib scoring. Other software was active. These are within-study timings only. Gross generation plus single-fit training divided by the savings per fit would require roughly 84 to 85 calls before evaluation costs. This arithmetic assumes comparable accuracy, which seed 43 did not sustain. The narrower model was designed using this same market date. No practical break-even, tenfold gain or future-day performance established.

## 2026-12-24 | Completed 2025 study and solver audit

Run python -m scripts.annual experiments/scaled-20261223T164354Z --expected 249. The authoritative run is annual-20261224T034857Z. The earlier annual-20261224T034532Z excluded the budget Saturday and is preserved for audit. All 249 dates matched the corrected calendar. Of these, 142 met the local domain. Median daily held-out RMSE was 3.280646 points and p95 was 8.850114 across all dates. The prior successful vector applied to current forwards gave median 8.782838 across all contracts on available transfers. Different evaluation sets preclude a paired claim.

The cached Fourier phase exp(-iu log(K/F)) depends only on the contract and grid. Duplicate strikes share this factor. Tests compared both call and put prices with the original integrator. Direct least squares converged on 236 dates. python -m scripts.budget_check experiments/annual-20261224T034532Z saved budget-20261224T035201Z. Confirmed the same 13 failures and original scores in the full study. All repeats converged at budget 320 versus 80, absolute test changes below 0.0014. No substitution in published metrics.

First sessions for January, February, May, August and September were outside the local domain. On seven eligible first sessions QuantLib median held-out RMSE was 3.066 classical, 3.425 seed 42, 3.481 seed 43. On five eligible sessions after Dec 15 it was 3.739, 3.850, 3.718. Hybrid all-stage convergence was only 3/5 and 2/5 on the later sample. No prospective superiority established.

Updated scripts/annual.py, scripts/budget_check.py, frontend/src.tsx and paper/quantvol_2025.tex. Built output/pdf/quantvol_2025.pdf via experiments/tex-tool/tectonic.exe --untrusted --only-cached --keep-logs --outdir output/pdf paper/quantvol_2025.tex. Rendered with pdftoppm and checked key figures with pypdf. Five pages after layout revision. Nonfatal Fontconfig warning. API diagnostics returned 249 scored dates. UI rebuild passed, visual recheck of all 12 pages after changes remains outstanding. Next, address restricted domain and hybrid failures, run expanded arbitrage penalty comparisons, test independent years, and verify clean-room installation before public release.

## 2026-12-24 | Wide contracts, separate 2026 sessions and financial constraints

The research log in PROBLEMS.md tracks failures and fixes. The six-page paper is paper/quantvol_2026.tex with compiled output in output/pdf/quantvol_2026.pdf. See docs/validation_2026.json for machine-readable results and checkpoint fingerprints. Original v2 artifacts are unchanged.

### Reproduction from the project root
Use the 249-date archive described in the 2025 section. Run the commands below, replacing each dollar-prefixed variable with the new directory printed by its preceding command. The hashes in configs/holdout26.json identify the first Wednesday in each month from January to June. The importer checks the six official NSE files in experiments/holdout26 without adding them to the 2025 market selector.

    python -m scripts.holdout
    python -m scripts.wide
    python -m scripts.wide_eval $wide
    python -m scripts.refine $scores
    python -m scripts.bounds_check
    python -m scripts.collocation $wide
    python -m scripts.hard_probes $wide
    python -m scripts.hard_probes $wide --stress
    python -m scripts.wide_eval $wide --weights $stress64
    python -m scripts.confirm_grid $stress64

The wide run used isolated Torch 2.6.0+cu124 on a laptop RTX 3050. Use the CPU environment for evaluation and follow-ups. Hardware and package differences can affect results. In wide-20261224T040208Z, generation and parquet writing took about 56 seconds from file timestamps. Four 24-epoch GPU fits took 54.82, 199.79, 41.23 and 161.64 seconds, roughly 513 seconds total including generation. These concurrent-workload times exclude downstream experiments.

### Baseline and follow-ups
scores-20261224T040627Z includes 90 fits over 18 dates. All converged. Every fifth strike is withheld by expiry. For each returned parameter vector the square root of mean squared QuantLib price residuals measures error on held-out contracts. The 2025 monthly medians were 3.336 direct and 3.496 or 3.348 neural. The corresponding six 2026 medians were 4.746 and 5.621 or 5.486. These are same-day fits. Only the primary analysis treats the six 2026 dates as a new sample.

refine-20261224T040753Z used full variance bounds and 320 evaluations from cold, local direct and two seed 42 neural starts. All 72 exact refinements converged. The six-session median was 3.960 points for all four methods to three decimals. bounds-20261224T041136Z isolated bound sensitivity at both budgets. The restricted box excludes high initial variance. Broad estimation removed much of the March and April error. Fit quality remains regime dependent.

A positive penalty on ordinary training coordinates left 18 and 29 flags per 156416 probes. collocation-20261224T040831Z and mined-20261224T041111Z also failed to reduce counts against equal-step controls. In stress64-20261224T041337Z, 1024 independent Sobol draws transformed by squared sine emphasized parameter limits. On 128 difficult probes, the loss added 10 times the mean of the 32 largest squared violation sums to scaled IV prediction loss. Call slopes use actual strike spacing. Decreasing call slopes across adjacent intervals indicate convexity violations. Total variance must be nondecreasing across maturity under fixed log-forward moneyness assumptions.

After 120 updates, controls flagged 16 and 30 test probes. Both constrained models flagged zero. Independent confirm-20261224T041448Z used 512 fresh surfaces. Each control flagged two surfaces with 10 and 9 total flags. Neither constrained model flagged any. IV MAE in percentage points rose from 0.07209 to 0.07305 and from 0.06992 to 0.07452. Exploratory scores-20261224T041358Z gave constrained median 2026 RMSE of 5.683 and 5.301. No guarantee of global arbitrage freedom or general speed benefit follows. No checkpoint was promoted.

### Verification and next steps
Changes span scripts/wide.py, wide_eval.py, holdout.py, refine.py, bounds_check.py, collocation.py, hard_probes.py, confirm_grid.py, focused.py and dashboard_check.cjs, tests/test_wide.py, conftest.py, test_pipeline.py, test_continuation.py, frontend/src.tsx and the CI workflow. Commands included python -m pytest -q, ruff check quantvol tests scripts, mypy --ignore-missing-imports quantvol, tsc --noEmit and vite build. All 53 local tests passed, with one Starlette warning. Clean Windows install passed 49 with four skips for the optional native extension and private archives. Large Plotly bundle warning remains. Run node scripts/dashboard_check.cjs with Playwright, Edge and both servers installed and running, then repeat with --mobile. Both passed. The Tectonic build used --untrusted --only-cached --keep-logs --outdir output/pdf and produced a nonfatal Fontconfig warning. Inspected all pages rendered with pdftoppm. Further validation needs a frozen high-variance model tested on unseen dates. Docker and hosted CI remain unverified.

## 24 December 2026 | Broader calibration and short warm starts

The latest seven-page report is paper/quantvol_broad.tex, locally compiled to output/pdf/quantvol_broad.pdf. docs/broad_results.json contains 300 timed trials plus manifests and model fingerprints. All new artifacts remain separate from v2.

### Reproduce
Use Python 3.12 with the pinned project environment. For the first command only, the recorded training run prepended experiments/cuda124 to PYTHONPATH. Substitute the new run directory printed by the first command for $broad. Evaluation downloads only the authorized, pinned 2024 and 2026 NSE files through scripts/holdout.py if missing. Existing mismatched editions fail validation. Use a fresh experiments tree for a clean reproduction.

    python -m scripts.broad
    python -m scripts.broad_eval $broad
    python -m scripts.broad_eval $broad --prior
    python -m scripts.broad_eval $broad --short
    python -m scripts.broad_eval $broad --short

The project used broad-20261224T042130Z, eval24-20261224T042303Z and eval26-20261224T042334Z. The variance transform is low times (high / low) raised to a uniform Sobol coordinate. This retains small variances and covers values through 0.16. The same-day test holds out every fifth strike and independently prices the fitted vector with QuantLib. Seeds 42 and 43 had synthetic IV MAE 0.12287 and 0.11585 percentage points, with 8 and 6 flags per 156416 checks. These broad models were trained without penalties.

### QV-10 | Primary criterion failed
On six second Wednesdays of July through December 2024, seed 42 median RMSE was 4.96668 versus 3.85329 direct. Respective median calibration times were 86.23 and 156.28 ms. The 5 percent accuracy tolerance was missed. On the previously examined first half of 2026, the broad seed 42 improved March and April errors to 15.189 and 5.576 points, but its median across six dates was 6.186 versus direct 3.960. The comparison is retrospective. The broader model was not promoted.

### QV-12 | Follow-up passed on six new dates with mixed paired timings
The prior equal split exhausted exact refinement on November 13. quantvol/calibration.py now accepts optional warm_budget, preserving the original equal split by default. configs/refinement.json fixed a cap of 12 neural and 148 exact evaluations before collecting six fourth Tuesdays in the same months. configs/tuesday24.json and configs/holdout24.json pin the two samples. For each method, five warmed timings per date were reduced to their median before taking the median over dates. Timings include optimizer setup, exact diagnostics and residuals. They exclude model loading and external QuantLib scoring.

In evalshort-20261224T103524Z, concurrent with local build activity, direct and hybrid medians were 466.13 and 410.89 ms with four faster hybrid dates. In evalshort-20261224T103703Z after the build they were 568.14 and 495.29 ms with three faster hybrid dates. Both had median RMSE 4.49359 points. Each run completed all 30 hybrid exact stages. All neural warm starts stopped at their cap. Paired ratios vary by date and the repeat used the same observations. No general speed advantage is established.

Retrospective retry-20261224T103837Z used calibrate with mode hybrid, warm_budget 12, refined, cache_phases and autodiff enabled. Both November 13 failures converged at budget 160. January 7, 2026 seed 43 required a separate retry at 320 to converge, scoring 3.843508. No primary score was replaced. Next, test frozen settings over independent market regimes before deployment.

### QV-11 | Local checks complete, container and remote execution pending
New tests in tests/test_broad.py cover parameter sampling, stage budget errors, missing dates, convergence and timing criteria. python -m pytest -q passed 59, with one Starlette deprecation warning. Ruff check quantvol scripts tests and mypy --ignore-missing-imports quantvol passed. CMake with Ninja, GCC 15.2 and OpenMP rebuilt the native module in an isolated copy. The intermediate suite there passed 50 with three private data skips. npm ci --offline --no-audit --no-fund installed 45 packages after cache permission was available. tsc --noEmit and vite build passed, retaining the large Plotly chunk warning. Tectonic --untrusted --only-cached --keep-logs --outdir output/pdf paper/quantvol_broad.tex compiled with a Fontconfig warning. Poppler and pypdf checks passed. All 13 baseline file hashes and the original archive still match.

The Dockerfile uses the CPU Torch index. The GitHub workflow now checks Compose, builds the image and tests health and empty dates when a runner is available. No Docker engine, WSL distribution or connected Git remote was available locally. Workflow and Compose YAML were parsed locally only. No publication took place. Run python -m scripts.source_package for a new source ZIP without private datasets, model weights or notebook outputs.

## Frozen July to December 2026 validation and public dashboard

The protocol in configs/later26_plan.json retained the seed 42 checkpoint, 12 warm-start evaluations, 148 exact evaluations and five repetitions. Six first Wednesdays were chosen before looking at the new market chains. Each archive came from the NSE derivatives archive and was verified by date and checksum (configs/later26.json). Running python -m scripts.broad_eval experiments/broad-20261224T042130Z --later produced evallater26-20261226T132616Z. The checkpoint fingerprint matched the original experiment. All six samples met the contract limits.

Across 60 timed fits the direct and hybrid median QuantLib RMSE values were 2.99352633 and 2.99352659. Median times were 384.60 and 422.14 ms. The hybrid won on 4/6 paired dates. Final-stage success counts out of 30 were 25 direct and 25 hybrid. The frozen criterion failed and all trials remain included. Each score takes the root mean square over withheld strike residuals. Timing is aggregated within each date and then over dates. Results depend on these six historical sessions and this computer.

docs/index.html and docs/studies.js let readers select studies and candidates and inspect date-level results using aggregate JSON on GitHub Pages. The hosted view reads published measurements. Live Python pricing and simulations are available through the Docker application. Verify the records with python -I scripts/verify_results.py.
