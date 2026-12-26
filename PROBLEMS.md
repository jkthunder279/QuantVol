# QuantVol problem log

Updated 26 December 2026. Each entry records the symptom, cause or working hypothesis, action, evidence and remaining risk. Later entries supersede earlier status.

## QV-01 | Resolved for 2025 | Missing sessions
The initial weekday mirror missed the February 1 budget session. QuantLib's calendar also differed from the exchange. Added the direct NSE archive and applied 2025 exceptions. The annual manifest in annual-20261224T034857Z has 249 expected dates, no extras or gaps. Other years require independent verification.

## QV-02 | Resolved in retry study | Solver budget
Thirteen cold fits exhausted the 80-evaluation budget. Repeated the same starts at 320. All 13 converged in budget-20261224T035201Z, with less than 0.0014 points change per held-out RMSE. Retained original scores.

## QV-03 | Open | Limited contract coverage and neural error
Only 142 of 249 samples met the 8 to 21 day and absolute log-moneyness 0.04 limits. Two seeds lost to direct calibration on six of seven monthly dates. Check actual contract ranges, train a separate wider model and score fitted vectors using QuantLib. Do not replace existing weights.

## QV-04 | Open | Soft constraints
Zero flags on the narrow grid cannot demonstrate a global guarantee. Compare paired training runs on identical labels with and without a financial penalty. Measure component magnitudes on independent probes.

## QV-05 | Excluded | April hedge
The April 7 call failed parity. Closing marks may be asynchronous. Keep the exclusion and disclose 11 of 12 usable paths. Do not impute a quote.

## QV-06 | Open | Dashboard regression risk
The last build and HTTP checks passed, but visual checks predated the final UI changes. Capture fresh local screenshots of all routes and inspect for missing content.

## QV-07 | Open | Reproducibility
Current tests used an isolated copy with project artifacts. Verify an installation without private files and record environment-specific failures.

## 24 December 2026 | Independent data and installation checks

QV-03 and QV-04 are under test. scripts/focused.py now accepts custom strikes, maturities and probe limits. python -m scripts.wide with isolated CUDA produced 225577 usable labels from 258048 candidate rows under wide-20261224T040208Z. The full 2025 sample spans 8 to 47 days and maximum absolute log-moneyness 0.091881. The wider synthetic grid spans 0.02 to 0.13 years and +/-0.10. Six first Wednesdays in January through June 2026 were downloaded with curl.exe from archives.nseindia.com/content/fo and validated by scripts.import_daily in experiments/holdout26. configs/holdout26.json pins hashes. All six dates are outside the range selection sample.

QV-06 review found a test timing issue. A 300 ms debounce delayed chart requests. scripts/dashboard_check.cjs now waits for charts and compares headings after stripping numeric prefixes. Desktop captures in ui-1798085146004 show all 12 pages, including calibration and volatility surface. No dashboard-width overflow. Verify final assertions after the research update.

QV-07 resolved for the Windows Python environment. uv venv and uv pip install --offline -r requirements-win-py312.lock installed 87 packages into clean-83256e2e-566b-4321-ba39-1f9801a6c252. Six fixture setup errors arose from temporary-directory access. Setting TMP and TEMP to the isolated folder and using a unique pytest --basetemp resolved them. python -m pytest -q -rs passed 45 tests, skipping three private-data tests and one native build test. CI now checks scripts and mypy. Hosted CI remains unexecuted.

QV-08 open. April 1, 2026 hit all five local parameter limits in direct calibration with 165.95 points held-out error. Test wider Heston parameter bounds and exact refinement without changing the primary holdout.

## 24 December 2026 | Resolution and verification

| ID | Finding | Action and verification | Status |
|---|---|---|---|
| QV-03 | Narrow maturities and strikes excluded monthly dates. | Expanded coordinates and tested all 12 first sessions of 2025 plus six 2026 Wednesdays. All 18 samples were covered. Restricted direct RMSE median was 4.746 in 2026 versus neural 5.621 and 5.486. | Coverage resolved on sampled dates. Neural advantage unproven. |
| QV-04 | Ordinary penalties produced identical counts to controls. | Targeted double-precision probes near the parameter limits reduced flags from 10 and 9 to zero on 208384 fresh probes per model. IV MAE rose for both seeds. | Improved on the measured grid only. |
| QV-06 | Early screenshots and numbered labels caused false failures. | Waited for actual charts and compared headings without navigation numbers. Reviewed 12 desktop and 12 mobile views. ui-1798085416347 and ui-1798085554716 both report empty failure lists. Mobile exported 232 rows for Dec 30 expiry on Dec 17. Wide tables scroll horizontally. | Verified at 1366 and 390 CSS pixels. |
| QV-07 | Missing clean installation and risk of ingestion during tests. | Isolated test writes using tests/conftest.py and temporary folders. Windows clean environment passed 49 tests with four expected skips. Full project passed 53. | Windows checked. Docker unavailable and GitHub Actions unrun. |
| QV-08 | Direct calibration hit four and five bounds in March and April. | Repeated both boxes at budgets 160 and 320. March RMSE fell from 87.384 to 12.884 and April from 165.953 to 3.827 with broader variance limits at either budget. Added a dashboard warning and report all-stage convergence. | Cause supported by controlled comparison. Broader neural parameter training remains open. |
| QV-09 | FP32 finite differences amplified rounding in deep tails. | Seed 42 had 173 flags on training coordinates and zero on the same grid in FP64. The largest FP32 residual was about 0.0000267. Retained the original runs and used FP64 for targeted follow-up. | Addressed for follow-up. Older FP32 results retain this limitation. |

### How to maintain this log
Append the observed symptom and a reproducible example when an issue appears. Separate suspected causes from verified findings. Record the change, affected files, numerical before and after, run ID, regression check and remaining uncertainty when resolving it. Keep failed experiments available.

## QV-07 | Local source release validation on 24 December 2026
Created output/QuantVol-source-20261224.zip from 125 allowlisted files with notebook output cells cleared in the copy. SHA-256 97fba7c2d28eaabffd2fe1c16eb2462ccb8328de6598666b2c7b7b22e85abf37. Python zipfile.testzip passed. Extracted into the fresh Windows environment and ran python -m pytest -q -rs with a unique temporary folder and no project PYTHONPATH. 49 passed and four optional tests skipped. This packaging phase made no mathematical changes. No upload or Git publication. Next verify Docker and hosted CI when available.

## 24 December 2026 | QV-10 higher-variance benchmark and QV-11 deployment checks

The earlier fit capped initial variance at 0.025 and long-run variance at 0.06. scripts/broad.py now generates both with log-uniform Sobol coordinates up to 0.16. scripts/focused.py accepts an explicit parameter design and retains legacy defaults. CUDA training in broad-20261224T042130Z admitted 229575 of 258048 labels. Generation took 23.22 seconds. The two 24-epoch fits took 20.89 and 17.57 seconds. Used python -m scripts.broad with isolated CUDA. The preselected dates are the second Wednesdays of July through December 2024. Six official NSE downloads via curl.exe were validated using scripts.holdout.stage and pinned in configs/holdout24.json. The protocol is stored in design.json. Prior 2026 data is for diagnosis only.

No docker or podman executable, installed WSL distribution or Git remote was found. Added a Docker build and container endpoint checks to .github/workflows/test.yml and selected CPU Torch for Dockerfile. Hosted checks require a runner. No remote publication or system-wide installation.

### QV-12 | Frozen primary failed the accuracy threshold

scripts.broad_eval on broad-20261224T042130Z produced eval24-20261224T042303Z and --prior eval26-20261224T042334Z. The primary seed 42 median was 4.967 points in 86.23 ms versus direct 3.853 points in 156.28 ms. Both hybrid seeds exhausted the 80-evaluation exact stage on 13 November. The primary result remains negative. Before collecting further data, fixed configs/refinement.json to use a 12-evaluation warm start and 148 exact evaluations on fourth Tuesdays of July to December 2024. These are separate dates within the same six months. Report convergence, accuracy and paired time ratios. Existing hybrid defaults stay unchanged.
### QV-10 | Primary criterion failed
On six second Wednesdays of July through December 2024, seed 42 median RMSE was 4.96668 versus 3.85329 direct. Respective median calibration times were 86.23 and 156.28 ms. The 5 percent accuracy tolerance was missed. On the previously examined first half of 2026, the broad seed 42 improved March and April errors to 15.189 and 5.576 points, but its median across six dates was 6.186 versus direct 3.960. The comparison is retrospective. The broader model was not promoted.

### QV-12 | Follow-up passed on six new dates with mixed paired timings
The prior equal split exhausted exact refinement on November 13. quantvol/calibration.py now accepts optional warm_budget, preserving the original equal split by default. configs/refinement.json fixed a cap of 12 neural and 148 exact evaluations before collecting six fourth Tuesdays in the same months. configs/tuesday24.json and configs/holdout24.json pin the two samples. For each method, five warmed timings per date were reduced to their median before taking the median over dates. Timings include optimizer setup, exact diagnostics and residuals. They exclude model loading and external QuantLib scoring.

In evalshort-20261224T103524Z, concurrent with local build activity, direct and hybrid medians were 466.13 and 410.89 ms with four faster hybrid dates. In evalshort-20261224T103703Z after the build they were 568.14 and 495.29 ms with three faster hybrid dates. Both had median RMSE 4.49359 points. Each run completed all 30 hybrid exact stages. All neural warm starts stopped at their cap. Paired ratios vary by date and the repeat used the same observations. No general speed advantage is established.

Retrospective retry-20261224T103837Z used calibrate with mode hybrid, warm_budget 12, refined, cache_phases and autodiff enabled. Both November 13 failures converged at budget 160. January 7, 2026 seed 43 required a separate retry at 320 to converge, scoring 3.843508. No primary score was replaced. Next, test frozen settings over independent market regimes before deployment.

### QV-11 | Local checks complete, container and remote execution pending
New tests in tests/test_broad.py cover parameter sampling, stage budget errors, missing dates, convergence and timing criteria. python -m pytest -q passed 59, with one Starlette deprecation warning. Ruff check quantvol scripts tests and mypy --ignore-missing-imports quantvol passed. CMake with Ninja, GCC 15.2 and OpenMP rebuilt the native module in an isolated copy. The intermediate suite there passed 50 with three private data skips. npm ci --offline --no-audit --no-fund installed 45 packages after cache permission was available. tsc --noEmit and vite build passed, retaining the large Plotly chunk warning. Tectonic --untrusted --only-cached --keep-logs --outdir output/pdf paper/quantvol_broad.tex compiled with a Fontconfig warning. Poppler and pypdf checks passed. All 13 baseline file hashes and the original archive still match.

The Dockerfile uses the CPU Torch index. The GitHub workflow now checks Compose, builds the image and tests health and empty dates when a runner is available. No Docker engine, WSL distribution or connected Git remote was available locally. Workflow and Compose YAML were parsed locally only. No publication took place. Run python -m scripts.source_package for a new source ZIP without private datasets, model weights or notebook outputs.

### QV-11 release verification
python -m scripts.source_package produced output/QuantVol-source-20261224T104009Z.zip with 134 files. SHA-256 49761c3192d3bb0af3742f44e275b03f8d913719dee034dc6bde4f99731774f4. ZIP integrity and private-directory exclusion checks passed. Extracted release with PYTHONPATH cleared passed 55 tests and skipped three requiring local archives and one requiring the optional native build. Existing v2 artifacts remain unchanged. Docker and hosted CI are still pending.

## QV-13 | Single-server deployment and release review

The earlier container served only API routes. Added quantvol/dashboard.py to serve the built React index and assets alongside the API. Dockerfile now builds the frontend in a separate Node stage and runs Python as a non-root user. .dockerignore and explicit COPY paths exclude private archives. docker-compose.yml supports a local port override and read-only data mounts. .github/workflows/test.yml now starts the Compose stack and runs scripts/check_deployment.py with --empty. tests/test_deployment.py covers error paths, loopback binding and read-only mounts. scripts/dashboard_check.cjs accepts --production. Updated README.md and docs/15, 16, 17 and 21. No training changes.

The host run used python -m uvicorn quantvol.dashboard:app --host 127.0.0.1 --port 18000, python -m scripts.check_deployment http://127.0.0.1:18000 and node scripts/dashboard_check.cjs --production. Both the temporary empty workspace and normal workspace passed HTTP checks. They returned 0 and 249 dates respectively. For spot and strike 100, one year, volatility 20 percent and continuous rate 5 percent, the Black-Scholes call S N(d1) minus K exp(-rT) N(d2) evaluated to 10.450583572185584. Both assets loaded and four private paths returned 404. All twelve views passed in ui-1798128186938. python -m pytest -q passed 61 tests with one dependency deprecation warning. Ruff and mypy passed. All 13 protected hashes and the original archive hash matched.

Host deployment verified. No Docker engine or Git remote is available. Actual image and hosted CI remain open. No external upload or release occurred. Use docs/17_installation_and_usage.md for the remaining runner checks.
QV-13 release check. output/QuantVol-source-20261224T160453Z.zip contained 138 files. Verified SHA-256 b49c65da0e5028c14e65107690dbac38cce1ed0374d37a7e2dbcede29e350fb0, ZIP integrity and exclusion of private directories. Extracted clean release passed 57 tests with three archive and one native-extension skip.

## QV-14 | GitHub release preparation, 26 December 2026

The local project includes a private project brief, market files and checkpoints. The publication copy uses scripts/source_package.py to select technical sources, anonymized research records, documentation and the compiled report. Notebook cells are cleared in the copy. Added docs/latency.svg and scripts/verify_results.py. The standard-library check groups trials by date, takes medians within date and then across dates, and checks every published comparison against the declared accuracy, latency and final convergence rules. Running python -I scripts/verify_results.py reproduced 300 trials and three of six faster dates in the hybrid repeat. The primary neural criterion still failed. No re-estimation or checkpoint updates were performed.

## QV-15 | Public repository and hosted checks, 26 December 2026

The previously unavailable container environment was supplied by GitHub Actions after publication to [jkthunder279/QuantVol](https://github.com/jkthunder279/QuantVol). The [verified run](https://github.com/jkthunder279/QuantVol/actions/runs/51902973856) on commit 86417ad completed both jobs successfully. The Python job reproduced all 300 trials, compiled the C++ module, passed Ruff and mypy, ran 60 tests with three private-archive skips and one warning, and built the React frontend. The local workspace passed all 63 tests. The isolated source release passed 59 tests with four skips before the optional native build.

The container job validated Compose, built and started the image and ran python -m scripts.check_deployment with --empty. It loaded both frontend assets, returned zero market dates and priced the reference call at 10.450583572185584. This matches the analytical check in QV-13. Deployment verification does not change the original research results. QV-07, QV-11 and QV-13 are closed for the hosted build. Local Docker Desktop was not installed. Rerun the workflow when dependencies or deployment files change.

## QV-16 | GitHub Actions runtime warning, 26 December 2026

The hosted checks passed on 5c79a18, but GitHub warned that older actions required a runtime fallback. Verified the Node 24 runtime in each official action manifest and pinned checkout, setup-python and setup-node to full release commit IDs in .github/workflows/test.yml. The test commands, inputs and research results remain unchanged. The live badge on the README reports the latest check status.

### QV-16 verification receipt
Public main at https://github.com/jkthunder279/QuantVol is commit 579f31ed5ea37aff0a7ae8a0353af3dbcc65333e. Hosted run https://github.com/jkthunder279/QuantVol/actions/runs/51903799974 passed the Python, native, frontend and Docker Compose checks without the previous runtime annotation. The curated checkout is output/github/QuantVol. The 140 tracked files matched output/QuantVol-source-20261226T053534Z.zip with SHA-256 749d66a8f2abdcc574e86ce278fa0d81561515de63347f823bfff55600df4c17. The main branch bundle is output/QuantVol-579f31e.bundle. All protected hashes matched. No raw market archive, private model weights or personal project brief was published.

## Frozen July to December 2026 validation and public dashboard

The protocol in configs/later26_plan.json retained the seed 42 checkpoint, 12 warm-start evaluations, 148 exact evaluations and five repetitions. Six first Wednesdays were chosen before looking at the new market chains. Each archive came from the NSE derivatives archive and was verified by date and checksum (configs/later26.json). Running python -m scripts.broad_eval experiments/broad-20261224T042130Z --later produced evallater26-20261226T132616Z. The checkpoint fingerprint matched the original experiment. All six samples met the contract limits.

Across 60 timed fits the direct and hybrid median QuantLib RMSE values were 2.99352633 and 2.99352659. Median times were 384.60 and 422.14 ms. The hybrid won on 4/6 paired dates. Final-stage success counts out of 30 were 25 direct and 25 hybrid. The frozen criterion failed and all trials remain included. Each score takes the root mean square over withheld strike residuals. Timing is aggregated within each date and then over dates. Results depend on these six historical sessions and this computer.

docs/index.html and docs/studies.js let readers select studies and candidates and inspect date-level results using aggregate JSON on GitHub Pages. The hosted view reads published measurements. Live Python pricing and simulations are available through the Docker application. Verify the records with python -I scripts/verify_results.py.
