# QuantVol deliverable index

Each row points to an implementation or a saved research artifact. Experimental targets and external verification are tracked separately.

| Item | Deliverable | Evidence or entry point |
|---|---|---|
| 1 | Python library | quantvol package and quantvol/__main__.py |
| 2 | C++ acceleration | cpp/native.cpp, cpp/CMakeLists.txt, tests/test_extended.py |
| 3 | NSE ingestion | quantvol/market.py, scripts/import_daily.py, scripts/holdout.py |
| 4 | Black and Heston | quantvol/pricing.py and quantvol/heston.py |
| 5 | Monte Carlo | quantvol/simulation.py |
| 6 | Implied volatility and surfaces | quantvol/pricing.py and quantvol/surface.py |
| 7 | Classical calibration | quantvol/calibration.py |
| 8 | Synthetic labels | quantvol/synthetic.py and scripts/focused.py |
| 9 | Trained models | Local models and versioned experiments, excluded from source releases |
| 10 | Constrained learning | scripts/hard_probes.py and scripts/confirm_grid.py |
| 11 | Neural and hybrid calibration | scripts/broad_eval.py and [trial results](broad_results.json) |
| 12 | Dynamic hedging | quantvol/hedging.py, quantvol/risk.py and scripts/monthly_hedges.py |
| 13 | API | quantvol/api.py and [local API documentation](http://127.0.0.1:18000/docs) |
| 14 | React dashboard | frontend/src.tsx, quantvol/dashboard.py and scripts/dashboard_check.cjs |
| 15 | Learning notebooks | 18 notebooks under notebooks, scripts/check_notebooks.py |
| 16 | Regression tests | tests and .github/workflows/test.yml |
| 17 | Benchmark experiments | [Commands and run IDs](../RESEARCH.md), [validation](validation_2026.json) |
| 18 | Research paper | [Latest LaTeX source](../paper/quantvol_broad.tex), [compiled PDF](../paper/QuantVol-research.pdf) |
| 19 | Technical and mathematical documentation | docs/01 through docs/20 and [learning log](../LEARNING_LOG.md) |
| 20 | GitHub README | [Project overview](../README.md) |
| 21 | Installation | [Setup and deployment](17_installation_and_usage.md) |
| 22 | Interview preparation | [Interview questions](19_interview_preparation.md) |
| 23 | Verified resume material | [Evidence-based bullets](19_interview_preparation.md) |

## Limits

The primary neural accuracy threshold failed. The hybrid method met its separate follow-up criterion on a small sample. Zero flags on finite synthetic grids cannot establish arbitrage freedom. The [hosted Python, C++, frontend and Docker checks](https://github.com/jkthunder279/QuantVol/actions/runs/51902973856) passed on Ubuntu. Three archive-dependent tests run locally. See [the issue log](../PROBLEMS.md).
