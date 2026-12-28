# QuantVol

[![Build and test](https://github.com/jkthunder279/QuantVol/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/jkthunder279/QuantVol/actions/workflows/test.yml)

**Can a neural network speed up Heston calibration without sacrificing pricing accuracy?** QuantVol tests this on historical NIFTY options. It fits the model on a subset of strikes, then independently reprices the remaining strikes with QuantLib.

[Open the interactive results dashboard](https://jkthunder279.github.io/QuantVol/) | [Research paper (PDF)](paper/QuantVol-research.pdf) | [300 recorded trials](docs/broad_results.json) | [Learning notebooks](notebooks) | [Installation](docs/17_installation_and_usage.md)

## What the experiments found

The neural fit ran faster on every date in the primary comparison, but missed the 5% error tolerance. A second experiment used the network for just 12 evaluations before switching to exact Fourier pricing. This hybrid matched the direct fit's median error and finished faster on three of six dates in the repeat.

| Comparison | Direct RMSE | Candidate RMSE | Direct time | Candidate time | Faster dates |
|---|---:|---:|---:|---:|---:|
| Neural, seed 42 | 3.853 | 4.967 | 156.28 ms | 86.23 ms | 6/6 |
| Hybrid, first run | 4.494 | 4.494 | 466.13 ms | 410.89 ms | 4/6 |
| Hybrid, repeat | 4.494 | 4.494 | 568.14 ms | 495.29 ms | 3/6 |

![Per-date percentage change in median calibration time. The hybrid was faster in September, October and December.](docs/latency.svg)

RMSE is in index points. The primary study used second Wednesdays in July through December 2024. The hybrid study used fourth Tuesdays in the same months. The two hybrid runs reused the same observations. Times are medians over per-date medians and exclude loading weights and independent scoring. The first hybrid run overlapped a native build. Compare methods within each row. [Read the limitations](docs/16_limitations.md).

## Independent follow-up

The frozen hybrid method scored 2.99353 points median held-out RMSE on six first Wednesdays from July through December 2026, essentially matching direct calibration. Its median runtime was 422.14 ms versus 384.60 ms direct, even though it was faster on four dates. Both methods reached the solver limit on some trials. The original joint criterion failed on this period. [Follow-up trials and archive hashes](docs/later_results.json).

## Verify the evidence in seconds

From the repository root, use Python 3.12. This checks completeness, timing, repricing summaries and convergence against the 300 original trials and 60 follow-up trials using only the standard library. It does not retrain models or require market files.

```sh
python -I scripts/verify_results.py
```

## Run the dashboard

[Deploy the live pricing application on Render](https://render.com/deploy?repo=https://github.com/jkthunder279/QuantVol)

The blueprint builds the React and FastAPI Docker image on a free web service. After deployment, open the service URL for the dashboard or append `/docs` for the API. Historical calibration views require locally supplied archives and model checkpoints.

Clone the repository and start the FastAPI server and built React dashboard together with Docker Compose.

```sh
git clone https://github.com/jkthunder279/QuantVol.git
cd QuantVol
docker compose up --build
```

Open [QuantVol](http://127.0.0.1:8000/) or [the API docs](http://127.0.0.1:8000/docs). The [local installation guide](docs/17_installation_and_usage.md) covers the Python and Node route. The app can price options and simulate paths without private files. Market views need imported archives and trained-model views need local checkpoints.

For a Python-only start, create and activate a virtual environment and run

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m quantvol price black-scholes --s 100 --k 100 --r .05
```

On the [verified Ubuntu build](https://github.com/jkthunder279/QuantVol/actions/runs/51902973856), 60 tests passed and three required private archives. The local suite passed all 63. The container check starts without market data, loads the dashboard assets, and checks an analytical option price.

## Explore the research

| Question | Start here |
|---|---|
| How are option prices and Greeks calculated? | [Black-Scholes](docs/06_black_scholes.md), [Heston](docs/08_heston_model.md), [C++ kernels](cpp/native.cpp) |
| What changes when the optimizer uses a surrogate? | [Calibration](quantvol/calibration.py), [experimental design](docs/14_experiment_methodology.md) |
| Do financial constraints improve predictions? | [Arbitrage checks](docs/11_arbitrage_constraints.md), [fresh-grid evidence](docs/validation_2026.json) |
| How do costs and contract sizes affect the hedge? | [Hedging](docs/12_dynamic_hedging.md), [monthly experiment](scripts/monthly_hedges.py) |
| How do I reproduce the experiments? | [Commands](docs/22_reproduction.md), [run records](RESEARCH.md), [issue log](PROBLEMS.md) |
| Where is the rest of the project? | [Deliverable index](docs/21_delivery.md), [learning roadmap](docs/18_learning_roadmap.md) |

## Data and scope

The studies used 249 sessions from 2025 and selected dates in 2024 and 2026. Use [NSE derivatives reports](https://www.nseindia.com/all-reports-derivatives) and only market data you are authorized to use. The repository includes code, aggregate results, trial records and source hashes. Raw archives, trained checkpoints, personal workspace files and generated notebook outputs stay local.

Hedge outcomes are simulations using historical end-of-day marks. Checks on sampled grids cannot prove global arbitrage freedom. The application is for local research and does not place orders.
