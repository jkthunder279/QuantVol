# Research reproduction

Run these commands from the repository root after [installation](17_installation_and_usage.md). Where needed, supply your own authorized archives and train local checkpoints.

## Research commands
```powershell
python -m quantvol data download --day 2025-12-15 --end 2025-12-19
python -m quantvol data validate
python -m quantvol price black-scholes --s 100 --k 100 --r .05
python -m quantvol price heston
python -m quantvol price monte-carlo
python -m quantvol generate --size research
python -m scripts.isolated train --model constrained --size research --epochs 22
python -m quantvol calibrate hybrid --model constrained
python -m quantvol hedge neural
python -m quantvol benchmark
python -m scripts.isolated experiments
python -m quantvol report
```

For the complete configured CPU training sequence run `python -m scripts.isolated reproduce`. This writes under a fresh experiments directory. The unwrapped scripts.reproduce command replaces active checkpoints. Preserve prior weights first if needed. Dataset version, size, seed and sampler form the cache key. Use smoke, development, research or full. The experiment runner records timestamped JSON and a figure under experiments plus reports/latest.json. Run `python scripts/check_notebooks.py` after full training and experiments to execute all 18 lessons. Executed copies stay in reports/executed.

## Follow-up experiments
The original v2 benchmark is preserved. The dashboard shows the latest local challenge separately. For the measured follow-up and caveats see [RESEARCH.md](../RESEARCH.md). On the prepared Windows installation the pinned CPU package snapshot is requirements-win-py312.lock. It has not been tested on a fresh machine.

Run from the project root. All commands below write new dated artifacts under experiments. The audit requires existing v2 reports, checkpoints and synthetic shards. The challenge uses the path from the scaled run.

```powershell
python -m scripts.inverse_audit
python -m scripts.focused
python -m scripts.challenge experiments/scaled-20261223T164354Z
python -m scripts.history
python -m scripts.device_check
```

The scaled model requires scripts.focused.ScaledNet and its own state dictionary. It is only evaluated within the local box. Do not install it under models/mlp.pt. The dashboard comparison button runs the original checkpoint with a refined grid. The overview reports the separate archived experiments. See the installation guide for optional browser checks.

For permitted modern NSE daily archives, import one edition per day. Run the history script after processing. Cold fits use the same default initial vector. Warm fits use only the preceding available successful cold estimate. These measure same-day fit. For an expiry-complete interval beginning on the first imported date, use e.g. `python -m scripts.history --start 2025-12-15 --hedge 2025-12-23 26000 2025-12-30 --cost 0.0002`. Requires consistent lots, valid calls before expiry and the same traded future through expiry. Check missing sessions yourself against the trading calendar. End-of-day marks approximate execution, fractional lots are allowed, funding is assumed at 5.5% continuous, and settlement uses the terminal underlying mark. The original archive alone supports only a single date. See the 2025 extension below.

## Native pricing
CMake, Ninja, pybind11 and a C++20 compiler are optional. With MinGW, keep its bin directory on PATH for the OpenMP runtime.

```powershell
$bind = python -m pybind11 --cmakedir
$exe = python -c "import sys;print(sys.executable)"
cmake -S cpp -B build -G Ninja "-Dpybind11_DIR=$bind" "-DPython_EXECUTABLE=$exe" -DCMAKE_BUILD_TYPE=Release
cmake --build build
python -m pytest tests/test_extended.py
```

## Reading order
Start with [option foundations](02_financial_foundations.md), then [the transform](08_heston_model.md), [experiment design](14_experiment_methodology.md) and [limitations](16_limitations.md). The API never places orders. Prices are model values or historical observations, with no live execution or investment recommendation.
## 2026-12-24 | Archive, GPU, and hedge extension

Use Python 3.12 from the project root. Retain the local v2 snapshot. Never run scripts.reproduce in the original research tree because it writes baseline paths. For a fresh, authorized data workspace use the following sequence.

    python -m scripts.archive_bank --year
    python -m scripts.import_bank --wait 1000
    python -m scripts.import_daily experiments/special2025
    python -m scripts.annual experiments/scaled-20261223T164354Z --expected 249
    python -m scripts.history --start 2025-12-15 --hedge 2025-12-23 26000 2025-12-30 --cost 0.0002
    python -m scripts.monthly_hedges

Before import_daily, place only the [February 1 NSE ZIP](https://archives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_20250201_F_0000.csv.zip) in experiments/special2025. Verify SHA-256 525095eb4971385618e888e9087934bb18f6135c297794354b9c572874c76cbb. The [pinned public mirror](https://github.com/SantoshSrinivas79/NSE-FNO-Data-bank/tree/0e793a9aa7c0c6e0925cebfa90305ec9729ad11d/data/2025) supplies 248 weekday archives. Only the December 15 control and six December follow-up files were cross-checked byte for byte. Calendar references include NSE circulars CMTR65587 and FAOP65730 and the October 21 Muhurat file. Keep raw data, weights, private manifests and GPU packages outside version control. The annual command needs the local restricted-domain checkpoints for both seeds.

We used an isolated Torch 2.6.0+cu124 install with experiments/cuda124 first on PYTHONPATH for python -m scripts.device_check and python -m scripts.cuda_replica experiments/scaled-20261223T164354Z. The RTX 3050 Laptop completed 24 epochs in 35.166 seconds. IV MAE was 0.090204 percentage points with zero flags in 70,308 sampled checks. QuantLib RMSE on the tuning date was 1.9522 points. Finite checks cannot guarantee arbitrage freedom.

The first session of each month determines the earliest clean call expiry 8 to 14 days ahead, then the nearest strike to spot and first traded future lasting through expiry. The daily ledger accrues cash at 5.5 percent continuously, adds previous holdings times futures price changes and lot size, deducts proportional fees on turnover, then pays the option payoff at expiry. In hedges-20261224T035109Z, 11 of 12 paths passed. The April 7 parity flag excluded April. At 2 bp daily rebalancing, fractional and whole-lot median terminal cash were INR 1402.35 and 451.15. Worst results were -23019.12 and -40152.46. At 10 bp both medians became negative. These simulated hedges omit execution slippage, rolls and margin funding. Selection on data quality may omit stressed markets.

Files include scripts/archive_bank.py, import_bank.py, import_daily.py, annual.py, monthly_hedges.py, history.py, cuda_replica.py, quantvol/market.py, api.py, local.py, frontend/src.tsx and tests/test_research_extension.py. The isolated pytest suite passed 49 tests. Ruff check quantvol tests scripts and mypy --ignore-missing-imports quantvol passed after formatting three legacy scripts and annotating the API. Frontend tsc --noEmit and vite build passed with large bundle warnings. HTTP returned 249 dates and rejected the out-of-range December 16 local request. Next, assess solver failures and validate the report.
