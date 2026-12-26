"""E17, retrospective daily fits and frozen first-session-of-month checks."""

import argparse
import json
import platform
import time
from pathlib import Path

import pandas as pd

from quantvol.calibration import calibrate
from quantvol.market import archive_index, chain
from scripts.focused import recheck
from scripts.history import coverage, transfer
from scripts.recovery import eligible, evaluate, models


def annual(root, year, expected):
    archives = {
        d: Path(paths[0]).stem
        for d, paths in sorted(archive_index().items())
        if d.startswith(str(year) + "-") and len(paths) == 1
    }
    if len(archives) != expected:
        raise ValueError(
            f"Expected {expected} unique sessions, received {len(archives)}"
        )
    calendar = coverage(archives, f"{year}-01-01", f"{year}-12-31")
    if calendar["missing"] or calendar["unexpected"]:
        raise ValueError("Session dates differ from trading calendar")
    first = {}
    for day in archives:
        first.setdefault(day[:7], day)
    out = Path("experiments") / time.strftime("annual-%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir()
    nets = models(root)
    start = time.perf_counter()
    meta = dict(
        year=year,
        archives=archives,
        rate=0.055,
        rate_source="assumed continuous",
        python=platform.python_version(),
        local=str(root),
        monthly=list(first.values()),
        design_date="2025-12-15",
        calendar=calendar,
        grid="768 nodes cutoff 500/sqrt(T)",
        budget=80,
        initial=[0.012, 2, 0.025, 0.35, -0.5],
        holdout="every fifth strike within expiry, both sides",
    )
    (out / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(out, flush=True)
    rows = []
    monthly = []
    previous = None
    for i, day in enumerate(archives):
        x = chain(day)
        info = dict(
            day=day,
            n=len(x),
            expiries=x.expiry_date.nunique(),
            local_eligible=eligible(x),
        )
        try:
            fit = calibrate(x, refined=True, cache_phases=True)
            result = dict(cold=fit)
            info.update(
                rmse=fit["test_rmse"],
                fit_rmse=fit["fit_rmse"],
                condition=fit["condition"],
                seconds=fit["seconds"],
                success=fit["stages"][-1]["success"],
                **dict(zip(["v0", "kappa", "theta", "xi", "rho"], fit["parameters"])),
            )
            if previous is not None:
                result["previous"] = previous[0]
                result["transfer"] = transfer(x, previous[1])
                info["transfer_rmse"] = result["transfer"]["rmse"]
            previous = (day, fit["parameters"]) if info["success"] else None
            if day in first.values() or day > "2025-12-15":
                recheck(x, fit)
                info["ql_rmse"] = fit["ql_test_rmse"]
                if eligible(x):
                    local = evaluate(x, nets, int(day.replace("-", "")))
                    result["local"] = local
                    for method, r in local.items():
                        monthly.append(
                            dict(
                                day=day,
                                period="monthly" if day in first.values() else "later",
                                method=method,
                                rmse=r["ql_test_rmse"],
                                max_gap=r["max_grid_gap"],
                                seconds=r["seconds"],
                                success=all(a["success"] for a in r["stages"]),
                            )
                        )
            (out / (day + ".json")).write_text(json.dumps(result, allow_nan=False))
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            info["error"] = str(exc)
            previous = None
        rows.append(info)
        if (i + 1) % 20 == 0:
            print(i + 1, day, flush=True)
    daily = pd.DataFrame(rows)
    daily.to_csv(out / "daily.csv", index=False)
    bench = pd.DataFrame(monthly)
    bench.to_csv(out / "local.csv", index=False)
    report = dict(
        seconds=time.perf_counter() - start,
        sessions=len(rows),
        scored=int(daily.rmse.count()),
        converged=int(daily.success.sum()),
        eligible=int(daily.local_eligible.sum()),
        median_rmse=float(daily.rmse.median()),
        p95_rmse=float(daily.rmse.quantile(0.95)),
        median_transfer_all_contracts=float(daily.transfer_rmse.median()),
        design="retrospective",
        local=[],
    )
    if not bench.empty:
        for (period, method), g in bench.groupby(["period", "method"]):
            report["local"].append(
                dict(
                    period=period,
                    method=method,
                    dates=len(g),
                    median_rmse=float(g.rmse.median()),
                    max_gap=float(g.max_gap.max()),
                    success=int(g.success.sum()),
                )
            )
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--year", type=int, default=2025)
    p.add_argument("--expected", type=int, default=249)
    args = p.parse_args()
    annual(args.root, args.year, args.expected)
