"""Fixed-checkpoint inverse validation. Synthetic observations only, no training."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import qmc

from quantvol.calibration import calibrate, split
from quantvol.heston import reference
from quantvol.pricing import batch_iv, greeks
from scripts.focused import HI, LO, ScaledNet, recheck


def models(root):
    nets = {}
    for seed in (42, 43):
        p = root / f"s{seed}-n1536-w0.pt"
        net = ScaledNet("mlp")
        net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        nets[str(seed)] = net.eval()
    return nets


def synthetic_chain(p, days):
    rows = []
    for d in days:
        for k in np.linspace(-0.025, 0.025, 15):
            strike = float(100 * np.exp(k))
            call = reference(100.0, strike, int(d), p)
            for side, y in [("CE", call), ("PE", call + strike - 100)]:
                rows.append((int(d), int(d), d / 365, 100.0, strike, 1.0, k, side, y))
    x = pd.DataFrame(
        rows,
        columns="days_to_expiry expiry_date time_to_maturity forward_price strike discount_factor log_moneyness option_type closing_price".split(),
    )
    t = x.time_to_maturity.values
    v = batch_iv(
        x.closing_price.values,
        100,
        x.strike.values,
        t,
        1,
        np.where(x.option_type == "CE", 1, -1),
    )
    if not np.isfinite(v).all():
        raise ValueError("QuantLib surface failed IV inversion")
    x["implied_volatility"] = v
    x["vega"] = greeks(100, x.strike.values, t, v)["vega"]
    return x


def eligible(x):
    return bool(
        len(x)
        and x.time_to_maturity.between(0.02, 0.06).all()
        and x.log_moneyness.abs().le(0.04).all()
    )


def evaluate(x, nets, order_seed):
    if not eligible(x):
        raise ValueError("Outside local contract domain")
    jobs = [("classical", "")] + [
        (mode, n) for mode in ("neural", "hybrid") for n in nets
    ]
    result = {}
    for i in np.random.default_rng(order_seed).permutation(len(jobs)):
        mode, n = jobs[i]
        fit = calibrate(x, mode, network=nets.get(n), limits=(LO, HI), refined=True)
        result[mode + n] = recheck(x, fit)
    return result


def summarize(rows):
    d = pd.DataFrame(rows)
    metrics = {}
    for name, g in d.groupby("method"):
        metrics[name] = dict(
            surfaces=len(g),
            median_rmse=float(g.rmse.median()),
            p95_rmse=float(g.rmse.quantile(0.95)),
            max_rmse=float(g.rmse.max()),
            median_ms=float(g.ms.median()),
            converged=int(g.success.sum()),
            median_parameter_error=float(g.parameter_error.median()),
            max_grid_gap=float(g.grid_gap.max()),
        )
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--power", type=int, default=5, choices=range(1, 10))
    args = parser.parse_args()
    nets = models(args.root)
    out = Path("experiments") / time.strftime("recovery-%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir()
    points = qmc.Sobol(7, seed=9217).random_base2(args.power)
    meta = dict(
        synthetic=True,
        seed=9217,
        power=args.power,
        python=platform.python_version(),
        torch=torch.__version__,
        source=str(args.root),
        hashes={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in args.root.glob("s*-n1536-w0.pt")
        },
        lower=LO.tolist(),
        upper=HI.tolist(),
        budget=80,
        holdout="every fifth strike per maturity",
        units="points per 100 forward",
        pricing="QuantLib, zero rates, no noise",
    )
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    print(out, flush=True)
    rows = []
    start = time.perf_counter()
    for i, u in enumerate(points):
        p = LO + (HI - LO) * u[:5]
        days = [8 + int(6 * u[5]), 15 + int(7 * u[6])]
        x = synthetic_chain(p, days)
        fits = evaluate(x, nets, 9217 + i)
        payload = dict(
            truth=p.tolist(), days=days, quotes=x.to_dict(orient="records"), fit=fits
        )
        (out / f"surface-{i:03}.json").write_text(json.dumps(payload, allow_nan=False))
        for name, r in fits.items():
            rows.append(
                dict(
                    surface=i,
                    method=name,
                    rmse=r["ql_test_rmse"],
                    ms=1000 * r["seconds"],
                    success=all(a["success"] for a in r["stages"]),
                    grid_gap=r["max_grid_gap"],
                    parameter_error=float(
                        np.sqrt(np.mean(((r["parameters"] - p) / (HI - LO)) ** 2))
                    ),
                    test=int(split(x).sum()),
                )
            )
        if (i + 1) % 4 == 0:
            print(i + 1, flush=True)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    summary = dict(seconds=time.perf_counter() - start, results=summarize(rows))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
