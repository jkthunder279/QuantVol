"""Fixed evaluation of wider models. Retain scores even on solver failure."""

import argparse
import json
import time
from contextlib import chdir
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from quantvol.calibration import calibrate
from quantvol.market import archive_index, chain
from quantvol.neural import call, violations
from quantvol.synthetic import FEATURES
from scripts.focused import HI, LO, ScaledNet, recheck


def audit(model, data):
    test = data[(data.split == "test") & data.ok]
    x = torch.tensor(test[FEATURES].values, dtype=torch.float64)
    probes = torch.cartesian_prod(
        torch.linspace(-0.089, 0.089, 47, dtype=torch.float64),
        torch.linspace(0.021, 0.119, 13, dtype=torch.float64),
    )
    parameters = torch.tensor(
        data[data.split == "test"].drop_duplicates("id")[FEATURES[:5]].values,
        dtype=torch.float64,
    )
    net = model.double()
    with torch.no_grad():
        v = net(x)
        price = call(x[:, 5], x[:, 6], v)
        errors = torch.cat(
            [
                violations(net, torch.cat((p.expand(len(probes), 5), probes), 1))
                for p in parameters
            ]
        )
    checks = {}
    for col, name in enumerate(
        ["monotone", "vertical", "convex", "calendar", "lower", "upper"]
    ):
        a = errors[:, col]
        checks[name] = dict(
            flags=int((a > 1e-5).sum()), worst=float(a.max()), mean=float(a.mean())
        )
    model.float()
    return dict(
        rows=len(test),
        iv_mae_pp=float(np.abs(v.numpy() - test.iv.values).mean() * 100),
        price_mae_per100=float(np.abs(price.numpy() - test.price.values).mean() * 100),
        probes=len(errors),
        flags=int((errors.max(1).values > 1e-5).sum()),
        checks=checks,
    )


def samples(holdout):
    months = {}
    for day in sorted(archive_index()):
        if day.startswith("2025-"):
            months.setdefault(day[:7], day)
    if len(months) != 12:
        raise ValueError("need all 12 months")
    result = {day: chain(day) for day in months.values()}
    pins = json.loads(Path("configs/holdout26.json").read_text())
    with chdir(holdout):
        editions = archive_index()
        if any(
            len(editions.get(day, [])) != 1 or Path(editions[day][0]).stem != sha
            for day, sha in pins.items()
        ):
            raise ValueError("holdout archive hash mismatch")
        days = sorted(archive_index())
        if days != [
            "2026-01-07",
            "2026-02-04",
            "2026-03-04",
            "2026-04-01",
            "2026-05-06",
            "2026-06-03",
        ]:
            raise ValueError("unexpected validation sessions")
        result.update({day: chain(day) for day in days})
    return result


def covered(x):
    return bool(
        len(x)
        and x.time_to_maturity.between(0.02, 0.13).all()
        and x.log_moneyness.abs().le(0.10).all()
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--holdout", type=Path, default=Path("experiments/holdout26"))
    p.add_argument(
        "--weights", type=Path, help="Optional experimental weights directory"
    )
    p.add_argument("--wait", type=int, default=0)
    args = p.parse_args()
    weights = args.weights or args.root
    out = weights / time.strftime("scores-%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir()
    print(out, flush=True)
    d = pd.read_parquet(args.root / "labels.parquet")
    markets = samples(args.holdout)
    rows = []
    for name in ["classical", "s42-w0", "s42-w10", "s43-w0", "s43-w10"]:
        net = None
        if name != "classical":
            deadline = time.monotonic() + args.wait
            while not (weights / (name + ".json")).exists():
                if time.monotonic() > deadline:
                    raise TimeoutError(name)
                time.sleep(4)
            net = ScaledNet("mlp")
            net.load_state_dict(
                torch.load(
                    weights / (name + ".pt"), map_location="cpu", weights_only=True
                )
            )
            net.eval()
            metrics = audit(net, d)
            (out / (name + ".json")).write_text(
                json.dumps(metrics, indent=2, allow_nan=False)
            )
            print(name, metrics["iv_mae_pp"], metrics["flags"], flush=True)
        for day, x in markets.items():
            row = dict(day=day, method=name, covered=covered(x), n=len(x))
            rows.append(row)
            if not row["covered"]:
                continue
            fit = calibrate(
                x,
                "neural" if net else "classical",
                limits=(LO, HI),
                network=net,
                refined=True,
                cache_phases=True,
                autodiff=net is not None,
                budget=160,
            )
            recheck(x, fit)
            row.update(
                rmse=fit["ql_test_rmse"],
                success=fit["stages"][-1]["success"],
                gap=fit["max_grid_gap"],
                seconds=fit["seconds"],
            )
            (out / f"{name}-{day}.json").write_text(json.dumps(fit, allow_nan=False))
        df = pd.DataFrame(rows)
        df[df.method == name].to_csv(out / (name + ".csv"), index=False)
        print(
            name,
            df[df.method == name].groupby(df.day.str[:4]).rmse.agg(["count", "median"]),
            flush=True,
        )
    df.to_csv(out / "results.csv", index=False)


if __name__ == "__main__":
    main()
