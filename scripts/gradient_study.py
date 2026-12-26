"""Compare row-wise FP64 autograd to the existing FP32 finite-difference solver."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from quantvol.calibration import calibrate
from quantvol.market import chain
from scripts.focused import HI, LO, recheck
from scripts.recovery import eligible, models


def compare(frame, nets, seed):
    if not eligible(frame):
        raise ValueError("Outside local box")
    tasks = [(n, auto) for n in nets for auto in [False, True]]
    for i in np.random.default_rng(seed).permutation(len(tasks)):
        n, auto = tasks[i]
        result = calibrate(
            frame,
            "neural",
            network=nets[n],
            limits=(LO, HI),
            refined=True,
            autodiff=auto,
        )
        yield n, auto, recheck(frame, result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", type=Path)
    panel = parser.parse_args().panel
    cfg = json.loads((panel / "config.json").read_text())
    for name, digest in cfg["hashes"].items():
        if (
            hashlib.sha256((Path(cfg["source"]) / name).read_bytes()).hexdigest()
            != digest
        ):
            raise ValueError("changed checkpoint")
    nets = models(Path(cfg["source"]))
    dest = Path("experiments") / time.strftime(
        "gradients-%Y%m%dT%H%M%SZ", time.gmtime()
    )
    dest.mkdir()
    (dest / "config.json").write_text(
        json.dumps(
            dict(
                panel=str(panel),
                date="2025-12-15",
                order_seed=307,
                market_repeats=5,
                fp64=True,
            ),
            indent=2,
        )
    )
    print(dest, flush=True)
    rows = []

    def trial(x, key, i, truth=None):
        fits = {}
        for n, auto, r in compare(x, nets, 307 + i):
            name = n + ("-fp64" if auto else "-fp32")
            fits[name] = r
            if i < 0:
                continue
            rows.append(
                dict(
                    method=name,
                    case=key,
                    kind="synthetic" if truth is not None else "market",
                    rmse=r["ql_test_rmse"],
                    ms=r["seconds"] * 1000,
                    success=r["stages"][0]["success"],
                    calls=r["stages"][0]["calls"],
                    parameter_error=None
                    if truth is None
                    else float(
                        np.sqrt(
                            np.mean(
                                ((np.array(r["parameters"]) - truth) / (HI - LO)) ** 2
                            )
                        )
                    ),
                )
            )
        (dest / (key + ".json")).write_text(json.dumps(fits, allow_nan=False))

    x = chain()
    trial(x, "warmup", -1)
    for i in range(5):
        trial(x, f"market-{i}", i)
    for i in range(2 ** cfg["power"]):
        key = f"surface-{i:03}"
        data = json.loads((panel / (key + ".json")).read_text())
        trial(pd.DataFrame(data["quotes"]), key, 5 + i, data["truth"])
    d = pd.DataFrame(rows)
    d.to_csv(dest / "metrics.csv", index=False)
    stats = d.groupby(["kind", "method"]).agg(
        count=("rmse", "size"),
        median_rmse=("rmse", "median"),
        median_ms=("ms", "median"),
        median_parameter_error=("parameter_error", "median"),
        converged=("success", "sum"),
    )
    stats.to_csv(dest / "summary.csv")
    print(stats.to_string())


if __name__ == "__main__":
    main()
