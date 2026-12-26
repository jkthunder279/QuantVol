"""Local, append-only research runs."""

import json
import platform
import subprocess
import sys
import time
import tracemalloc
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .bench import benchmark
from .calibration import baselines, calibrate
from .hedging import hedge, neural_delta
from .heston import HestonParameters, heston, reference
from .market import chain, ingest
from .neural import load, train
from .pricing import black, bs, implied
from .simulation import monte, paths_sv, summary


def save(file, obj):
    Path(file).parent.mkdir(exist_ok=True, parents=True)
    Path(file).write_text(json.dumps(obj, indent=2, allow_nan=False, default=str))


def demo(day="2025-12-15"):
    ingest()
    x = chain(day)
    if len(x) < 20:
        raise ValueError("Import a bhavcopy with enough liquid pairs")
    if not Path("models/mlp.pt").exists():
        train()
    result = dict(
        day=day,
        contracts=len(x),
        baseline=baselines(x),
        fits=[calibrate(x, m) for m in ("classical", "neural", "hybrid")],
    )
    save("reports/demo.json", result)
    x.to_csv("reports/sample.csv", index=False)
    return result


def run():
    start = time.perf_counter()
    root = Path("experiments") / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    root.mkdir(parents=True)
    git = (
        subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        if __import__("shutil").which("git")
        else ""
    )
    import importlib.metadata as md

    meta = dict(
        seed=42,
        python=sys.version,
        platform=platform.platform(),
        processor=platform.processor(),
        git=git or None,
        packages={
            k: md.version(k) for k in ["numpy", "scipy", "torch", "QuantLib", "pandas"]
        },
        source=[
            json.loads(i.read_text()) for i in Path("data/manifests").glob("*.json")
        ],
        split="Every fifth distinct strike by expiry held out, forwards from full market. Seed-shuffled synthetic IDs modulo 16: 13 validation, 14 test, 15 shifted.",
        config=dict(
            paths=[1000, 10000, 100000, 1000000],
            budget=80,
            rate=0.055,
            calibration_repeats=5,
        ),
    )
    save(root / "environment.json", meta)
    out = {}
    last = start

    def record(key, result):
        nonlocal last
        out[key] = dict(seconds=time.perf_counter() - last, result=result)
        save(root / (key + ".json"), out[key])
        print(key, flush=True)
        last = time.perf_counter()

    record("E01", [float(bs(100, 100, 1, 0.2, 0.05, 0, j)) for j in [1, -1]])
    mc = []
    for n in meta["config"]["paths"]:
        for method in ["plain", "antithetic", "control", "sobol"]:
            tracemalloc.start()
            s = time.perf_counter()
            a = monte(100, 100, 1, 0.2, 0.05, paths=n, method=method)
            mem = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            mc.append(
                dict(
                    **a,
                    method=method,
                    requested=n,
                    error=a["price"] - out["E01"]["result"][0],
                    seconds=time.perf_counter() - s,
                    peak_bytes=mem,
                )
            )
    record("E02", mc)
    inv = {}
    for method in ["bisect", "newton", "brent", "hybrid"]:
        cases = [
            (float(black(100, k, 1, v)), k, v)
            for v in [0.1, 0.2, 0.4]
            for k in range(80, 121)
        ]
        s = time.perf_counter()
        errors = []
        for y, k, v in cases:
            try:
                errors.append(abs(implied(y, 100, k, 1, method=method) - v))
            except ValueError:
                errors.append(None)
        inv[method] = dict(errors=errors, seconds=time.perf_counter() - s)
    record("E03", inv)
    p = HestonParameters()
    record(
        "E04",
        [
            dict(
                days=d,
                k=k,
                fourier=float(heston(100, k, d / 365, p)),
                ql=reference(100.0, k, d, p),
            )
            for k in [90.0, 100.0, 110.0]
            for d in [8, 90, 365]
        ],
    )
    sv = []
    for params in [p, HestonParameters(0.04, 1, 0.04, 0.6, -0.7)]:
        for method in ["qe", "euler"]:
            for steps in [16, 64, 128]:
                S, V = paths_sv(100, 1, params, paths=20000, steps=steps, scheme=method)
                sv.append(
                    dict(
                        **summary(np.maximum(S[-1] - 100, 0)),
                        steps=steps,
                        method=method,
                        p=list(params),
                        negative=float((V < 0).mean()),
                        exact=float(heston(100, 100, 1, params)),
                    )
                )
    record("E05", sv)
    d = demo()
    x = chain()
    record("E06", d)
    record("E07", dict(svi=d["baseline"]["svi"], heston=d["fits"][0]))
    models = {k.stem: json.loads(k.read_text()) for k in Path("models").glob("*.json")}
    record("E08", models)
    record("E09", {k: m["metrics"]["test"] for k, m in models.items()})
    fits = {}
    for mode in ["classical", "neural", "hybrid"]:
        vals = [calibrate(x, mode) for _ in range(5)]
        secs = [a["seconds"] for a in vals]
        fits[mode] = dict(
            median=float(np.median(secs)), p95=float(np.percentile(secs, 95)), runs=vals
        )
    for name, a in fits.items():
        delta = fits["classical"]["median"] - a["median"]
        a["speedup"] = fits["classical"]["median"] / a["median"]
        a["training_only_break_even"] = (
            models["mlp"]["seconds"] / delta if delta > 0 else None
        )
    record("E10", fits)
    record("E11", {k: m["metrics"]["ood"] for k, m in models.items()})
    net = load()
    record(
        "E12",
        [
            dict(
                s=s,
                neural=float(neural_delta(net, s, 100, 1, p)[0]),
                exact=float(
                    (heston(s + 0.01, 100, 1, p) - heston(s - 0.01, 100, 1, p)) / 0.02
                ),
            )
            for s in range(85, 116, 5)
        ],
    )
    record("E13", [hedge(m, paths=128) for m in ["none", "bs", "heston", "neural"]])
    record("E14", benchmark())
    record(
        "E15",
        {
            k: [m["train_rows"], m["metrics"]["test"]["iv_mae"]]
            for k, m in models.items()
            if m["kind"] == "mlp"
        },
    )
    record(
        "E16",
        {
            k: [
                m["weight"] if m["kind"] == "constrained" else 0,
                m["metrics"]["test"]["frequency"],
            ]
            for k, m in models.items()
            if m["kind"] != "residual"
        },
    )
    import duckdb

    days = duckdb.execute(
        "select distinct valuation_date from read_parquet('data/processed/*.parquet') order by 1"
    ).fetchall()
    record(
        "E17",
        {"pending": "requires multiple dates"}
        if len(days) < 2
        else {str(day.date()): calibrate(chain(str(day.date()))) for (day,) in days},
    )
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for m in set(z["method"] for z in mc):
        subset = [z for z in mc if z["method"] == m]
        axes[0].loglog(
            [z["paths"] for z in subset],
            [abs(z["error"]) for z in subset],
            "o-",
            label=m,
        )
    axes[0].legend()
    axes[0].set(xlabel="Paths", ylabel="Absolute error")
    for a in d["fits"]:
        axes[1].scatter(x.strike, a["residuals"], s=6, label=a["mode"])
    axes[1].legend()
    axes[1].set(xlabel="Strike", ylabel="Exact price residual")
    axes[2].bar(list(fits), [a["median"] * 1000 for a in fits.values()])
    axes[2].set_ylabel("End-to-end ms")
    fig.savefig(root / "summary.png")
    save(
        "reports/latest.json",
        dict(root=str(root), seconds=time.perf_counter() - start, results=out),
    )
    return root
