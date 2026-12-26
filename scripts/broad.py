"""Higher variance study with a frozen chronological cross-period test."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import qmc

from quantvol.synthetic import HIGH, LOW
from scripts.focused import dataset, train

DATES = [
    "2024-07-10",
    "2024-08-14",
    "2024-09-11",
    "2024-10-09",
    "2024-11-13",
    "2024-12-11",
]


def design():
    u = qmc.Sobol(5, seed=314159).random_base2(11)
    p = LOW + (HIGH - LOW) * u
    for j in [0, 2]:
        p[:, j] = LOW[j] * (HIGH[j] / LOW[j]) ** u[:, j]
    return np.random.default_rng(314160).permutation(p)


def main():
    out = Path("experiments") / time.strftime("broad-%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir(parents=True)
    print(out, flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    grid = np.linspace(-0.1, 0.1, 21)
    terms = np.array([0.02, 0.03, 0.045, 0.06, 0.09, 0.13])
    meta = dict(
        dates=DATES,
        limits=[LOW.tolist(), HIGH.tolist()],
        seeds=[42, 43],
        device=device,
        version=torch.__version__,
        epochs=24,
        grid=grid.tolist(),
        terms=terms.tolist(),
        budget=160,
        repeat=3,
        primary="seed 42 neural vs direct, median per-date held-out QuantLib RMSE <= 1.05 x classical and lower median solver time, all final stages converged, all dates covered",
        secondary="seed 43 and hybrid, descriptive",
    )
    (out / "design.json").write_text(json.dumps(meta, indent=2))
    start = time.perf_counter()
    d = dataset(grid, terms, design())
    d.to_parquet(out / "labels.parquet")
    print(len(d), d.ok.sum(), flush=True)
    (out / "generation.json").write_text(
        json.dumps(dict(accepted=int(d.ok.sum()), seconds=time.perf_counter() - start))
    )
    for seed in meta["seeds"]:
        start = time.perf_counter()
        m, h = train(d[d.ok], 1536, seed, 0, device)
        torch.save(m.state_dict(), out / f"s{seed}.pt")
        result = dict(validation=h, seconds=time.perf_counter() - start)
        (out / f"s{seed}.json").write_text(json.dumps(result, allow_nan=False))
        print(seed, min(h), result["seconds"], flush=True)


if __name__ == "__main__":
    main()
