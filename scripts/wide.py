"""Paired wide-domain trials. No promotion or changes to existing labels."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts.focused import dataset, train


def main():
    root = Path("experiments") / time.strftime("wide-%Y%m%dT%H%M%SZ", time.gmtime())
    root.mkdir(parents=True)
    print(root, flush=True)
    grid = np.linspace(-0.10, 0.10, 21)
    terms = np.array([0.02, 0.03, 0.045, 0.06, 0.09, 0.13])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = dict(
        grid=grid.tolist(),
        terms=terms.tolist(),
        device=device,
        torch=torch.__version__,
        weights=[0, 10],
        seeds=[42, 43],
        market="First session per month in 2025, retrospective",
        split=[1536, 256, 256],
        epochs=24,
    )
    (root / "config.json").write_text(json.dumps(meta, indent=2))
    start = time.perf_counter()
    d = dataset(grid, terms)
    d.to_parquet(root / "labels.parquet")
    (root / "generation.json").write_text(
        json.dumps(
            dict(
                seconds=time.perf_counter() - start,
                rows=len(d),
                accepted=int(d.ok.sum()),
            )
        )
    )
    print(len(d), d.ok.sum(), device, flush=True)
    for seed in meta["seeds"]:
        for weight in meta["weights"]:
            name = f"s{seed}-w{weight}"
            start = time.perf_counter()
            net, history = train(
                d[d.ok], 1536, seed, weight, device, (-0.09, 0.09, 0.12)
            )
            elapsed = time.perf_counter() - start
            torch.save(net.state_dict(), root / (name + ".pt"))
            (root / (name + ".json")).write_text(
                json.dumps(dict(validation=history, seconds=elapsed), allow_nan=False)
            )
            print(name, min(history), elapsed, flush=True)


if __name__ == "__main__":
    main()
