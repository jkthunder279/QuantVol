"""Mine convexity hot spots on training surfaces only. Exploratory equal-step study."""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from quantvol.neural import violations
from quantvol.synthetic import FEATURES
from scripts.collocation import train_step
from scripts.focused import HI, LO, ScaledNet
from scripts.wide_eval import audit


@torch.no_grad()
def mine(model, parameters):
    grid = torch.cartesian_prod(
        torch.linspace(-0.09, 0.09, 31), torch.linspace(0.02, 0.12, 9)
    )
    grid = grid.to(parameters)
    points = torch.cat(
        (parameters.repeat_interleave(len(grid), 0), grid.repeat(len(parameters), 1)), 1
    )
    severity = torch.cat(
        [violations(model, z).max(1).values for z in points.split(4096)]
    )
    return points[severity.topk(128).indices], int((severity > 1e-5).sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    root = args.root
    prefix = "stress64" if args.stress else "mined"
    out = root / time.strftime(prefix + "-%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir()
    print(out, flush=True)
    d = pd.read_parquet(root / "labels.parquet")
    train = d[(d.split == "train") & d.ok]
    x = torch.tensor(train[FEATURES].values, dtype=torch.float32)
    y = torch.tensor(train.iv.values, dtype=torch.float32)
    params = torch.tensor(
        d[d.split == "train"].drop_duplicates("id")[FEATURES[:5]].values,
        dtype=torch.float32,
    )
    if args.stress:
        # Independent parameter draws weighted toward the edges of the box.
        u = torch.quasirandom.SobolEngine(5, scramble=True, seed=997).draw(
            1024, dtype=torch.float64
        )
        params = torch.tensor(LO) + torch.tensor(HI - LO) * (
            torch.sin(torch.pi * u / 2) ** 2
        )
        x, y = x.double(), y.double()
    torch.set_num_threads(2)
    for seed in [42, 43]:
        net = ScaledNet("mlp")
        state = torch.load(
            root / f"s{seed}-w0.pt", map_location="cpu", weights_only=True
        )
        net.load_state_dict(state)
        net.to(params)
        probes, count = mine(net, params)
        print(seed, count, flush=True)
        for w in [0, 10]:
            net.to(params)
            net.load_state_dict(state)
            rng = torch.Generator().manual_seed(900 + seed)
            opt = torch.optim.AdamW(net.parameters(), lr=0.00002)
            for _ in range(120):
                idx = torch.randint(len(x), (1024,), generator=rng)
                train_step(net, x[idx], y[idx], probes, w, opt)
            name = f"s{seed}-w{w}"
            torch.save(net.state_dict(), out / (name + ".pt"))
            metrics = audit(net.eval(), d)
            metrics.update(seed=seed, weight=w, train_flags=count, steps=120)
            (out / (name + ".json")).write_text(json.dumps(metrics, allow_nan=False))
            print(name, count, metrics["flags"], metrics["iv_mae_pp"], flush=True)


if __name__ == "__main__":
    main()
