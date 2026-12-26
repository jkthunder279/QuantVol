"""Exploratory refinement on training surfaces only, with an equal-step control."""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from quantvol.neural import violations
from quantvol.synthetic import FEATURES
from scripts.focused import ScaledNet
from scripts.wide_eval import audit


def train_step(net, data, target, probes, weight, opt):
    # Optimize the worst 32 sampled slopes plus the standard scaled IV loss.
    err = (net(data) - target) / data[:, 0].sqrt()
    penalties = violations(net, probes).square().sum(1)
    loss = err.square().mean() + weight * penalties.topk(32).values.mean()
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
    opt.step()
    return int((penalties > 1e-10).sum().detach())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    out = root / time.strftime("collocation-%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir()
    d = pd.read_parquet(root / "labels.parquet")
    train = d[(d.split == "train") & d.ok]
    x = torch.tensor(train[FEATURES].values, dtype=torch.float32)
    y = torch.tensor(train.iv.values, dtype=torch.float32)
    params = torch.tensor(
        d[d.split == "train"].drop_duplicates("id")[FEATURES[:5]].values,
        dtype=torch.float32,
    )
    torch.set_num_threads(2)
    print(out, flush=True)
    for seed in [42, 43]:
        for w in [0, 5]:
            net = ScaledNet("mlp")
            net.load_state_dict(
                torch.load(
                    root / f"s{seed}-w0.pt", map_location="cpu", weights_only=True
                )
            )
            rng = torch.Generator().manual_seed(720 + seed)
            opt = torch.optim.AdamW(net.parameters(), lr=0.00001)
            flags = []
            for _ in range(160):
                idx = torch.randint(len(x), (1024,), generator=rng)
                p = params[torch.randint(len(params), (1024,), generator=rng)]
                u = torch.rand((len(p), 2), generator=rng)
                probes = torch.cat(
                    (p, u[:, :1] * 0.18 - 0.09, u[:, 1:] * 0.1 + 0.02), 1
                )
                flags.append(train_step(net, x[idx], y[idx], probes, w, opt))
            net.eval()
            name = f"s{seed}-w{w}"
            torch.save(net.state_dict(), out / (name + ".pt"))
            metrics = audit(net, d)
            metrics.update(seed=seed, weight=w, train_flags=flags, steps=160)
            (out / (name + ".json")).write_text(json.dumps(metrics, allow_nan=False))
            print(name, metrics["flags"], metrics["iv_mae_pp"], sum(flags), flush=True)


if __name__ == "__main__":
    main()
