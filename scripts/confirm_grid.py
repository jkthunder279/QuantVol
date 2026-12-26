"""Fixed unused Sobol surfaces for follow-up constraint checks."""

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from quantvol.neural import violations
from scripts.focused import HI, LO, ScaledNet


@torch.no_grad()
def evaluate(root):
    out = root / time.strftime("confirm-%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir()
    print(out, flush=True)
    torch.set_num_threads(2)
    u = torch.quasirandom.SobolEngine(5, scramble=True, seed=271828).draw(
        512, dtype=torch.float64
    )
    params = torch.tensor(LO) + torch.tensor(HI - LO) * u
    grid = torch.cartesian_prod(
        torch.linspace(-0.09, 0.09, 37, dtype=torch.float64),
        torch.linspace(0.02, 0.12, 11, dtype=torch.float64),
    )
    x = torch.cat(
        (params.repeat_interleave(len(grid), 0), grid.repeat(len(params), 1)), 1
    )
    rows = []
    for seed in [42, 43]:
        for weight in [0, 10]:
            name = f"s{seed}-w{weight}"
            model = ScaledNet("mlp").double().eval()
            model.load_state_dict(
                torch.load(root / (name + ".pt"), weights_only=True, map_location="cpu")
            )
            v = torch.cat([violations(model, b) for b in x.split(4096)])
            a = v.max(1).values
            rows.append(
                dict(
                    model=name,
                    checks=len(x),
                    flags=int((a > 1e-5).sum()),
                    surfaces=int(
                        (a.reshape(len(params), -1).max(1).values > 1e-5).sum()
                    ),
                    worst=float(a.max()),
                    mean=float(a.mean()),
                )
            )
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / "checks.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    evaluate(parser.parse_args().root)
