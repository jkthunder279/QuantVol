"""Post hoc bound sensitivity. Compare cold and warm full-box refinement."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from quantvol.calibration import calibrate
from scripts.focused import HI, LO, recheck
from scripts.wide_eval import samples


def boundary(p):
    z = (np.asarray(p) - LO) / (HI - LO)
    return np.flatnonzero((z < 1e-4) | (z > 1 - 1e-4)).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", type=Path)
    src = ap.parse_args().scores
    out = src / time.strftime("refine-%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir()
    print(out, flush=True)
    rows = []
    for day, x in samples(Path("experiments/holdout26")).items():
        for method in ["cold", "classical", "s42-w0", "s42-w10"]:
            prior = None
            if method != "cold":
                prior = json.loads((src / f"{method}-{day}.json").read_text())
            initial = prior["parameters"] if prior else None
            fit = calibrate(
                x, initial=initial, budget=320, refined=True, cache_phases=True
            )
            recheck(x, fit)
            (out / f"{method}-{day}.json").write_text(json.dumps(fit, allow_nan=False))
            rows.append(
                dict(
                    day=day,
                    method=method,
                    active=boundary(initial) if prior else [],
                    original=prior["ql_test_rmse"] if prior else None,
                    rmse=fit["ql_test_rmse"],
                    success=fit["stages"][-1]["success"],
                    gap=fit["max_grid_gap"],
                    seconds=fit["seconds"] + (prior["seconds"] if prior else 0),
                )
            )
        print(day, flush=True)
    pd.DataFrame(rows).to_csv(out / "refined.csv", index=False)


if __name__ == "__main__":
    main()
