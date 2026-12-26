"""Repeat unconverged daily fits from the original cold start with a larger budget."""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from quantvol.calibration import calibrate
from quantvol.market import chain
from scripts.focused import recheck


def main(root):
    daily = pd.read_csv(root / "daily.csv")
    out = Path("experiments") / time.strftime("budget-%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir()
    rows = []
    for r in daily[daily.success == False].itertuples():  # noqa: E712
        x = chain(r.day)
        fit = calibrate(x, budget=320, refined=True, cache_phases=True)
        recheck(x, fit)
        (out / (r.day + ".json")).write_text(json.dumps(fit, allow_nan=False))
        rows.append(
            dict(
                source=root.name,
                day=r.day,
                before=r.rmse,
                after=fit["ql_test_rmse"],
                before_train=r.fit_rmse,
                after_train=fit["fit_rmse"],
                success=fit["stages"][-1]["success"],
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(out / "review.csv", index=False)
    print(out, table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
