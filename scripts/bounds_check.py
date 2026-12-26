"""Control for budget changes in the six-session bound sensitivity study."""

import json
import time
from contextlib import chdir
from pathlib import Path

import pandas as pd

from quantvol.calibration import calibrate
from quantvol.market import archive_index, chain
from quantvol.synthetic import HIGH, LOW
from scripts.focused import HI, LO, recheck


def main():
    out = Path("experiments") / time.strftime("bounds-%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir()
    print(out, flush=True)
    with chdir("experiments/holdout26"):
        markets = {day: chain(day) for day in sorted(archive_index())}
    rows = []
    for day, x in markets.items():
        for limit, bounds in [("restricted", (LO, HI)), ("broad", (LOW, HIGH))]:
            for budget in (160, 320):
                fit = calibrate(
                    x, limits=bounds, refined=True, cache_phases=True, budget=budget
                )
                recheck(x, fit)
                (out / f"{day}-{limit}-{budget}.json").write_text(
                    json.dumps(fit, allow_nan=False)
                )
                rows.append(
                    dict(
                        day=day,
                        box=limit,
                        budget=budget,
                        rmse=fit["ql_test_rmse"],
                        success=fit["stages"][-1]["success"],
                        v0=fit["parameters"][0],
                        theta=fit["parameters"][2],
                    )
                )
    d = pd.DataFrame(rows)
    d.to_csv(out / "results.csv", index=False)
    print(d.pivot(index="day", columns=["box", "budget"], values="rmse"))


if __name__ == "__main__":
    main()
