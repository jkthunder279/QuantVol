"""Measure v2 label support and integration bias without modifying baseline files."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from quantvol.heston import heston, reference
from quantvol.market import chain
from quantvol.neural import load, predict
from quantvol.pricing import black


def audit():
    x = chain()
    fits = json.loads(Path("reports/optimizer_checks.json").read_text())
    data = pd.read_parquet(
        "data/synthetic/v2-research-42-sobol", filters=[("split", "=", "train")]
    )
    low = data.query("v0<=.015 and maturity<=.04 and abs(log_moneyness)<=.04")
    result = {
        "support": {
            k: g.numerical_quality_flag.value_counts().to_dict()
            for k, g in [("short", low), ("joint", low.query("theta<=.02"))]
        }
    }
    net = load()
    for name in ["ls", "mlp"]:
        p = fits[name]["parameters"]
        rows = []
        for days, g in x.groupby("days_to_expiry"):
            f = float(g.forward_price.iloc[0])
            k = g.strike.to_numpy()
            t = days / 365
            d = float(g.discount_factor.iloc[0])
            signs = np.where(g.option_type == "CE", 1, -1)
            ref = d * np.array(
                [
                    reference(f, float(a), int(days), p, sign=int(s))
                    for a, s in zip(k, signs)
                ]
            )
            neural = black(f, k, t, predict(net, p, np.log(k / f), t), d, signs)
            row = dict(
                days=int(days),
                max_neural_gap=float(abs(neural - ref).max()),
                reference=ref.tolist(),
                neural=neural.tolist(),
            )
            for n, m in [(192, 55), (320, 82), (512, 250), (768, 500)]:
                z = heston(f, k, t, p, d, signs, n=n, end=m / np.sqrt(t))
                row[str(n)] = float(abs(z - ref).max())
            rows.append(row)
        result[name] = rows
    return result


if __name__ == "__main__":
    start = time.perf_counter()
    result = audit()
    result["seconds"] = time.perf_counter() - start
    path = Path("experiments") / time.strftime("audit-%Y%m%dT%H%M%SZ", time.gmtime())
    path.mkdir()
    (path / "results.json").write_text(json.dumps(result, indent=2))
    print(path, result["support"])
    for name in ["ls", "mlp"]:
        for row in result[name]:
            print(name, {k: v for k, v in row.items() if not isinstance(v, list)})
