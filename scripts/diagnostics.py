"""Independent checks on the fitted surface and model sensitivity."""

import numpy as np
import pandas as pd

from quantvol.calibration import calibrate
from quantvol.hedging import hedge
from quantvol.market import chain
from quantvol.neural import load
from quantvol.research import save
from quantvol.synthetic import FEATURES, generate


def diagnostics():
    x = chain()
    out = {}
    for optimizer in ["ls", "lbfgs", "multi", "lm", "de"]:
        out[optimizer] = calibrate(
            x, optimizer=optimizer, budget=12 if optimizer == "de" else 80
        )
    for objective in ["huber", "vega", "iv"]:
        out[objective] = calibrate(x, objective=objective)
    out["maturity"] = calibrate(x, hold="maturity")
    for kind in ["mlp", "constrained", "residual"]:
        out[kind] = calibrate(x, "neural", kind=kind)
    save("reports/optimizer_checks.json", out)
    save(
        "reports/stress.json",
        [
            dict(
                cost=c,
                frequency=f,
                **{
                    k: v
                    for k, v in hedge(cost=c, frequency=f, paths=2048).items()
                    if k not in ("cost", "ledger", "pnl")
                },
            )
            for c in [0, 0.0002, 0.001]
            for f in [1, 5, 10]
        ],
    )
    d = pd.read_parquet(generate("research")).query(
        'numerical_quality_flag=="ok" and split=="test"'
    )
    # Reuse an identical v2 holdout for all three research models.
    import torch

    detail = {}
    for kind in ["mlp", "constrained", "residual"]:
        m = load(kind)
        with torch.no_grad():
            pred = m(torch.tensor(d[FEATURES].values, dtype=torch.float32)).numpy()
        a = d.assign(error=abs(d.implied_volatility - pred))
        pivot = a.pivot_table(index="maturity", columns="log_moneyness", values="error")
        g = a.groupby("surface_id").error.agg(["sum", "size"]).to_numpy()
        boot = g[np.random.default_rng(42).integers(len(g), size=(2000, len(g)))].sum(1)
        detail[kind] = dict(
            maturity=pivot.index.tolist(),
            k=pivot.columns.tolist(),
            error=pivot.values.tolist(),
            mae_ci=np.quantile(boot[:, 0] / boot[:, 1], [0.025, 0.975]).tolist(),
        )
    save("reports/diagnostics.json", detail)
    print({k: v["mae_ci"] for k, v in detail.items()})


if __name__ == "__main__":
    diagnostics()
