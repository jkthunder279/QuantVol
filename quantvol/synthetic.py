"""Resumable parameter-group synthetic datasets."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from .heston import heston
from .pricing import batch_iv, greeks

LOW = np.array([0.003, 0.5, 0.005, 0.1, -0.95])
HIGH = np.array([0.16, 5, 0.16, 1, 0.2])
FEATURES = ["v0", "kappa", "theta", "xi", "rho", "log_moneyness", "maturity"]
SIZES = dict(smoke=16, development=512, research=3200, full=12288)
TIMES = np.array([0.02, 0.04, 0.08, 0.16, 0.32, 0.65, 1.0, 2.0])


def generate(size="smoke", seed=42, sampler="sobol", workers=1):
    from concurrent.futures import ThreadPoolExecutor

    root = Path(f"data/synthetic/v2-{size}-{seed}-{sampler}")
    root.mkdir(exist_ok=True, parents=True)
    n = SIZES[size]
    points = {
        "sobol": lambda: qmc.Sobol(5, seed=seed).random_base2(int(np.ceil(np.log2(n))))[
            :n
        ],
        "latin": lambda: qmc.LatinHypercube(5, seed=seed).random(n),
        "random": lambda: np.random.default_rng(seed).random((n, 5)),
    }[sampler]()

    # Permute whole surfaces before modulo assignment to avoid Sobol bit aliasing.
    points = np.random.default_rng(seed + 1).permutation(points)

    def surface(i):
        p = LOW + (HIGH - LOW) * points[i]
        if i % 16 == 15:
            p[0] += 0.16
        k = np.linspace(-0.2, 0.2, 15)
        K = np.exp(k)
        c = np.array([heston(1, K, t, p) for t in TIMES])
        b = np.array(
            [heston(1, K, t, p, n=320, end=max(180, 82 / np.sqrt(t))) for t in TIMES]
        )
        return np.column_stack(
            [
                np.full(c.size, i),
                np.tile(p, (c.size, 1)),
                np.tile(k, len(TIMES)),
                np.repeat(TIMES, len(k)),
                b.ravel(),
                abs(b - c).ravel(),
            ]
        )

    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, n, 64):
            path = root / f"{start:05}.parquet"
            if path.exists():
                continue
            df = pd.DataFrame(
                np.vstack(list(pool.map(surface, range(start, min(start + 64, n))))),
                columns=[
                    "surface_id",
                    *FEATURES,
                    "normalized_call_price",
                    "grid_error",
                ],
            )
            k = np.exp(df.log_moneyness.values)
            t = df.maturity.values
            v = batch_iv(df.normalized_call_price.values, 1, k, t)
            df["implied_volatility"] = v
            df["vega"] = greeks(1, k, t, np.where((v > 1e-6) & np.isfinite(v), v, 0.2))[
                "vega"
            ]
            df["feller_ratio"] = 2 * df.kappa * df.theta / df.xi**2
            df["numerical_quality_flag"] = np.select(
                [~np.isfinite(v) | (v < 1e-6), df.grid_error > 1e-8, df.vega < 1e-5],
                ["bounds", "grid", "vega"],
                default="ok",
            )
            df["split"] = np.select(
                [
                    df.surface_id % 16 == 15,
                    df.surface_id % 16 == 14,
                    df.surface_id % 16 == 13,
                ],
                ["ood", "test", "validation"],
                default="train",
            )
            tmp = path.with_suffix(".tmp")
            df.to_parquet(tmp, index=False)
            tmp.replace(path)
            print(path, flush=True)
    return root
