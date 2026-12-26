import numpy as np

from .calibration import fit_svi, svi
from .heston import heston
from .pricing import batch_iv, black


def surfaces(x, p):
    curves = []
    prev = None
    for t, g in x.groupby("time_to_maturity"):
        a = g.groupby("strike", as_index=False).mean(numeric_only=True)
        if len(a) < 6:
            continue
        k = a.log_moneyness.values
        v = a.implied_volatility.values
        params = fit_svi(k, v * v * t)
        grid = np.linspace(k.min(), k.max(), 81)
        w = svi(grid, params)
        strike = np.exp(grid)
        c = black(1, strike, t, np.sqrt(w / t))
        slopes = np.diff(c) / np.diff(strike)
        cal = None
        if prev is not None:
            lower, u = prev
            mask = (grid >= lower[0]) & (grid <= lower[-1])
            cal = int((w[mask] < np.interp(grid[mask], lower, u) - 1e-9).sum())
        prev = grid, w
        hv = batch_iv(heston(1, np.exp(k), t, p, n=320), 1, np.exp(k), t)
        curves.append(
            dict(
                days=round(365 * t),
                strike=a.strike.tolist(),
                k=k.tolist(),
                market=v.tolist(),
                variance=(v * v * t).tolist(),
                svi=np.sqrt(svi(k, params) / t).tolist(),
                heston=[float(i) if np.isfinite(i) else None for i in hv],
                atm=float(np.interp(0, k, v)) if k.min() <= 0 <= k.max() else None,
                skew=float(np.polyfit(k, v, 1)[0]),
                butterfly=int((np.diff(slopes) < -1e-8).sum()),
                calendar=cal,
                interpolation_mae=float(
                    abs(
                        np.interp(k[1::2][: len(k[2::2])], k[::2], v[::2])
                        - v[1::2][: len(k[2::2])]
                    ).mean()
                ),
            )
        )
    return curves

