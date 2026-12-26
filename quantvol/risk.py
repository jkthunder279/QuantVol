"""Historical futures marking and contract-level exposures."""

import numpy as np
import pandas as pd

from .pricing import greeks


def exposures(positions: pd.DataFrame) -> pd.DataFrame:
    """Signed quantity in lots, sensitivities per spot index point."""
    out = positions.copy()
    g = greeks(
        *(
            out[k].values
            for k in ["spot", "strike", "years", "vol", "rate", "yield", "sign"]
        )
    )
    for key, val in g.items():
        out[key] = out["lots"] * out["lot_size"] * val
    return out


def futures_ledger(
    marks: pd.DataFrame,
    strike: float,
    premium: float,
    rate: float,
    cost: float = 0.0,
    frequency: int = 1,
    threshold: float = 0.0,
    whole_lots: bool = False,
) -> pd.DataFrame:
    """One short call. Mark settled futures, accrue cash, then trade at each close.
    Requires preselected, unrolled future expiring on or after the option.
    """
    if (
        not np.isfinite([strike, premium, rate, cost, threshold]).all()
        or strike <= 0
        or min(premium, cost, threshold) < 0
        or not isinstance(frequency, int)
        or frequency < 1
    ):
        raise ValueError("invalid contract, costs or rebalance settings")
    x = marks.copy()
    for col in ["date", "expiry", "future_expiry"]:
        x[col] = pd.to_datetime(x[col])
    x = x.sort_values("date").reset_index(drop=True)
    if (
        x[["date", "expiry", "future_expiry"]].isna().any().any()
        or len(x) < 2
        or x.date.duplicated().any()
        or x.expiry.nunique() != 1
        or x.future_expiry.nunique() != 1
        or x.date.iloc[-1] != x.expiry.iloc[0]
        or x.future_expiry.iloc[0] < x.expiry.iloc[0]
    ):
        raise ValueError("supply one series ending at option expiry with no roll")
    if (
        not np.isfinite(
            x[["spot", "future", "lot_size", "future_lot", "vol"]].to_numpy(float)
        ).all()
        or not (x[["spot", "future", "lot_size", "future_lot", "vol"]] > 0).all().all()
        or x.lot_size.nunique() != 1
        or x.future_lot.nunique() != 1
    ):
        raise ValueError("invalid or changing lot or mark")
    cash = premium * x.lot_size.iloc[0]
    pos = 0.0
    rows = []
    for i, a in x.iterrows():
        opening = cash
        funding = variation = payoff = 0.0
        if i:
            dt = (a.date - x.date[i - 1]).days / 365
            funding = opening * np.expm1(rate * dt)
            variation = pos * a.future_lot * (a.future - x.future[i - 1])
            cash += funding + variation
        tau = (a.expiry - a.date).days / 365
        if tau:
            # Proportional basis approximation dF/dS = F/S, deterministic implied carry.
            carry = np.log(a.future / a.spot) / ((a.future_expiry - a.date).days / 365)
            delta = greeks(a.spot, strike, tau, a.vol, rate, rate - carry)["delta"]
            target = delta * a.lot_size * a.spot / (a.future_lot * a.future)
            if whole_lots:
                target = float(np.rint(target))
            if i % frequency or abs(target - pos) < threshold:
                target = pos
        else:
            payoff = max(a.spot - strike, 0) * a.lot_size
            cash -= payoff
            target = 0.0
        fee = abs(target - pos) * a.future * a.future_lot * cost
        cash -= fee
        rows.append(
            dict(
                date=a.date,
                spot=a.spot,
                future=a.future,
                basis=a.future - a.spot,
                opening=opening,
                funding=funding,
                variation=variation,
                payoff=payoff,
                traded_lots=target - pos,
                future_lots=target,
                fee=fee,
                cash=cash,
            )
        )
        pos = target
    return pd.DataFrame(rows)


def autodiff(s, k, t, v, r=0, q=0, sign=1):
    """Independent Black spot derivatives through discounted normal expectations."""
    import torch

    S, T, V, R = [
        torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in (s, t, v, r)
    ]
    F = S * ((R - q) * T).exp()
    w = V * T.sqrt()
    a = (F / k).log() / w + w / 2
    price = (
        (-R * T).exp()
        * sign
        * (F * torch.special.ndtr(sign * a) - k * torch.special.ndtr(sign * (a - w)))
    )
    delta, dt, vega, rho = torch.autograd.grad(price, (S, T, V, R), create_graph=True)
    gamma, vanna, charm = torch.autograd.grad(delta, (S, V, T), retain_graph=True)
    volga = torch.autograd.grad(vega, V)[0]
    return {
        k: float(v.detach())
        for k, v in dict(
            delta=delta,
            gamma=gamma,
            vega=vega,
            theta=-dt,
            rho=rho,
            vanna=vanna,
            charm=-charm,
            volga=volga,
        ).items()
    }
