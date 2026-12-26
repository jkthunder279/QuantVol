"""Self-financing short-call ledger for a simulated tradable asset."""

import numpy as np

from .heston import HestonParameters, heston
from .pricing import greeks
from .simulation import paths_sv


def neural_delta(net, s, k, t, p, r=0, q=0):
    import torch

    from .neural import call

    spot = torch.tensor(np.atleast_1d(s), dtype=torch.float64, requires_grad=True)
    f = spot * np.exp((r - q) * t)
    m = (k / f).log()
    z = torch.stack(
        [torch.as_tensor(a, dtype=spot.dtype).expand_as(spot) for a in (*p, m, t)], 1
    )
    value = f * np.exp(-r * t) * call(m, z[:, 6], net(z.float()).double())
    return torch.autograd.grad(value.sum(), spot)[0].numpy()


def hedge(
    strategy="bs",
    paths=128,
    steps=20,
    s=100.0,
    k=100.0,
    t=0.25,
    r=0.03,
    q=0.0,
    vol=0.2,
    cost=0.0002,
    slippage=0.0,
    frequency=1,
    threshold=0.0,
    multiplier=1,
    seed=42,
    p=HestonParameters(),
):
    S, V = paths_sv(s, t, p, r, q, paths, steps, seed)
    h = t / steps
    cash = np.full(
        paths, float(heston(s * np.exp((r - q) * t), k, t, p, np.exp(-r * t)))
    )
    pos = np.zeros(paths)
    fees = pos.copy()
    turn = pos.copy()
    ledger = []
    if strategy == "neural":
        from .neural import load

        net = load()
    for i, spot in enumerate(S):
        tau = (steps - i) * h
        if i:
            cash = cash * np.exp(r * h) + pos * S[i - 1] * np.expm1(q * h)
        if i == steps or strategy == "none":
            target = np.zeros(paths)
        elif i % frequency:
            target = pos
        elif strategy == "bs":
            target = greeks(spot, k, tau, vol, r, q)["delta"]
        elif strategy in ("heston", "neural"):
            u = V[i].clip(0)
            target = np.zeros(paths)
            mask = (
                (u >= 0.003)
                & (u <= 0.16)
                & (abs(np.log(k / spot) - (r - q) * tau) <= 0.2)
                & (tau >= 0.02)
                & (tau <= 2)
                if strategy == "neural"
                else np.zeros(paths, bool)
            )
            if mask.any():
                target[mask] = neural_delta(
                    net, spot[mask], k, tau, (u[mask], *p[1:]), r, q
                )
            for j in np.flatnonzero(~mask):

                def value(a):
                    return heston(
                        a * np.exp((r - q) * tau),
                        k,
                        tau,
                        (u[j], *p[1:]),
                        np.exp(-r * tau),
                    )

                target[j] = (value(spot[j] + 0.01) - value(spot[j] - 0.01)) / 0.02
        else:
            raise ValueError(strategy)
        trade = target - pos
        if i < steps:
            trade[abs(trade) < threshold] = 0
        fee = abs(trade) * spot * (cost + slippage)
        fees += fee
        turn += abs(trade)
        cash -= trade * spot + fee
        pos = pos + trade
        if i == steps:
            cash -= np.maximum(spot - k, 0)
        ledger.append(
            dict(
                step=i,
                spot=float(spot[0]),
                cash=float(cash[0]),
                position=float(pos[0]),
                cost=float(fee[0]),
                assets=float(cash[0] + pos[0] * spot[0]),
            )
        )
    pnl = cash * multiplier
    var = np.quantile(-pnl, 0.95)
    return dict(
        strategy=strategy,
        pnl=pnl.tolist(),
        ledger=ledger,
        rmse=float(np.mean(pnl**2) ** 0.5),
        mae=float(abs(pnl).mean()),
        std=float(pnl.std()),
        var=float(var),
        es=float(-pnl[-pnl >= var].mean()),
        cost=float(fees.mean() * multiplier),
        turnover=float(turn.mean() * multiplier),
    )
