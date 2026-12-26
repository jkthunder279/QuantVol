"""Normalized log-forward transform and two Fourier inversions."""

from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy.special import roots_legendre

from .pricing import black, check


class HestonParameters(NamedTuple):
    """Initial variance, reversion, long variance, vol of variance and correlation."""

    v0: float = 0.04
    kappa: float = 2.0
    theta: float = 0.04
    xi: float = 0.3
    rho: float = -0.7

    @property
    def feller(self):
        return 2 * self.kappa * self.theta >= self.xi**2


@lru_cache(32)
def nodes(n, end):
    u, w = roots_legendre(n)
    return (u + 1) * end / 2, w * end / 2


def cf(u, t, p):
    v, a, b, x, r = p
    h = a - r * x * 1j * u
    z = u * (u + 1j)
    d = np.sqrt(h * h + x * x * z)
    m = -x * x * z / (h + d)
    g = m / (h + d)
    e = -np.expm1(-d * t)
    log = np.log1p(g * e / (1 - g))
    return np.exp((a * b * (m * t - 2 * log) + v * m * e / (1 - g + g * e)) / x**2)


def heston(
    f, k, t, p=HestonParameters(), discount=1, sign=1, n=192, end=None, method="prob"
):
    """One maturity, scalar or batched strikes. No clipping of numerical errors."""
    k = np.asarray(k)
    check(f, k, t, discount, 0, sign)
    v, a, b, x, r = p
    if (
        not np.isfinite(p).all()
        or min(v, b, x) < 0
        or a <= 0
        or abs(r) >= 1
        or r * x >= a
    ):
        raise ValueError("outside supported transform domain")
    if not t or x < 1e-6:
        return black(
            f,
            k,
            t,
            np.sqrt(b + (v - b) * (-np.expm1(-a * t) / (a * t) if t else 1)),
            discount,
            sign,
        )
    u, w = nodes(n, end or min(4000, max(120, 55 / np.sqrt(t))))
    phase = np.exp(-1j * np.log(k / f)[..., None] * u) * w / np.pi
    if method == "prob":
        c = (f - k) / 2 + np.real(
            phase * (f * cf(u - 1j, t, p) - k[..., None] * cf(u, t, p)) / (1j * u)
        ).sum(-1)
    elif method == "lewis":
        c = f - np.sqrt(f * k) * np.real(
            phase * cf(u - 0.5j, t, p) / (u * u + 0.25)
        ).sum(-1)
    else:
        raise ValueError(method)
    return discount * (c - np.where(np.asarray(sign) == -1, f - k, 0))


def reference(s, k, days, p, r=0.0, q=0.0, sign=1):
    import QuantLib as ql

    date = ql.Date(1, 1, 2025)
    settings = ql.Settings.instance()
    old = settings.evaluationDate
    try:
        settings.evaluationDate = date

        def curve(y):
            return ql.YieldTermStructureHandle(
                ql.FlatForward(date, y, ql.Actual365Fixed())
            )

        process = ql.HestonProcess(
            curve(r), curve(q), ql.QuoteHandle(ql.SimpleQuote(s)), *p
        )
        opt = ql.VanillaOption(
            ql.PlainVanillaPayoff(ql.Option.Call if sign == 1 else ql.Option.Put, k),
            ql.EuropeanExercise(date + days),
        )
        opt.setPricingEngine(
            ql.AnalyticHestonEngine(ql.HestonModel(process), 1e-10, 10000)
        )
        return opt.NPV()
    finally:
        settings.evaluationDate = old
