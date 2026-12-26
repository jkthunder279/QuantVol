"""European pricing. Rates and volatilities are annual decimals."""

import numpy as np
from scipy.optimize import bisect, brentq
from scipy.special import ndtr


def check(f, k, t, d, v, sign):
    if not np.all(
        np.isfinite(f)
        & np.isfinite(k)
        & np.isfinite(t)
        & np.isfinite(d)
        & np.isfinite(v)
        & (f > 0)
        & (k > 0)
        & (t >= 0)
        & (d > 0)
        & (v >= 0)
        & (np.abs(sign) == 1)
    ):
        raise ValueError("invalid contract")


def bounds(f, k, d=1, sign=1):
    return d * np.maximum(sign * (f - k), 0), d * np.where(np.asarray(sign) == 1, f, k)


def black(f, k, t, v, d=1, sign=1):
    f, k, t, v, d, sign = map(np.asarray, (f, k, t, v, d, sign))
    check(f, k, t, d, v, sign)
    w = v * np.sqrt(t)
    with np.errstate(over="ignore"):
        a = (np.log(f) - np.log(k)) / np.where(w, w, 1) + w / 2
    return np.where(
        w,
        d * sign * (f * ndtr(sign * a) - k * ndtr(sign * (a - w))),
        bounds(f, k, d, sign)[0],
    )


def bs(s, k, t, v, r=0, q=0, sign=1):
    return black(s * np.exp((r - q) * t), k, t, v, np.exp(-r * t), sign)


def greeks(s, k, t, v, r=0, q=0, sign=1):
    check(s, k, t, 1, v, sign)
    if np.any(np.asarray(t) * v <= 0):
        raise ValueError("interior Greeks only")
    u = np.sqrt(t)
    a = (np.log(s / k) + (r - q + v * v / 2) * t) / (v * u)
    b = a - v * u
    pdf = np.exp(-q * t - a * a / 2) / np.sqrt(2 * np.pi)
    delta = sign * np.exp(-q * t) * ndtr(sign * a)
    bond = sign * k * np.exp(-r * t) * ndtr(sign * b)
    return dict(
        delta=delta,
        gamma=pdf / (s * v * u),
        vega=s * pdf * u,
        theta=q * s * delta - r * bond - s * pdf * v / (2 * u),
        rho=t * bond,
        vanna=-pdf * b / v,
        volga=s * pdf * u * a * b / v,
        charm=q * delta - pdf * ((r - q) / (v * u) - b / (2 * t)),
    )


def numerical(s, k, t, v, r=0, q=0, sign=1):
    args = np.array([s, k, t, v, r, q, sign], float)

    def p(i, h):
        a = args.copy()
        a[i] += h
        return bs(*a)

    def diff(i, h):
        return (p(i, h) - p(i, -h)) / (2 * h)

    h = s * 1e-4
    return dict(
        delta=diff(0, h),
        gamma=(p(0, h) + p(0, -h) - 2 * p(0, 0)) / h**2,
        theta=-diff(2, min(t / 2, 1e-6)),
        vega=diff(3, min(v / 2, 1e-6)),
        rho=diff(4, 1e-6),
    )


def implied(price, f, k, t, d=1, sign=1, method="hybrid", limit=100):
    check(f, k, t, d, 0, sign)
    lo, hi = bounds(f, k, d, sign)
    if t <= 0 or not lo <= price < hi:
        raise ValueError("outside IV domain")
    if price == lo:
        return 0.0
    u = np.sqrt(t)
    m = np.log(f / k)

    def err(x):
        a = m / (x * u) + x * u / 2 if x else 0
        return (
            d * sign * (f * ndtr(sign * a) - k * ndtr(sign * (a - x * u))) - price
            if x
            else lo - price
        )

    lower = 0.0
    h = 0.5
    while err(h) < 0 and h < 128:
        h *= 2
    if method in ("brent", "bisect"):
        return (brentq if method == "brent" else bisect)(err, lower, h, maxiter=limit)
    if method not in ("newton", "hybrid"):
        raise ValueError(method)
    x = 0.2
    for _ in range(limit):
        y = err(x)
        if abs(y) < 1e-13 * f * d:
            return x
        if y > 0:
            h = x
        else:
            lower = x
        g = (
            d
            * f
            * u
            * np.exp(-0.5 * (m / (x * u) + x * u / 2) ** 2)
            / np.sqrt(2 * np.pi)
        )
        z = x - y / g if g > 1e-14 else -1
        if not lower < z < h:
            if method == "newton":
                raise ValueError("Newton left bracket")
            z = (lower + h) / 2
        x = z
    raise ValueError("IV iteration limit")


def batch_iv(price, f, k, t, d=1, sign=1):
    """Vectorized bisection with missing values for invalid observations."""
    lo, hi = bounds(f, k, d, sign)
    a, b = 0.0, 8.0
    for _ in range(43):
        x = (a + b) / 2
        low = black(f, k, t, x, d, sign) < price
        a, b = np.where(low, x, a), np.where(low, b, x)
    return np.where(
        (price >= lo) & (price < hi) & (t > 0) & (a < 8 - 1e-11), (a + b) / 2, np.nan
    )

