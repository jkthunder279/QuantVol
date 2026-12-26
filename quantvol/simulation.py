"""Risk-neutral Monte Carlo. Prices and standard errors use independent units."""

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

from .heston import HestonParameters


def gbm(s, t, v, r=0, q=0, paths=100, steps=64, seed=42, scheme="exact"):
    rng = np.random.default_rng(seed)
    h = t / steps
    dw = rng.normal(size=(steps, paths)) * np.sqrt(h)
    factor = 1 + (r - q) * h + v * dw
    if scheme == "exact":
        factor = np.exp((r - q - v * v / 2) * h + v * dw)
    elif scheme == "milstein":
        factor += 0.5 * v * v * (dw**2 - h)
    elif scheme != "euler":
        raise ValueError(scheme)
    return np.vstack([np.zeros(paths), dw.cumsum(0)]), s * np.vstack(
        [np.ones(paths), factor.cumprod(0)]
    )


def summary(z):
    mean = float(np.mean(z))
    se = float(np.std(z, ddof=1) / np.sqrt(len(z)))
    return dict(
        price=mean, se=se, ci=[mean - 1.96 * se, mean + 1.96 * se], units=len(z)
    )


def monte(s, k, t, v, r=0, q=0, sign=1, paths=10000, seed=42, method="plain"):
    if paths < 32:
        raise ValueError("minimum 32 paths")

    def terminal(z):
        return s * np.exp((r - q - v * v / 2) * t + v * np.sqrt(t) * z)

    def payoff(st):
        return np.maximum(sign * (st - k), 0) * np.exp(-r * t)

    if method == "sobol":
        power = int(np.log2(paths // 16))
        z = np.array(
            [
                payoff(
                    terminal(ndtri(qmc.Sobol(1, seed=seed + i).random_base2(power)))
                ).mean()
                for i in range(16)
            ]
        )
        return dict(**summary(z), paths=16 * 2**power)
    rng = np.random.default_rng(seed)
    z = rng.normal(size=paths // 2 if method == "antithetic" else paths)
    st = terminal(z)
    y = payoff(st)
    if method == "antithetic":
        y = (y + payoff(terminal(-z))) / 2
    elif method == "control":
        pilot = terminal(rng.normal(size=max(100, paths // 10)))
        beta = np.cov(payoff(pilot), pilot)[0, 1] / max(np.var(pilot, ddof=1), 1e-20)
        y -= beta * (st - s * np.exp((r - q) * t))
    elif method != "plain":
        raise ValueError(method)
    return dict(**summary(y), paths=len(y) * 2 if method == "antithetic" else len(y))


def paths_sv(
    s, t, p=HestonParameters(), r=0, q=0, paths=1000, steps=64, seed=42, scheme="qe"
):
    """Andersen QE with trapezoidal integrated variance, or full truncation Euler."""
    v, a, b, x, rho = p
    h = t / steps
    rng = np.random.default_rng(seed)
    S = np.empty((steps + 1, paths))
    V = np.empty_like(S)
    S[0] = s
    V[0] = v
    e = np.exp(-a * h)
    for i in range(steps):
        u = V[i].clip(0)
        z, w = rng.normal(size=(2, paths))
        if scheme == "euler" or x < 1e-7:
            V[i + 1] = V[i] + a * (b - u) * h + x * np.sqrt(u * h) * z
            change = -u * h / 2 + np.sqrt(u * h) * (rho * z + np.sqrt(1 - rho**2) * w)
        elif scheme == "qe":
            m = b + (u - b) * e
            psi = (
                u * x * x * e * (1 - e) / a + b * x * x * (1 - e) ** 2 / (2 * a)
            ) / np.maximum(m * m, 1e-30)
            mask = psi <= 1.5
            B = 2 / np.maximum(psi[mask], 1e-14)
            b2 = B - 1 + np.sqrt(B * (B - 1))
            nxt = V[i + 1]
            nxt[mask] = m[mask] * (np.sqrt(b2) + z[mask]) ** 2 / (1 + b2)
            prob = (psi[~mask] - 1) / (psi[~mask] + 1)
            nxt[~mask] = (
                m[~mask]
                / (1 - prob)
                * np.maximum(np.log((1 - prob) / np.maximum(ndtr(-z[~mask]), 1e-16)), 0)
            )
            integ = h * (u + nxt) / 2
            change = (
                -integ / 2
                + rho / x * (nxt - u - a * b * h + a * integ)
                + np.sqrt((1 - rho * rho) * integ) * w
            )
        else:
            raise ValueError(scheme)
        S[i + 1] = S[i] * np.exp((r - q) * h + change)
    return S, V
