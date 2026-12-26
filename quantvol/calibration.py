"""All optimizer outputs are scored again by the Fourier model."""

import time

import numpy as np
from scipy.optimize import differential_evolution, least_squares, minimize
from scipy.special import expit, logit

from .heston import heston
from .pricing import batch_iv, black
from .synthetic import HIGH, LOW


def svi(k, p):
    a, b, r, m, s = p
    return a + b * (r * (k - m) + np.hypot(k - m, s))


def fit_svi(k, w):
    res = least_squares(
        lambda p: svi(k, p) - w,
        [0, 0.01, -0.3, 0, 0.03],
        bounds=([-0.5, 0, -0.999, -1, 0.0001], [1, 3, 0.999, 1, 2]),
        gtol=1e-13,
        max_nfev=1000,
    )
    a, b, r, m, s = res.x
    if a + b * s * np.sqrt(1 - r * r) < 0:
        raise ValueError("negative minimum SVI variance")
    return res.x


def split(x, hold="strike"):
    if hold == "maturity":
        return (x.expiry_date == x.expiry_date.max()).values
    return (x.groupby("expiry_date").strike.rank(method="dense") % 5 == 0).values


def prepared_slice(f, k, t, d, sign):
    """Cache parameter-independent Fourier phases for a fixed maturity and strike set."""
    from .heston import cf, nodes

    strikes, inverse = np.unique(k, return_inverse=True)
    u, w = nodes(768, 500 / np.sqrt(t))
    phase = np.exp(-1j * np.log(strikes / f)[:, None] * u) * w / np.pi
    adjustment = np.where(sign == -1, f - k, 0.0)

    def prices(p):
        a = f * cf(u - 1j, t, p)
        b = cf(u, t, p)
        values = (f - strikes) / 2 + np.real(
            phase * (a - strikes[:, None] * b) / (1j * u)
        ).sum(axis=-1)
        return d * (values[inverse] - adjustment)

    return prices


def neural_objective(net, p, contracts, targets):
    """FP64 residuals and row-wise Jacobian for independent contract predictions."""
    import torch

    from .neural import call

    log_k, t, df, parity = contracts.T
    with torch.enable_grad():
        params = (
            torch.tensor(p, dtype=torch.float64).repeat(len(log_k), 1).requires_grad_()
        )
        features = torch.cat([params, contracts[:, :2]], dim=1)
        prices = df * call(log_k, t, net(features)) - parity
        jac = torch.autograd.grad(prices.sum(), params)[0]
    return (prices.detach() - targets).numpy(), jac.numpy()


def calibrate(
    x,
    mode="classical",
    objective="price",
    optimizer="ls",
    budget=80,
    initial=None,
    kind="mlp",
    hold="strike",
    *,
    network=None,
    limits=(LOW, HIGH),
    refined=False,
    autodiff=False,
    cache_phases=False,
    warm_budget=None,
):
    start = time.perf_counter()
    if warm_budget is not None and (
        mode != "hybrid" or type(warm_budget) is not int or not 0 < warm_budget < budget
    ):
        raise ValueError(
            "warm_budget must leave at least one exact evaluation in hybrid mode"
        )
    warm = budget // 2 if warm_budget is None else warm_budget
    if mode not in ("classical", "neural", "hybrid"):
        raise ValueError(mode)
    if mode != "classical":
        from .neural import load, predict

        net = load(kind) if network is None else network
    lower, upper = limits
    x = x.reset_index(drop=True)
    f, k, t, d, y, iv, vega, m = [
        x[c].to_numpy(float)
        for c in [
            "forward_price",
            "strike",
            "time_to_maturity",
            "discount_factor",
            "closing_price",
            "implied_volatility",
            "vega",
            "log_moneyness",
        ]
    ]
    sign = np.where(x.option_type == "CE", 1, -1)
    test = split(x, hold)
    train = ~test
    if not test.any() or not train.any():
        raise ValueError("insufficient contracts")
    groups = [np.flatnonzero(t == u) for u in np.unique(t)]

    if autodiff:
        if mode == "classical" or optimizer != "ls" or objective != "price":
            raise ValueError("autodiff requires neural or hybrid price least squares")
        if not ((abs(m) <= 0.2) & (t >= 0.02) & (t <= 2)).all():
            raise ValueError("outside surrogate domain")
        import copy

        import torch

        precise = copy.deepcopy(net).cpu().double().eval()
        contracts = torch.tensor(
            np.column_stack([m, t, d * f, np.where(sign < 0, d * (f - k), 0)])[train],
            dtype=torch.float64,
        )
        targets = torch.tensor(y[train], dtype=torch.float64)

    if cache_phases:
        if not refined:
            raise ValueError("cached phases require refined grid")
        prepared = [
            (j, prepared_slice(f[j[0]], k[j], t[j[0]], d[j[0]], sign[j]))
            for j in groups
        ]

    def exact(p, n=192):
        out = np.empty_like(y)
        if cache_phases:
            for j, prices in prepared:
                out[j] = prices(p)
            return out
        for j in groups:
            i = j[0]
            out[j] = heston(
                f[i],
                k[j],
                t[i],
                p,
                d[i],
                sign[j],
                n=768 if refined else n,
                end=500 / np.sqrt(t[i])
                if refined
                else (max(180, 82 / np.sqrt(t[i])) if n > 192 else None),
            )
        return out

    def approx(p):
        valid = (abs(m) <= 0.2) & (t >= 0.02) & (t <= 2)
        z = black(f, k, t, predict(net, p, m, t), d, sign)
        if not valid.all():
            z[~valid] = exact(p)[~valid]
        return z

    def residual(z):
        e = z - y
        if objective == "vega":
            e /= np.maximum(vega, 1)
        elif objective == "iv":
            e = np.nan_to_num(batch_iv(z, f, k, t, d, sign) - iv, nan=10.0)
        elif objective == "spread":
            spread = (x.ask - x.bid).values
            if not np.all(spread > 0):
                raise ValueError("actual quotes required")
            e /= spread
        elif objective not in ("price", "huber"):
            raise ValueError(objective)
        if objective == "huber":
            e = np.sign(e) * np.sqrt(np.where(abs(e) <= 1, e**2, 2 * abs(e) - 1))
        return e[train]

    initial = np.asarray(
        initial if initial is not None else [0.012, 2, 0.025, 0.35, -0.5]
    )
    records = []

    def solve(fn, p, b):
        calls = 0
        trace = []

        def fun(a):
            nonlocal calls
            calls += 1
            err = residual(fn(a))
            trace.append(float(np.mean(err**2)))
            return err

        def cost(a):
            return np.mean(fun(a) ** 2)

        bounds = list(zip(lower, upper))
        if autodiff and fn == approx:
            cached = None

            def both(a):
                nonlocal cached, calls
                if cached is None or not np.array_equal(cached[0], a):
                    err, jac = neural_objective(precise, a, contracts, targets)
                    cached = (a.copy(), err, jac)
                    calls += 1
                    trace.append(float(np.mean(err**2)))
                return cached

            res = least_squares(
                lambda a: both(a)[1],
                p,
                jac=lambda a: both(a)[2],
                bounds=(lower, upper),
                max_nfev=b,
            )
            sol = res.x
        elif optimizer == "lm":

            def transform(z):
                return lower + (upper - lower) * expit(z)

            res = least_squares(
                lambda z: fun(transform(z)),
                logit(np.clip((p - lower) / (upper - lower), 1e-6, 1 - 1e-6)),
                method="lm",
                max_nfev=b,
                diff_step=0.001,
            )
            sol = transform(res.x)
        elif optimizer == "lbfgs":
            res = minimize(
                cost,
                p,
                bounds=bounds,
                method="L-BFGS-B",
                options=dict(maxiter=b, eps=1e-5),
            )
            sol = res.x
        elif optimizer == "de":
            res = differential_evolution(
                cost, bounds, seed=42, maxiter=b, popsize=5, polish=False, x0=p
            )
            sol = res.x
        elif optimizer in ("ls", "multi"):
            starts = [p] + (
                [lower + 0.5 * (upper - lower)] if optimizer == "multi" else []
            )
            res = min(
                [
                    least_squares(
                        fun,
                        s,
                        bounds=(lower, upper),
                        diff_step=0.001 if fn == approx else None,
                        max_nfev=max(1, b // len(starts)),
                    )
                    for s in starts
                ],
                key=lambda r: r.cost,
            )
            sol = res.x
        else:
            raise ValueError(optimizer)
        records.append(
            dict(
                success=bool(res.success),
                message=str(res.message),
                calls=calls,
                trace=trace,
                parameters=sol.tolist(),
            )
        )
        return sol

    p = solve(
        exact if mode == "classical" else approx,
        initial,
        budget if mode != "hybrid" else warm,
    )
    if mode == "hybrid":
        p = solve(exact, p, budget - warm)
    z = exact(p, 320)
    v = batch_iv(z, f, k, t, d, sign)

    def rmse(a):
        return float(np.sqrt(np.mean(a * a)))

    jac = np.column_stack(
        [(exact(p + step) - exact(p - step))[train] / 2e-6 for step in np.eye(5) * 1e-6]
    )
    singular = np.linalg.svd(jac, compute_uv=False)
    return dict(
        mode=mode,
        autodiff=autodiff,
        optimizer=optimizer,
        objective=objective,
        initial=initial.tolist(),
        bounds=[lower.tolist(), upper.tolist()],
        parameters=p.tolist(),
        stages=records,
        singular=singular.tolist(),
        condition=float(singular[0] / max(singular[-1], 1e-15)),
        fit_rmse=rmse((z - y)[train]),
        test_rmse=rmse((z - y)[test]),
        iv_mae=float(np.nanmean(abs(v[test] - iv[test]))),
        invalid_iv=int(np.isnan(v[test]).sum()),
        residuals=(z - y).tolist(),
        held_out=test.tolist(),
        seconds=time.perf_counter() - start,
    )


def baselines(x):
    test = split(x)
    y = x.closing_price.values

    def price(v):
        return black(
            x.forward_price,
            x.strike,
            x.time_to_maturity,
            v,
            x.discount_factor,
            np.where(x.option_type == "CE", 1, -1),
        )

    def flat(mask):
        return least_squares(
            lambda v: (price(v) - y)[mask], [0.15], bounds=(0.0001, 3)
        ).x[0]

    const = flat(~test)
    slice_vol = np.zeros(len(x))
    smooth = slice_vol.copy()
    for t in x.time_to_maturity.unique():
        group = x.time_to_maturity.values == t
        fit = group & ~test
        slice_vol[group] = flat(fit)
        params = fit_svi(
            x.log_moneyness.values[fit], x.implied_volatility.values[fit] ** 2 * t
        )
        smooth[group] = np.sqrt(svi(x.log_moneyness.values[group], params) / t)
    return {
        key: dict(
            test_rmse=float(np.mean((price(v) - y)[test] ** 2) ** 0.5),
            vol=np.broadcast_to(v, y.shape).tolist(),
        )
        for key, v in dict(flat=const, maturity=slice_vol, svi=smooth).items()
    }
