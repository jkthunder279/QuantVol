"""Separate low-variance pilot. No v2 training, test or checkpoint writes."""

import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import qmc

from quantvol.calibration import calibrate, split
from quantvol.heston import heston, reference
from quantvol.market import chain
from quantvol.neural import Net, violations
from quantvol.pricing import batch_iv, greeks
from quantvol.synthetic import FEATURES

LO = np.array([0.003, 0.5, 0.005, 0.1, -0.95])
HI = np.array([0.025, 5, 0.06, 1, 0.2])
K = np.linspace(-0.04, 0.04, 13)
T = np.array([0.02, 0.03, 0.045, 0.06])


def labels(strikes=K, maturities=T, parameters=None):
    points = qmc.Sobol(5, seed=73).random_base2(11)
    if parameters is None:
        parameters = LO + (HI - LO) * np.random.default_rng(74).permutation(points)
    for i, p in enumerate(parameters):
        for t in maturities:

            def price(n, end):
                return heston(1, np.exp(strikes), t, p, n=n, end=end / np.sqrt(t))

            a = price(512, 250)
            b = price(768, 500)
            yield np.column_stack(
                [
                    np.tile([i, *p], (len(strikes), 1)),
                    strikes,
                    np.full_like(strikes, t),
                    b,
                    abs(a - b),
                ]
            )


def dataset(strikes=K, maturities=T, parameters=None):
    d = pd.DataFrame(
        np.vstack(list(labels(strikes, maturities, parameters))),
        columns=["id", *FEATURES, "price", "gap"],
    )
    k = np.exp(d.log_moneyness.values)
    t = d.maturity.values
    v = batch_iv(d.price.values, 1, k, t)
    d["iv"] = v
    d["ok"] = (
        (d.gap < 1e-8)
        & np.isfinite(v)
        & (v > 1e-6)
        & (greeks(1, k, t, np.where(v > 1e-6, v, 0.2))["vega"] > 1e-5)
    )
    d["split"] = np.select(
        [d.id < 1536, d.id < 1792], ["train", "validation"], default="test"
    )
    return d


class ScaledNet(Net):
    """Learn the positive IV / sqrt(v0) ratio on this bounded local domain."""

    def forward(self, x):
        return x[:, 0].sqrt() * super().forward(x)


def train(d, count, seed, weight, device, probe_bounds=(-0.03, 0.03, 0.05)):
    def tensors(g):
        return [
            torch.tensor(z, dtype=torch.float32, device=device)
            for z in (g[FEATURES].values, g.iv.values)
        ]

    x, y = tensors(d[d.id < count])
    vx, vy = tensors(d[d.split == "validation"])
    torch.manual_seed(seed)
    m = ScaledNet("mlp").to(device)
    m.mu.copy_(x.mean(0))
    m.scale.copy_(x.std(0))
    opt = torch.optim.AdamW(m.parameters(), lr=0.0007)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 24)
    best = np.inf
    hist = []
    for epoch in range(24):
        for idx in torch.randperm(len(x), device=device).split(1024):
            z = x[idx]
            loss = ((m(z) - y[idx]) / z[:, 0].sqrt()).square().mean()
            if weight:
                probes = z[:128].clone()
                probes[:, 5].clamp_(*probe_bounds[:2])
                probes[:, 6].clamp_(max=probe_bounds[2])
                loss = loss + weight * violations(m, probes).square().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1)
            opt.step()
        scheduler.step()
        with torch.no_grad():
            val = float((m(vx) - vy).abs().mean())
            hist.append(val)
            if val < best:
                state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                best = val
    m = m.cpu()
    m.load_state_dict(state)
    return m.eval(), hist


def score(m, d):
    g = d[d.split == "test"]
    x = torch.tensor(g[FEATURES].values, dtype=torch.float32)
    grid = torch.cartesian_prod(
        torch.linspace(-0.03, 0.03, 31), torch.linspace(0.021, 0.049, 9)
    )
    with torch.no_grad():
        err = m(x).numpy() - g.iv.values
        checks = (
            torch.cat(
                [
                    violations(m, torch.cat([p.expand(len(grid), 5), grid], 1))
                    for p in x[:, :5].unique(dim=0)
                ]
            )
            .max(1)
            .values
        )
    return dict(
        mae=float(abs(err).mean()),
        checks=len(checks),
        flags=int((checks > 1e-5).sum()),
        worst=float(checks.max()),
    )


def recheck(x, fit):
    p = fit["parameters"]
    ref = np.array(
        [
            r.discount_factor
            * reference(
                float(r.forward_price),
                float(r.strike),
                int(r.days_to_expiry),
                p,
                sign=1 if r.option_type == "CE" else -1,
            )
            for r in x.itertuples()
        ]
    )
    e = ref - x.closing_price.values
    fit["ql_residuals"] = e.tolist()
    fit["ql_test_rmse"] = float(np.mean(e[split(x)] ** 2) ** 0.5)
    fit["max_grid_gap"] = float(abs(e - fit["residuals"]).max())
    return fit


def main():
    root = Path("experiments") / time.strftime("scaled-%Y%m%dT%H%M%SZ", time.gmtime())
    root.mkdir()
    x = chain()
    if not (
        x.log_moneyness.abs().max() <= 0.04
        and x.time_to_maturity.between(0.02, 0.06).all()
    ):
        raise ValueError("sample outside local domain")
    start = time.perf_counter()
    d = dataset()
    d.to_parquet(root / "labels.parquet")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = dict(
        device=device,
        python=platform.python_version(),
        torch=torch.__version__,
        generator_seconds=time.perf_counter() - start,
        features=FEATURES,
        grid=[K.tolist(), T.tolist()],
        bounds=[LO.tolist(), HI.tolist()],
        day="2025-12-15",
        sampling_seed=73,
        shuffle_seed=74,
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        accepted=d[d.ok].split.value_counts().to_dict(),
    )
    (root / "config.json").write_text(json.dumps(meta, indent=2))
    print(root, meta, flush=True)
    d = d[d.ok]

    def fit(mode, m=None):
        return recheck(x, calibrate(x, mode, network=m, limits=(LO, HI), refined=True))

    baseline = fit("classical")
    (root / "classical.json").write_text(json.dumps(baseline))
    print("classical", baseline["ql_test_rmse"], flush=True)
    for seed in [42, 43]:
        for count, w in [(1536, 0), (512, 0), (1536, 0.1), (1536, 1.0)]:
            name = f"s{seed}-n{count}-w{w}"
            start = time.perf_counter()
            model, hist = train(d, count, seed, w, device)
            seconds = time.perf_counter() - start
            torch.save(model.state_dict(), root / (name + ".pt"))
            result = dict(
                seed=seed,
                count=count,
                weight=w,
                validation=hist,
                training_seconds=seconds,
                **score(model, d),
                neural=fit("neural", model),
                hybrid=fit("hybrid", model),
            )
            (root / (name + ".json")).write_text(json.dumps(result))
            print(
                name,
                result["mae"],
                result["flags"],
                result["neural"]["ql_test_rmse"],
                result["hybrid"]["ql_test_rmse"],
                flush=True,
            )


if __name__ == "__main__":
    main()
