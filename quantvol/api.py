"""Local research API. No trading or order routing."""

import json
import logging
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .calibration import calibrate
from .hedging import hedge
from .heston import HestonParameters, heston
from .market import archive_index, chain
from .pricing import batch_iv, black, bs, greeks, implied, numerical
from .simulation import gbm, monte, paths_sv
from .surface import surfaces

app = FastAPI(title="QuantVol", version="0.1")
pool = ThreadPoolExecutor(2)
jobs: dict[str, Future] = {}


@app.middleware("http")
async def log(req: Request, call_next):
    start = time.perf_counter()
    res = await call_next(req)
    logging.getLogger("uvicorn.error").info(
        json.dumps(
            dict(
                path=req.url.path,
                status=res.status_code,
                seconds=time.perf_counter() - start,
            )
        )
    )
    return res


@app.exception_handler(ValueError)
async def invalid(req, exc):
    return JSONResponse({"detail": str(exc)}, 422)


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    s: float = Field(100, gt=0, le=1e7)
    k: float = Field(100, gt=0, le=1e7)
    t: float = Field(1, gt=0.0001, le=10)
    v: float = Field(0.2, gt=0, le=4)
    r: float = Field(0.05, ge=-0.5, le=0.5)
    q: float = Field(0, ge=-0.5, le=0.5)
    sign: Literal[1, -1] = 1
    price: float = Field(10, ge=0)
    v0: float = Field(0.04, gt=0, le=1)
    kappa: float = Field(2, ge=0.5, le=10)
    theta: float = Field(0.04, gt=0, le=1)
    xi: float = Field(0.3, ge=0.01, le=2)
    rho: float = Field(-0.7, gt=-1, lt=1)
    paths: int = Field(128, ge=32, le=5000)
    steps: int = Field(20, ge=2, le=128)
    seed: int = Field(42, ge=0)
    cost: float = Field(0.0002, ge=0, le=0.1)
    frequency: int = Field(1, ge=1)
    strategy: Literal["none", "bs", "heston", "neural"] = "bs"
    kind: Literal["mlp", "residual", "constrained"] = "mlp"

    @property
    def p(self):
        return HestonParameters(self.v0, self.kappa, self.theta, self.xi, self.rho)

    @property
    def args(self) -> tuple[float, float, float, float, float, float, int]:
        return self.s, self.k, self.t, self.v, self.r, self.q, self.sign

    @property
    def f(self):
        return self.s * np.exp((self.r - self.q) * self.t)

    @property
    def d(self):
        return np.exp(-self.r * self.t)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/market/dates")
def dates():
    return sorted(archive_index())


def sample(day):
    if day not in dates():
        raise HTTPException(404, "Import this NSE date first")
    return chain(day)


@app.get("/api/market/option-chain")
def market(day: str = "2025-12-15"):
    if day not in dates():
        raise HTTPException(404, "Date unavailable")
    return json.loads(chain(day, False).to_json(orient="records", date_format="iso"))


@app.get("/api/market/sample-expiries")
def sample_expiries(day: str):
    return sorted(sample(day).expiry_date.dt.strftime("%Y-%m-%d").unique())


@app.get("/api/diagnostics")
def dashboard_diagnostics():
    reports = {
        name: json.loads(path.read_text())
        for name in ("diagnostics", "stress")
        if (path := Path("reports", name + ".json")).exists()
    }
    for path in sorted(
        Path("experiments").glob("challenge-*/summary.json"), reverse=True
    ):
        try:
            record = json.loads(path.read_text())
            config = json.loads(
                (path.parents[1] / Path(record["run"]).name / "config.json").read_text()
            )
            rows = []
            for name, runs in record["runs"].items():
                times = [1000 * r["seconds"] for r in runs]
                rows.append(
                    [
                        name,
                        runs[0]["ql_test_rmse"],
                        float(np.median(times)),
                        float(np.percentile(times, 95)),
                        len(runs),
                    ]
                )
            reports["challenge"] = {
                "id": path.parent.name,
                "day": config["day"],
                "rows": rows,
            }
            break
        except (ValueError, KeyError, OSError, IndexError, TypeError):
            continue
    for device_path in sorted(
        Path("experiments").glob("directml-*/summary.json"), reverse=True
    ):
        try:
            device = json.loads(device_path.read_text())
            rows = [
                [
                    r["size"],
                    r["provider"],
                    r["median_ms"],
                    r["p95_ms"],
                    r["max_iv_difference"] * 1e6,
                ]
                for r in device["rows"]
                if r["provider"] in r["ops"]
            ]
            if rows:
                reports["devices"] = {"id": device_path.parent.name, "rows": rows}
                break
        except (ValueError, KeyError, OSError, TypeError):
            continue
    from .local import available

    local = available()
    if local is not None:
        reports["local"] = local.name
    for category, pattern in [
        ("annual", "annual-*/summary.json"),
        ("gpu", "devices-*.json"),
        ("hedge", "history-*/stress.csv"),
    ]:
        for src in sorted(Path("experiments").glob(pattern), reverse=True):
            try:
                if category == "hedge":
                    import pandas as pd

                    config = json.loads((src.parent / "manifest.json").read_text())
                    if config.get("hedge"):
                        reports["hedge"] = dict(
                            id=src.parent.name,
                            start=config["start"],
                            contract=config["hedge"],
                            rows=pd.read_csv(src).to_dict(orient="records"),
                        )
                        break
                else:
                    data = json.loads(src.read_text())
                    if category == "gpu" and not data.get("gpu"):
                        continue
                    reports[category] = data
                    break
            except (ValueError, KeyError, OSError, TypeError):
                continue
    return reports


@app.get("/api/models")
def models():
    return {
        p.stem: json.loads(p.read_text())
        for p in Path("models").glob("*.json")
        if p.with_suffix(".pt").exists()
    }


@app.get("/api/experiments")
def experiments():
    path = Path("reports/latest.json")
    return json.loads(path.read_text()) if path.exists() else {}


@app.get("/api/benchmarks")
def bench():
    return experiments().get("results", {}).get("E14", {}).get("result", {})


@lru_cache(6)
def model(kind, stamp):
    from .neural import load

    return load(kind)


@app.post("/api/pricing/black-scholes")
def vanilla(a: Input):
    value = float(bs(*a.args))
    intrinsic = max(a.sign * (a.s - a.k), 0)
    return dict(
        price=value,
        intrinsic=intrinsic,
        time_value=value - intrinsic,
        forward=a.f,
        discount=a.d,
    )


@app.post("/api/pricing/heston")
def sv(a: Input):
    return dict(price=float(heston(a.f, a.k, a.t, a.p, a.d, a.sign)), feller=a.p.feller)


@app.post("/api/pricing/neural")
def neural(a: Input):
    from .neural import predict
    from .synthetic import HIGH, LOW

    path = Path(f"models/{a.kind}.pt")
    if not path.exists():
        raise HTTPException(503, "Checkpoint unavailable")
    m = np.log(a.k / a.f)
    if not (
        np.all(LOW <= a.p)
        and np.all(HIGH >= a.p)
        and abs(m) <= 0.2
        and 0.02 <= a.t <= 2
    ):
        return {**sv(a), "source": "Fourier fallback"}
    v = float(predict(model(a.kind, path.stat().st_mtime), a.p, m, a.t))
    return dict(price=float(black(a.f, a.k, a.t, v, a.d, a.sign)), iv=v, source=a.kind)


@app.post("/api/greeks")
def risk(a: Input):
    return dict(analytic=greeks(*a.args), numerical=numerical(*a.args))


@app.post("/api/implied-volatility")
def invert(a: Input):
    return dict(iv=implied(a.price, a.f, a.k, a.t, a.d, a.sign))


@app.post("/api/pricing/monte-carlo")
def mc(a: Input):
    return monte(*a.args, paths=a.paths, seed=a.seed)


@app.post("/api/lab")
def lab(a: Input):
    grid = np.linspace(0.75 * a.s, 1.25 * a.s, 61)
    args = (grid, *a.args[1:])
    strikes = a.f * np.exp(np.linspace(-0.15, 0.15, 41))
    z = heston(a.f, strikes, a.t, a.p, a.d)
    v = batch_iv(z, a.f, strikes, a.t, a.d)
    return dict(
        bs=vanilla(a),
        heston=sv(a),
        neural=neural(a) if Path(f"models/{a.kind}.pt").exists() else None,
        risk=risk(a),
        grid=grid.tolist(),
        prices=bs(*args).tolist(),
        payoff=np.maximum(a.sign * (grid - a.k), 0).tolist(),
        sens={k: v.tolist() for k, v in greeks(*args).items()},
        strikes=strikes.tolist(),
        smile=[float(i) if np.isfinite(i) else None for i in v],
    )


@app.post("/api/paths")
def simulate(a: Input):
    w, g = gbm(a.s, a.t, a.v, a.r, a.q, a.paths, a.steps, a.seed)
    s, v = paths_sv(a.s, a.t, a.p, a.r, a.q, a.paths, a.steps, a.seed)
    return dict(
        series={
            k: m[:, :10].T.tolist()
            for k, m in dict(Brownian=w, GBM=g, Heston=s, Variance=v).items()
        },
        terminal=s[-1].tolist(),
        estimate=mc(a),
    )


@app.get("/api/volatility/surface")
@app.get("/api/volatility/smile")
def surface(day: str = "2025-12-15"):
    x = sample(day)
    return surfaces(x, calibrate(x)["parameters"])


class Fit(BaseModel):
    day: str = "2025-12-15"
    objective: Literal["price", "vega", "iv", "huber", "spread"] = "price"
    optimizer: Literal["ls", "lm", "multi", "lbfgs", "de"] = "ls"
    kind: Literal["mlp", "residual", "constrained"] = "mlp"
    expiries: list[str] = []
    local_seed: Literal[42, 43] | None = None
    autodiff: bool = False


@app.post("/api/calibration/{mode}")
def fit(
    mode: Literal["classical", "neural", "hybrid"], a: Fit, background: bool = False
):
    x = sample(a.day)
    if a.expiries:
        labels = x.expiry_date.dt.strftime("%Y-%m-%d")
        if set(a.expiries) - set(labels):
            raise HTTPException(422, "Expiry outside the calibration sample")
        x = x[labels.isin(a.expiries)]
    kwargs: dict[str, Any] = {}
    checkpoint: str = a.kind
    if a.autodiff and (a.optimizer != "ls" or a.objective != "price"):
        raise HTTPException(422, "FP64 gradients require least squares and price loss")
    if a.local_seed is not None:
        from .local import local_fit

        run, net, bounds = local_fit(x, a.local_seed)
        kwargs.update(network=net, limits=bounds)
        checkpoint = f"{run} seed {a.local_seed}"
    elif mode != "classical" and not Path(f"models/{a.kind}.pt").exists():
        raise HTTPException(503, "Model unavailable")

    def work():
        result = calibrate(
            x,
            mode,
            a.objective,
            a.optimizer,
            kind=a.kind,
            refined=True,
            autodiff=a.autodiff and mode != "classical",
            cache_phases=True,
            **kwargs,
        )
        return dict(result, checkpoint=checkpoint)

    if not background:
        return work()
    key = uuid.uuid4().hex
    jobs[key] = pool.submit(work)
    return dict(job=key)


@app.get("/api/jobs/{key}")
def status(key: str):
    if key not in jobs:
        raise HTTPException(404, "Unknown job")
    f = jobs[key]
    if not f.done():
        return dict(status="running" if f.running() else "queued")
    if f.exception():
        return dict(status="failed", detail=str(f.exception()))
    return dict(status="complete", result=f.result())


@app.post("/api/hedging/simulate")
def simulate_hedge(a: Input):
    if a.sign < 0 or a.paths * a.steps > 32000:
        raise ValueError("Short calls only, maximum 32000 path steps")
    if a.strategy == "neural" and not Path("models/mlp.pt").exists():
        raise HTTPException(503, "Model unavailable")
    return hedge(
        a.strategy,
        a.paths,
        a.steps,
        a.s,
        a.k,
        a.t,
        a.r,
        a.q,
        a.v,
        a.cost,
        frequency=a.frequency,
        seed=a.seed,
        p=a.p,
    )
