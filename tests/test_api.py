from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from quantvol.api import app

client = TestClient(app)


@pytest.mark.parametrize(
    "route",
    [
        "lab",
        "paths",
        "pricing/black-scholes",
        "pricing/monte-carlo",
        "pricing/heston",
        "greeks",
        "implied-volatility",
        "hedging/simulate",
    ],
)
def test_post(route):
    r = client.post("/api/" + route, json={})
    assert r.status_code == 200, r.text


def test_invalid():
    assert client.post("/api/lab", json={"s": -1}).status_code == 422
    assert client.get("/health").json()["status"] == "ok"


def test_data():
    if "2025-12-15" in client.get("/api/market/dates").json():
        for route in [
            "market/option-chain",
            "volatility/surface",
            "benchmarks",
            "experiments",
            "models",
        ]:
            assert client.get("/api/" + route).status_code == 200
        assert client.post("/api/calibration/classical", json={}).status_code == 200
    if Path("models/mlp.pt").exists():
        assert client.post("/api/pricing/neural", json={}).json()["iv"] > 0
