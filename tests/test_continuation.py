from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from quantvol import api
from quantvol.heston import heston, reference
from quantvol.market import chain, ingest
from scripts.focused import ScaledNet
from scripts.history import futures, walk

client = TestClient(api.app)


def test_empty(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert client.get("/api/market/dates").json() == []
    assert client.get("/api/diagnostics").json() == {}
    assert client.get("/api/market/sample-expiries?day=2025-12-15").status_code == 404


def test_job_failure(monkeypatch):
    f = Future()
    f.set_exception(ValueError("insufficient contracts"))
    monkeypatch.setitem(api.jobs, "failed-test", f)
    assert client.get("/api/jobs/failed-test").json() == dict(
        status="failed", detail="insufficient contracts"
    )


def test_scaled_gradient():
    m = ScaledNet("mlp").double()
    x = torch.tensor(
        [[0.009, 2, 0.01, 0.5, -0.3, 0, 0.03]], dtype=torch.float64, requires_grad=True
    )
    assert torch.autograd.gradcheck(m, (x,))


def test_boundary_quadrature():
    p = [0.003, 2.72656, 0.005, 0.62046, -0.74731]
    t = 15 / 365
    a = heston(1, 1, t, p, n=768, end=500 / np.sqrt(t))
    assert abs(a - reference(1.0, 1.0, 15, p)) < 2e-8


def test_chronology(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.history.transfer", lambda x, p: {"previous": p})
    monkeypatch.chdir(tmp_path)

    def read(day):
        return pd.DataFrame({"valuation_date": [pd.Timestamp(day)]})

    def solve(x, mode, initial=None, refined=False):
        return dict(
            parameters=[x.valuation_date.iloc[0].day],
            initial=initial,
            stages=[{"success": True}],
        )

    results = dict(walk(["2025-01-03", "2025-01-02"], read, solve))
    assert "warm" not in results["2025-01-02"]["classical"]
    assert results["2025-01-03"]["classical"]["warm"]["initial"] == [2]


def test_multiple_editions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("data/processed")
    root.mkdir(parents=True)
    for name in ["a", "b"]:
        pd.DataFrame(
            dict(valuation_date=[pd.Timestamp("2025-01-01")], data_source=[name])
        ).to_parquet(root / (name + ".parquet"))
    with pytest.raises(ValueError, match="editions"):
        chain("2025-01-01", False)


@pytest.mark.skipif(
    not list(Path("data/raw").glob("*20251215*")), reason="requires NSE archive"
)
def test_market_scope(isolated_archive):
    ingest()
    dates = client.get("/api/market/sample-expiries?day=2025-12-15").json()
    assert dates == ["2025-12-23", "2025-12-30"]
    assert (
        client.post(
            "/api/calibration/classical", json={"expiries": dates + ["2026-01-01"]}
        ).status_code
        == 422
    )
    assert len(futures(next(Path("data/raw").glob("*20251215*")))) == 3


def test_transfer_and_incomplete_hedge():
    from quantvol.heston import HestonParameters
    from scripts.history import matched, transfer

    t = 0.04
    y = heston(100, 100, t, n=768, end=500 / np.sqrt(t))
    x = pd.DataFrame(
        dict(
            time_to_maturity=[t],
            forward_price=[100],
            strike=[100],
            discount_factor=[1.0],
            option_type=["CE"],
            closing_price=[float(y)],
        )
    )
    assert transfer(x, HestonParameters())["rmse"] < 1e-10
    with pytest.raises(ValueError, match="through expiry"):
        matched(["2025-12-15"], "2025-12-23", 26000, "2025-12-30", 0.0002)


def test_isolation(tmp_path):
    from scripts.isolated import prepare

    (tmp_path / "models").mkdir()
    (tmp_path / "models/mlp.pt").write_bytes(b"test")
    fresh = prepare(tmp_path, "train")
    demo = prepare(tmp_path, "demo")
    assert not (fresh / "models").exists()
    assert (demo / "models/mlp.pt").read_bytes() == b"test"
    assert not (demo / "models/mlp.pt").samefile(tmp_path / "models/mlp.pt")
