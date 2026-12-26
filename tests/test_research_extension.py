import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from quantvol.calibration import neural_objective, split
from quantvol.pricing import black
from quantvol.risk import futures_ledger
from scripts.focused import ScaledNet
from scripts.history import coverage, matched
from scripts.import_daily import ingest_folder
from scripts.recovery import eligible, synthetic_chain


def test_gap():
    available = ["2025-12-15", "2025-12-17"]
    info = coverage(available, *available)
    assert info["missing"] == ["2025-12-16"]
    with pytest.raises(ValueError, match="calendar"):
        matched(available, available[-1], 26000, "2025-12-30", 0)
    assert "2025-12-25" not in coverage([], "2025-12-24", "2025-12-26")["expected"]


def test_reconcile():
    marks = pd.DataFrame(
        dict(
            date=pd.to_datetime(["2025-01-03", "2025-01-06", "2025-01-07"]),
            expiry="2025-01-07",
            future_expiry="2025-01-30",
            spot=[100, 102, 104],
            future=[101.0, 103.0, 105.0],
            vol=0.22,
            lot_size=25,
            future_lot=50,
        )
    )
    z = futures_ledger(marks, 100, 3, 0.04, cost=0.0002)
    np.testing.assert_allclose(
        z.opening + z.funding + z.variation - z.payoff - z.fee, z.cash
    )
    assert z.opening[0] == 75 and z.payoff[2] == 100 and z.future_lots[2] == 0
    assert z.funding[1] == pytest.approx(z.cash[0] * np.expm1(0.04 * 3 / 365))
    assert z.variation[1] == pytest.approx(z.future_lots[0] * 50 * 2)
    assert z.fee[2] > 0
    with pytest.raises(ValueError):
        futures_ledger(marks.assign(spot=np.inf), 100, 3, 0.04)
    with pytest.raises(ValueError):
        futures_ledger(marks, 100, 3, 0.04, frequency=0)


def test_synthetic():
    x = synthetic_chain([0.01, 2, 0.02, 0.3, -0.5], [9, 19])
    assert eligible(x) and split(x).sum() == 12
    assert not eligible(x.assign(time_to_maturity=0.01))
    assert not eligible(x.assign(log_moneyness=0.08))
    ce = x.iloc[::2]
    pe = x.iloc[1::2]
    np.testing.assert_allclose(
        ce.closing_price.values - pe.closing_price.values,
        100 - ce.strike.values,
        atol=1e-12,
    )


def test_fp64_price_and_jacobian():
    torch.manual_seed(20)
    net = ScaledNet("mlp").double()
    p = np.array([0.01, 2, 0.015, 0.3, -0.6])
    f = np.array([101.0, 103.0])
    k = np.array([99.0, 104.0])
    d = 0.99
    t = np.array([0.02, 0.05])
    m = np.log(k / f)
    c = torch.tensor(np.column_stack([m, t, d * f, [0, d * (f[1] - k[1])]]))
    y = torch.tensor([1.0, 2.0], dtype=torch.float64)
    z, j = neural_objective(net, p, c, y)

    def prices(p):
        iv = (
            net(torch.tensor(np.column_stack([np.tile(p, (2, 1)), m, t])))
            .detach()
            .numpy()
        )
        return black(f, k, t, iv, d, np.array([1, -1])) - y.numpy()

    np.testing.assert_allclose(z, prices(p), atol=1e-11)
    fd = np.column_stack(
        [(prices(p + h) - prices(p - h)) / 2e-6 for h in 1e-6 * np.eye(5)]
    )
    np.testing.assert_allclose(j, fd, rtol=2e-5, atol=2e-8)


def test_reject_outer(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with zipfile.ZipFile("bad.csv.zip", "w") as z:
        z.writestr("inner.zip", "invalid")
    with pytest.raises(ValueError, match="CSV"):
        ingest_folder(tmp_path)
    assert not list(Path("data/raw").iterdir())


def test_private_import(tmp_path, monkeypatch):
    path = next(Path("data/raw").glob("*20251215*.csv.zip"), None)
    if not path:
        pytest.skip("requires supplied archive")
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    shutil.copyfile(path, incoming / path.name)
    monkeypatch.chdir(tmp_path)
    first = ingest_folder(incoming)
    assert list(first) == ["2025-12-15"]
    assert ingest_folder(incoming) == first
    with zipfile.ZipFile(incoming / path.name) as z:
        (incoming / "edition.csv").write_bytes(z.read(z.namelist()[0]))
    with pytest.raises(ValueError, match="conflicting"):
        ingest_folder(incoming)
    assert len(list(Path("data/processed").iterdir())) == 1


def test_special_sessions():
    expected = coverage([], "2025-01-01", "2025-12-31")["expected"]
    assert len(expected) == 249
    assert {"2025-02-01", "2025-10-21"} <= set(expected)
    assert "2025-08-27" not in expected


def test_cached_prices():
    from quantvol.calibration import heston, prepared_slice

    k = np.array([102.0, 98.0, 102.0, 100.0])
    sign = np.array([-1, 1, 1, -1])
    t = 12 / 365
    prices = prepared_slice(100.0, k, t, 0.99, sign)
    for p in ([0.012, 2, 0.025, 0.35, -0.5], [0.03, 1, 0.02, 0.2, -0.7]):
        ref = heston(100.0, k, t, p, 0.99, sign, n=768, end=500 / np.sqrt(t))
        np.testing.assert_allclose(prices(p), ref, atol=1e-10, rtol=0)


def test_monthly_selection():
    from scripts.monthly_hedges import select_contract

    x = pd.DataFrame(
        dict(
            option_type=["CE"] * 4,
            quality_flags=[""] * 4,
            strike=[100, 101, 99, 100],
            spot_price=[100] * 4,
            expiry_date=pd.to_datetime(
                ["2025-01-08", "2025-01-09", "2025-01-09", "2025-01-15"]
            ),
        )
    )
    f = pd.DataFrame(
        dict(
            date=["2025-01-01"] * 3,
            volume=[3, 0, 1],
            future_expiry=["2025-01-08", "2025-01-10", "2025-01-30"],
        )
    )
    assert select_contract(x, f, "2025-01-01") == ("2025-01-09", 99, "2025-01-30")
