from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantvol.market import chain, ingest
from quantvol.pricing import black
from quantvol.synthetic import generate


@pytest.mark.skipif(
    not list(Path("data/raw").glob("*20251215*")), reason="local NSE archive"
)
def test_nse(isolated_archive):
    ingest()
    x = chain()
    assert len(x) == 100
    a = x[(x.strike == 26000) & (x.option_type == "CE")].iloc[0]
    assert a.closing_price == 180.45 and a.spot_price == 26027.30
    assert a.forward_price == pytest.approx(26071.7865, abs=0.0001)
    assert a.implied_volatility == pytest.approx(0.0922756, abs=1e-7)
    assert black(
        a.forward_price, 26000, 8 / 365, 0.2, a.discount_factor
    ) == pytest.approx(344.3457, abs=0.0001)
    assert x.bid.isna().all()


def test_splits(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = pd.read_parquet(generate())
    assert df.groupby("surface_id").split.nunique().max() == 1
    assert len(df.split.unique()) == 4


def test_model():
    from quantvol.neural import Net, torch, violations

    m = Net("mlp")
    x = torch.tensor([[0.04, 2, 0.04, 0.3, -0.7, 0, 1]], requires_grad=True)
    assert m(x).shape == (1,)
    (m(x) + violations(m, x).sum()).backward()
    assert np.isfinite(x.grad.numpy()).all()
