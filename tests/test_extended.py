import numpy as np
import pandas as pd
import pytest

from quantvol.bench import native
from quantvol.heston import HestonParameters, heston, nodes
from quantvol.pricing import greeks
from quantvol.risk import autodiff, exposures, futures_ledger


def test_futures():
    dates = pd.date_range("2025-01-01", periods=2)
    x = pd.DataFrame(
        dict(
            date=dates,
            expiry=dates[-1],
            future_expiry=dates[-1],
            spot=[100.0, 102.0],
            future=[100.0, 102.0],
            vol=0.2,
            lot_size=50,
            future_lot=25,
        )
    )
    a = futures_ledger(x, 100, 1, 0)
    assert a.cash.iloc[-1] == pytest.approx(50 + 50 * a.future_lots.iloc[0] - 100)
    assert a.future_lots.iloc[-1] == 0
    with pytest.raises(ValueError):
        futures_ledger(x.assign(future_expiry=dates[0]), 100, 1, 0)


def test_exposure():
    x = pd.DataFrame(
        [[100, 100, 1, 0.2, 0, 0, 1, 2, 50]],
        columns="spot strike years vol rate yield sign lots lot_size".split(),
    )
    assert exposures(x).delta.iloc[0] == pytest.approx(
        100 * greeks(100, 100, 1, 0.2)["delta"]
    )


@pytest.mark.parametrize("sign", [1, -1])
def test_auto(sign):
    args = (110, 100, 0.7, 0.23, 0.04, 0.02, sign)
    assert autodiff(*args) == pytest.approx(greeks(*args), abs=1e-10)


def test_native():
    try:
        lib = native()
    except ImportError:
        pytest.skip("optional native build")
    p = HestonParameters()
    k = np.arange(75, 130, 2)
    for n in [1, 4]:
        assert np.allclose(
            lib.fourier(100, k, 1, p, *nodes(192, 120), n),
            heston(100, k, 1, p),
            atol=1e-9,
            rtol=0,
        )
    y = lib.black(100, 100, 1, 0.2, 1)
    assert lib.iv(y, 100, 100, 1, 1) == pytest.approx(0.2)
    assert lib.mc(100, 100, 1, 0.2, 100000, 42) == pytest.approx(y, abs=0.2)
    assert lib.greeks(100, 100, 1, 0.2, 0) == pytest.approx(
        list(greeks(100, 100, 1, 0.2).values())[:5]
    )
