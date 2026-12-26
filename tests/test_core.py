import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from quantvol.hedging import hedge
from quantvol.heston import HestonParameters, heston, reference
from quantvol.pricing import black, bs, greeks, implied, numerical
from quantvol.simulation import monte, paths_sv


@given(st.floats(1, 1000), st.floats(1, 1000), st.floats(0, 3), st.floats(0, 2))
def test_parity(s, k, t, v):
    c = bs(s, k, t, v, -0.02, 0.01)
    p = bs(s, k, t, v, -0.02, 0.01, -1)
    assert abs(c - p - s * np.exp(-0.01 * t) + k * np.exp(0.02 * t)) < 1e-9
    assert -1e-10 <= c <= s + 1e-10


@pytest.mark.parametrize("sign,expected", [(1, 10.450583572), (-1, 5.573526022)])
def test_bs(sign, expected):
    args = (100, 100, 1, 0.2, 0.05, 0, sign)
    assert bs(*args) == pytest.approx(expected, abs=1e-9)
    for key, val in numerical(*args).items():
        assert greeks(*args)[key] == pytest.approx(val, abs=1e-6)
    for method in ["bisect", "newton", "brent", "hybrid"]:
        assert implied(
            bs(*args), 100 * np.exp(0.05), 100, 1, np.exp(-0.05), sign, method
        ) == pytest.approx(0.2, abs=1e-9)


def test_edges():
    assert black(2, 1, 0, 0.2) == black(2, 1, 1, 0) == 1
    for x in [-1, np.nan, np.inf]:
        with pytest.raises(ValueError):
            bs(x, 1, 1, 0.2)
    with pytest.raises(ValueError):
        implied(110, 100, 100, 1)
    assert heston(100, 90, 1, (0.04, 1, 0.04, 0, 0)) == pytest.approx(
        bs(100, 90, 1, 0.2)
    )


@pytest.mark.parametrize(
    "p", [HestonParameters(), HestonParameters(0.01, 1, 0.03, 0.6, -0.8)]
)
@pytest.mark.parametrize("days", [8, 365])
def test_fourier(p, days):
    for k in [95.0, 100.0, 105.0]:
        ref = reference(100.0, k, days, p)
        assert heston(
            100, k, days / 365, p, n=384, end=600 if days == 365 else 2000
        ) == pytest.approx(ref, abs=2e-5)
        assert heston(
            100,
            k,
            days / 365,
            p,
            n=512,
            end=600 if days == 365 else 2000,
            method="lewis",
        ) == pytest.approx(ref, abs=2e-5)


@pytest.mark.parametrize("method", ["plain", "control", "antithetic", "sobol"])
def test_mc(method):
    m = monte(100, 100, 1, 0.2, paths=16384, method=method)
    assert abs(m["price"] - bs(100, 100, 1, 0.2)) < 5 * m["se"]


def test_ledger():
    a = hedge("none", paths=4)
    b = hedge("bs", cost=0, paths=4)
    c = hedge("bs", paths=4)
    assert a["cost"] == 0 and c["ledger"][-1]["position"] == 0
    assert np.all(np.array(b["pnl"]) >= c["pnl"])
    assert paths_sv(100, 1)[1].min() >= 0
