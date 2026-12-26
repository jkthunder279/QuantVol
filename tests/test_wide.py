import hashlib

import numpy as np
import pandas as pd
import pytest
import torch

from quantvol.neural import violations
from scripts.focused import HI, LO, labels
from scripts.holdout import stage
from scripts.refine import boundary
from scripts.wide_eval import covered


def test_boundary_and_coverage():
    assert boundary((LO + HI) / 2) == []
    assert boundary(np.where(np.arange(5) % 2, LO, HI)) == list(range(5))
    x = pd.DataFrame(dict(time_to_maturity=[0.02, 0.13], log_moneyness=[-0.1, 0.1]))
    assert covered(x)
    assert not covered(x.iloc[:0])
    x.loc[0, "log_moneyness"] = -0.1001
    assert not covered(x)


def test_custom_grid_label_alignment():
    k = np.array([-0.02, 0.0, 0.04])
    block = next(labels(k, [0.08]))
    np.testing.assert_array_equal(block[:, 6], k)
    assert np.all(block[:, 7] == 0.08)
    assert np.all(np.diff(block[:, 8]) < 0)


def test_reject_holdout_corruption(tmp_path):
    pins = {"2026-01-07": hashlib.sha256(b"expected").hexdigest()}
    with pytest.raises(ValueError, match="unexpected download"):
        stage(tmp_path, pins, lambda url: b"bad")
    assert not list((tmp_path / "incoming").iterdir())
    old = tmp_path / "incoming/BhavCopy_NSE_FO_0_0_0_20260107_F_0000.csv.zip"
    old.write_bytes(b"old")
    with pytest.raises(ValueError, match="unexpected file"):
        stage(tmp_path, pins, lambda url: b"bad")
    assert old.read_bytes() == b"old"


def test_financial_probes():
    x = torch.tensor([[0.01, 2.0, 0.02, 0.2, -0.4, 0.0, 0.05]], dtype=torch.float64)
    assert violations(lambda z: z[:, 0].sqrt(), x).max() < 1e-10
    assert violations(lambda z: 0.01 / z[:, 6], x)[0, 3] > 0
    amplitude = torch.tensor(0.3, requires_grad=True)
    loss = violations(lambda z: 0.1 + amplitude * torch.exp(-1e5 * z[:, 5] ** 2), x)
    assert loss[0, 2] > 0
    loss.square().sum().backward()
    assert amplitude.grad > 0
