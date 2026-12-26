import numpy as np
import pytest

from quantvol.calibration import calibrate
from quantvol.synthetic import HIGH, LOW
from scripts.broad import design
from scripts.broad_eval import score


def test_log_variance_design():
    x = design()
    assert x.shape == (2048, 5)
    assert np.unique(x, axis=0).shape == x.shape
    assert np.all((x >= LOW) & (x <= HIGH))
    assert (x[:, 0] > 0.025).any() and (x[:, 2] > 0.06).any()
    assert np.allclose(
        np.median(x[:, [0, 2]], axis=0), np.sqrt((HIGH * LOW)[[0, 2]]), rtol=0.01
    )


@pytest.mark.parametrize(
    "mode,limit", [("neural", 2), ("hybrid", 0), ("hybrid", 3), ("hybrid", 1.5)]
)
def test_invalid_stage_budget(mode, limit):
    with pytest.raises(ValueError, match="warm_budget"):
        calibrate(None, mode=mode, budget=3, warm_budget=limit)


def test_paired_criterion_requires_coverage_accuracy_and_convergence():
    rows = [
        dict(
            method=method,
            day=day,
            rep=0,
            seconds=t,
            rmse=e,
            success=True,
            all_stages=True,
            gap=0,
        )
        for day in ["a", "b"]
        for method, t, e in [("direct", 2, 1), ("neural42", 1, 1.04)]
    ]
    assert score(rows, ["a", "b"], 1)["passed"]
    assert not score(rows, ["a", "b", "c"], 1)["passed"]
    assert not score(rows, ["a", "b"], 2)["passed"]
    for changes in [dict(success=False), dict(seconds=4), dict(rmse=1.2)]:
        assert not score([*rows[:-1], {**rows[-1], **changes}], ["a", "b"], 1)["passed"]
