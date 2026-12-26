import json
from pathlib import Path

import pytest

from scripts.verify_results import verify


def test_published_repeat():
    data = json.loads(
        (Path(__file__).resolve().parents[1] / "docs/broad_results.json").read_text()
    )
    run = data["runs"]["evalshort-20261224T103703Z"]
    _, wins, passed = verify(run, True)
    assert passed and wins == 3
    run["trials"][0]["seconds"] = -1
    with pytest.raises(ValueError, match="Invalid timing"):
        verify(run, True)


def test_duplicate_trial_rejected():
    data = json.loads(
        (Path(__file__).resolve().parents[1] / "docs/broad_results.json").read_text()
    )
    run = data["runs"]["eval24-20261224T042303Z"]
    assert not verify(run, False)[2]
    run["trials"].append(run["trials"][0])
    with pytest.raises(ValueError, match="duplicate trial"):
        verify(run, False)
