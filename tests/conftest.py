"""Keep ingestion tests out of the user's live archive tree."""

import shutil
from pathlib import Path

import pytest


@pytest.fixture
def isolated_archive(tmp_path, monkeypatch):
    src = next(Path("data/raw").glob("*20251215*.csv*"), None)
    if src is None:
        pytest.skip("requires December 15 archive")
    target = tmp_path / "data/raw"
    target.mkdir(parents=True)
    shutil.copyfile(src, target / src.name)
    monkeypatch.chdir(tmp_path)
