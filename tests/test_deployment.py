import json
from io import BytesIO
from urllib.error import HTTPError
from urllib.parse import urlsplit

import pytest
import yaml

from scripts import check_deployment


def test_release_contract(monkeypatch):
    responses = {
        "/": b'<div id="root"></div><link href="/assets/main.css"><script src="/assets/main.js"></script>',
        "/health": b'{"status":"ok"}',
        "/assets/main.css": b"body{}",
        "/assets/main.js": b"export {}",
        "/api/market/dates": b"[]",
        "/api/pricing/black-scholes": json.dumps({"price": 10.45058357218558}).encode(),
    }

    def fetch(request, timeout):
        path = urlsplit(request.full_url).path
        if path not in responses:
            raise HTTPError(request.full_url, 404, "missing", {}, None)
        return BytesIO(responses[path])

    monkeypatch.setattr(check_deployment, "urlopen", fetch)
    origin = "http://127.0.0.1:18000"
    assert check_deployment.check(origin, True)["assets"] == 2
    responses["/api/market/dates"] = b'["2025-12-15"]'
    with pytest.raises(ValueError, match="archive list"):
        check_deployment.check(origin, True)
    responses["/models/mlp.pt"] = b"unexpected"
    with pytest.raises(ValueError, match="static path"):
        check_deployment.check(origin)
    responses["/api/pricing/black-scholes"] = b'{"price":0}'
    with pytest.raises(ValueError, match="reference"):
        check_deployment.check(origin)


def test_compose_is_local_and_read_only():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    svc = yaml.safe_load((root / "docker-compose.yml").read_text())["services"]["api"]
    assert all(port.startswith("127.0.0.1:") for port in svc["ports"])
    assert all(volume.endswith(":ro") for volume in svc["volumes"])
    jobs = yaml.safe_load((root / ".github/workflows/test.yml").read_text())["jobs"]
    assert any(
        "scripts.check_deployment" in step.get("run", "")
        for step in jobs["container"]["steps"]
    )
