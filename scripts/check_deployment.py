"""Smoke-test a local deployment with the Python standard library."""

import argparse
import json
import math
import re
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def check(origin, empty=False):
    origin = origin.rstrip("/")
    parts = urlsplit(origin)
    if (
        parts.scheme != "http"
        or parts.hostname not in ("127.0.0.1", "localhost")
        or parts.path
        or parts.query
        or parts.fragment
    ):
        raise ValueError("Expected a local HTTP origin")

    def read(path, body=None):
        request = Request(
            origin + path, data=body, headers={"Content-Type": "application/json"}
        )
        with urlopen(request, timeout=20) as response:
            return response.read()

    if json.loads(read("/health")) != {"status": "ok"}:
        raise ValueError("Unexpected health response")
    index = read("/").decode()
    assets = re.findall(r'"/assets/([a-zA-Z0-9_.-]+)"', index)
    if 'id="root"' not in index or not all(
        any(a.endswith(ext) for a in assets) for ext in (".js", ".css")
    ):
        raise ValueError("Incomplete Vite entry page")
    for asset in assets:
        if not read("/assets/" + asset):
            raise ValueError("Empty dashboard asset")
    days = json.loads(read("/api/market/dates"))
    if not isinstance(days, list) or (empty and days):
        raise ValueError("Unexpected archive list")
    price = json.loads(read("/api/pricing/black-scholes", b"{}"))["price"]
    if not math.isclose(price, 10.450583572185565, abs_tol=1e-9, rel_tol=0):
        raise ValueError("Unexpected reference call price")
    for path in [
        "/data/raw/",
        "/models/mlp.pt",
        "/frontend/src.tsx",
        "/assets/../index.html",
    ]:
        try:
            read(path)
        except HTTPError as error:
            if error.code == 404:
                continue
            raise
        raise ValueError("Unexpected static path: " + path)
    return {"assets": len(assets), "dates": len(days), "price": price}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("origin")
    parser.add_argument("--empty", action="store_true")
    args = parser.parse_args()
    print(check(args.origin, args.empty))
