"""Stage and verify the six pinned NSE holdout editions in a separate workspace."""

import hashlib
import json
import time
import urllib.request
from contextlib import chdir
from pathlib import Path

from scripts.import_daily import checksum, ingest_folder


def stage(root, pins, fetch):
    incoming = root / "incoming"
    incoming.mkdir(parents=True, exist_ok=True)
    provenance = {}
    for day, expected in sorted(pins.items()):
        name = f"BhavCopy_NSE_FO_0_0_0_{day.replace('-', '')}_F_0000.csv.zip"
        url = "https://archives.nseindia.com/content/fo/" + name
        path = incoming / name
        if not path.exists():
            payload = fetch(url)
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError(f"unexpected download for {day}")
            with path.open("xb") as f:
                f.write(payload)
        if checksum(path) != expected:
            raise ValueError(f"unexpected file for {day}")
        provenance[day] = dict(origin="NSE direct", url=url, sha256=expected)
    with chdir(root):
        return ingest_folder(Path("incoming"), provenance)


def download(url):
    time.sleep(1)
    with urllib.request.urlopen(url, timeout=45) as response:
        return response.read()


if __name__ == "__main__":
    pins = json.loads(Path("configs/holdout26.json").read_text())
    print(stage(Path("experiments/holdout26"), pins, download))
