"""Validate each monthly group from the pinned mirror before importing."""

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

from scripts.archive_bank import WINDOW, verify
from scripts.import_daily import ingest_folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", type=int, default=0)
    timeout = time.monotonic() + parser.parse_args().wait
    root = Path("experiments/bank2025")
    tree = json.loads((root / "tree.json").read_text())
    for month in range(1, 13):
        prefix = f"data/2025/{month:02d}/BhavCopy_NSE_FO_0_0_0_"
        entries = {
            e["path"][len(prefix) : len(prefix) + 8]: e
            for e in tree["tree"]
            if e["path"].startswith(prefix) and e["path"].endswith("_F_0000.csv.zip")
        }
        if not entries:
            raise ValueError(f"No files for {month}")
        while not all((root / (day + ".json")).exists() for day in entries):
            if time.monotonic() > timeout:
                raise ValueError(f"Month {month} incomplete")
            time.sleep(5)
        provenance = {}
        with tempfile.TemporaryDirectory(dir=root) as folder:
            for day, entry in entries.items():
                src = (
                    root
                    / ("window" if day in WINDOW else "other")
                    / Path(entry["path"]).name
                )
                meta = json.loads((root / (day + ".json")).read_text())
                if (
                    meta["commit"] != tree["commit"]
                    or verify(src.read_bytes(), entry) != meta["sha256"]
                ):
                    raise ValueError("manifest mismatch")
                meta["origin"] = "NSE via public GitHub mirror"
                provenance[f"{day[:4]}-{day[4:6]}-{day[6:]}"] = meta
                shutil.copyfile(src, Path(folder) / src.name)
            dates = ingest_folder(Path(folder), provenance)
            print(month, len(entries), len(dates), flush=True)


if __name__ == "__main__":
    main()
