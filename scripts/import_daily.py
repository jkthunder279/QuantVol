"""Validate permitted NSE daily files in a staging folder before append-only import."""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

from quantvol.market import process


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(path):
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            if len(z.filelist) != 1 or not z.filelist[0].filename.lower().endswith(
                ".csv"
            ):
                raise ValueError("expected exactly one CSV member")
    frame = process(path)
    dates = frame.valuation_date
    if dates.isna().any() or dates.nunique() != 1:
        raise ValueError("expected one trading date")
    day = dates.iloc[0]
    match = re.fullmatch(
        r"BhavCopy_NSE_FO_0_0_0_(\d{8})_F_\d{4}\.csv(?:\.zip)?", path.name, re.I
    )
    if match and day.strftime("%Y%m%d") != match[1]:
        raise ValueError("filename date differs from trading date")
    if not (frame.quality_flags == "").any():
        raise ValueError("no usable option observations")
    return day.date().isoformat(), frame


def ingest_folder(source, provenance=None):
    raw = Path("data/raw")
    processed = Path("data/processed")
    manifests = Path("data/manifests")
    for folder in (raw, processed, manifests):
        folder.mkdir(parents=True, exist_ok=True)
    by_date = {}
    for p in processed.glob("*.parquet"):
        for d in (
            pd.read_parquet(p, columns=["valuation_date"])
            .valuation_date.dt.strftime("%Y-%m-%d")
            .unique()
        ):
            if d in by_date:
                raise ValueError(f"conflicting existing editions for {d}")
            by_date[d] = p.stem
    files = sorted(
        f
        for f in source.iterdir()
        if f.is_file() and f.name.lower().endswith((".csv", ".csv.zip"))
    )
    if not files:
        raise ValueError("No CSV or .csv.zip files")
    with tempfile.TemporaryDirectory(dir="data") as tmp:
        stage = Path(tmp)
        pending = []
        for file in files:
            key = checksum(file)
            if key in by_date.values():
                continue
            staged = stage / file.name
            shutil.copyfile(file, staged)
            if checksum(staged) != key:
                raise ValueError("source changed during copy")
            day, x = validate(staged)
            if day in by_date:
                raise ValueError(f"conflicting editions for {day}")
            by_date[day] = key
            manifest = dict(
                file=file.name,
                sha256=key,
                day=day,
                origin="manual import",
                flags=x.quality_flags.value_counts().to_dict(),
            )
            if provenance is not None:
                record = provenance[day]
                if record["sha256"] != key:
                    raise ValueError("source hash mismatch")
                manifest.update(url=record["url"], origin=record["origin"])
                if "commit" in record:
                    manifest["commit"] = record["commit"]
            (stage / (key + ".json")).write_text(json.dumps(manifest, indent=2))
            x.to_parquet(stage / (key + ".parquet"), index=False)
            target = raw / file.name
            if target.exists() and checksum(target) != key:
                raise FileExistsError(target)
            if not target.exists():
                pending.append((staged, target))
            for folder, ext in [(manifests, ".json"), (processed, ".parquet")]:
                dest = folder / (key + ext)
                if dest.exists():
                    raise FileExistsError(dest)
                pending.append((stage / dest.name, dest))
        for src, dest in pending:
            with src.open("rb") as f, dest.open("xb") as out:
                shutil.copyfileobj(f, out)
    return by_date


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(ingest_folder(parser.parse_args().folder), indent=2))
