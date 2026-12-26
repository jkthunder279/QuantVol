"""Download original UDiFF ZIPs from a pinned public mirror. No repository code is run."""

import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

REPO = "SantoshSrinivas79/NSE-FNO-Data-bank"
CONTROL = "be2395531f508378c122b52126ea084bd4057fe8b07a782961d0a8ca0e6090a3"
WINDOW = [
    "20251215",
    "20251216",
    "20251217",
    "20251218",
    "20251219",
    "20251222",
    "20251223",
]


def get(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=35) as r:
                return r.read(8000001)
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == 2:
                raise
        except OSError:
            if attempt == 2:
                raise
        time.sleep(2 ** (attempt + 1))


def verify(content, entry):
    if len(content) != entry["size"] or len(content) > 8000000:
        raise ValueError("unexpected archive size")
    git_id = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    if git_id != entry["sha"]:
        raise ValueError("Git blob mismatch")
    with zipfile.ZipFile(BytesIO(content)) as z:
        if len(z.filelist) != 1 or z.filelist[0].file_size > 400000000 or z.testzip():
            raise ValueError("invalid ZIP")
    return hashlib.sha256(content).hexdigest()


def fetch(root, year=False):
    root.mkdir(parents=True, exist_ok=True)
    index = root / "tree.json"
    if not index.exists():
        commit = json.loads(get(f"https://api.github.com/repos/{REPO}/commits/0e793a9aa7c0c6e0925cebfa90305ec9729ad11d"))
        tree_id = commit["commit"]["tree"]["sha"]
        tree = json.loads(
            get(f"https://api.github.com/repos/{REPO}/git/trees/{tree_id}?recursive=1")
        )
        if tree["truncated"] or not re.fullmatch("[a-f0-9]{40}", tree["sha"]):
            raise ValueError("incomplete tree")
        if tree["sha"] != commit["commit"]["tree"]["sha"]:
            raise ValueError("repository changed during indexing")
        tree["commit"] = commit["sha"]
        with index.open("x") as f:
            json.dump(tree, f)
    tree = json.loads(index.read_text())
    commit = tree["commit"]
    if not re.fullmatch("[a-f0-9]{40}", commit):
        raise ValueError("invalid commit")
    days = {}
    for entry in tree["tree"]:
        match = re.fullmatch(
            r"data/2025/\d{2}/BhavCopy_NSE_FO_0_0_0_(2025\d{4})_F_0000.csv.zip",
            entry["path"],
        )
        if match:
            days[match[1]] = entry
    print(commit, len(days), flush=True)
    for day in WINDOW + (sorted(set(days) - set(WINDOW)) if year else []):
        entry = days[day]
        dest = (
            root / ("window" if day in WINDOW else "other") / Path(entry["path"]).name
        )
        dest.parent.mkdir(exist_ok=True)
        url = f"https://raw.githubusercontent.com/{REPO}/{commit}/{entry['path']}"
        if dest.exists():
            content = dest.read_bytes()
        else:
            time.sleep(0.65)
            content = get(url)
        digest = verify(content, entry)
        if day == "20251215" and digest != CONTROL:
            raise ValueError("control mismatch")
        if not dest.exists():
            with dest.open("xb") as f:
                f.write(content)
        meta = root / (day + ".json")
        if not meta.exists():
            with meta.open("x") as f:
                json.dump(
                    dict(
                        url=url,
                        commit=commit,
                        git_blob=entry["sha"],
                        sha256=digest,
                        day=day,
                    ),
                    f,
                )
        print(day, digest[:10], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", action="store_true")
    fetch(Path("experiments/bank2025"), parser.parse_args().year)
