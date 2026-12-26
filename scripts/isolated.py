"""Run legacy write-producing commands under a private, disposable working directory."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def prepare(root, action):
    base = root / "experiments"
    base.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=action + "-", dir=base))
    for src in ("data/raw", "configs"):
        if (root / src).exists():
            shutil.copytree(root / src, work / src)
    if action in ("demo", "experiments") and (root / "models").exists():
        shutil.copytree(root / "models", work / "models")
    return work


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["demo", "train", "experiments", "reproduce"])
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    work = prepare(root, options.action)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(root), *filter(None, [env.get("PYTHONPATH")])]
    )
    command = (
        ["scripts.reproduce"]
        if options.action == "reproduce"
        else ["quantvol", options.action, *options.args]
    )
    print(work, flush=True)
    subprocess.run([sys.executable, "-m", *command], cwd=work, env=env, check=True)


if __name__ == "__main__":
    main()
