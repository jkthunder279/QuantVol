"""Run from repository root with python -m scripts.reproduce."""

import shutil
from pathlib import Path

import yaml

from quantvol.market import chain, ingest
from quantvol.neural import train
from quantvol.research import run

if __name__ == "__main__":
    cfg = yaml.safe_load(Path("configs/research.yaml").read_text())
    ingest()
    if len(chain(cfg["day"])) < 20:
        raise ValueError("Missing NSE sample")
    args = {k: cfg[k] for k in ("epochs", "seed", "weight")}
    train("mlp", "smoke", **args)
    for ext in ["pt", "json"]:
        shutil.copyfile(f"models/mlp.{ext}", f"models/smoke.{ext}")
    for name in cfg["models"]:
        train(name, cfg["size"], **args)
    print(run())
