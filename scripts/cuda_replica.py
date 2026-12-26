"""Independent CUDA training replica on the fixed local labels. No promotion."""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from quantvol.calibration import calibrate
from quantvol.market import chain
from scripts.focused import HI, LO, recheck, score, train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this replica")
    d = pd.read_parquet(root / "labels.parquet")
    d = d[d.ok]
    dest = Path("experiments") / time.strftime(
        "cuda-replica-%Y%m%dT%H%M%SZ", time.gmtime()
    )
    dest.mkdir()
    torch.cuda.synchronize()
    start = time.perf_counter()
    m, h = train(d, 1536, 42, 0, "cuda")
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    torch.save(m.state_dict(), dest / "s42-n1536-w0.pt")
    market = chain()
    result = dict(
        labels=str(root),
        training_seconds=duration,
        validation=h,
        seed=42,
        device=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        metrics=score(m, d),
        day="2025-12-15",
    )
    print(dest, result, flush=True)
    result["cpu_fit"] = recheck(
        market, calibrate(market, "neural", network=m, limits=(LO, HI), refined=True)
    )
    (dest / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
