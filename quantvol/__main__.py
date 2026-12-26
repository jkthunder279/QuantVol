import argparse
import json
from pathlib import Path

import numpy as np

from .heston import heston
from .market import chain, download, ingest
from .pricing import bs
from .simulation import monte


def main():
    a = argparse.ArgumentParser(description="QuantVol local research CLI")
    a.add_argument(
        "command",
        choices=[
            "demo",
            "data",
            "price",
            "calibrate",
            "generate",
            "train",
            "evaluate",
            "hedge",
            "benchmark",
            "report",
            "experiments",
        ],
    )
    a.add_argument("method", nargs="?")
    a.add_argument("--day", default="2025-12-15")
    a.add_argument("--end")
    a.add_argument(
        "--size", default="smoke", choices=["smoke", "development", "research", "full"]
    )
    a.add_argument("--model", default="mlp", choices=["mlp", "residual", "constrained"])
    a.add_argument("--epochs", type=int, default=22)
    a.add_argument("--weight", type=float, default=0.1)
    a.add_argument("--seed", type=int, default=42)
    for key, val in dict(s=100, k=100, t=1, r=0.05, q=0, v=0.2).items():
        a.add_argument("--" + key, type=float, default=val)
    opt = a.parse_args()
    cmd = opt.command
    m = opt.method
    if cmd == "data":
        if m == "download":
            return download(opt.day, opt.end or opt.day)
        if m not in ["process", "validate"]:
            a.error("choose download, process or validate")
        ingest()
        print(chain(opt.day, False).quality_flags.value_counts())
        return
    if cmd == "price":
        args = opt.s, opt.k, opt.t, opt.v, opt.r, opt.q
        if m == "black-scholes":
            out = bs(*args)
        elif m == "monte-carlo":
            out = monte(*args, seed=opt.seed)
        elif m == "heston":
            out = heston(
                opt.s * np.exp((opt.r - opt.q) * opt.t),
                opt.k,
                opt.t,
                discount=np.exp(-opt.r * opt.t),
            )
        else:
            a.error("choose black-scholes, monte-carlo or heston")
    elif cmd == "generate":
        from .synthetic import generate

        out = str(generate(opt.size, opt.seed))
    elif cmd == "train":
        from .neural import train

        train(opt.model, opt.size, opt.epochs, opt.weight, opt.seed)
        return
    elif cmd == "calibrate":
        from .calibration import calibrate

        out = calibrate(chain(opt.day), m or "classical", kind=opt.model)
    elif cmd == "hedge":
        from .hedging import hedge

        out = hedge(m or "bs", seed=opt.seed)
    elif cmd == "benchmark":
        from .bench import benchmark

        out = benchmark()
    elif cmd == "evaluate":
        out = json.loads(Path(f"models/{opt.model}.json").read_text())["metrics"]
    else:
        from .research import demo, run

        if cmd == "experiments":
            print(run())
            return
        d = (
            demo(opt.day)
            if cmd == "demo"
            else json.loads(Path("reports/demo.json").read_text())
        )
        out = {
            r["mode"]: {k: r[k] for k in ["test_rmse", "iv_mae", "seconds"]}
            for r in d["fits"]
        }
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
