"""Time interleaved calibration on fixed, hash-pinned editions with common bounds."""

import argparse
import hashlib
import json
import time
from contextlib import chdir
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from quantvol.calibration import calibrate
from quantvol.market import archive_index, chain
from scripts.broad import DATES
from scripts.focused import ScaledNet, recheck
from scripts.holdout import download, stage
from scripts.wide_eval import audit, covered


def score(rows, days, repeats, candidate="neural42"):
    frame = pd.DataFrame(rows)
    summaries = {}
    for method, g in frame.groupby("method"):
        times = g.groupby("day").seconds.median()
        errors = g.groupby("day").rmse.median()
        complete = set(times.index) == set(days) and all(
            sorted(part.rep) == list(range(repeats)) for _, part in g.groupby("day")
        )
        summaries[method] = dict(
            days=len(times),
            complete=complete,
            median_seconds=float(times.median()),
            median_rmse=float(errors.median()),
            worst_rmse=float(errors.max()),
            final_success=bool(g.success.all()),
            all_stages=bool(g.all_stages.all()),
            max_gap=float(g.gap.max()),
        )
    a, b = summaries["direct"], summaries[candidate]
    passed = all(t["complete"] and t["final_success"] for t in (a, b)) and (
        b["median_rmse"] <= 1.05 * a["median_rmse"]
        and b["median_seconds"] < a["median_seconds"]
    )
    med = frame.groupby(["day", "method"])[["rmse", "seconds"]].median().unstack()
    paired = med.xs(candidate, axis=1, level=1) / med.xs("direct", axis=1, level=1)
    return dict(methods=summaries, passed=passed, paired=paired.to_dict("index"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--prior", action="store_true", help="Retrospective 2026 sensitivity only"
    )
    parser.add_argument("--short", action="store_true")
    parser.add_argument(
        "--later", action="store_true", help="Use the frozen second-half 2026 protocol"
    )
    args = parser.parse_args()
    if args.later:
        args.short = True
    if args.short and args.prior:
        parser.error("different studies")
    root = args.root
    plan = json.loads((root / "design.json").read_text())
    year = "26" if args.prior else "24"
    cohort = "tuesday24" if args.short else "holdout" + year
    if args.later:
        cohort = "later26"
    pins = json.loads(Path(f"configs/{cohort}.json").read_text())
    if args.short:
        rule = json.loads(
            Path(
                "configs/later26_plan.json" if args.later else "configs/refinement.json"
            ).read_text()
        )
        if sorted(pins) != rule["days"]:
            raise ValueError("unexpected dates")
        plan = dict(seeds=[rule["seed"]], repeat=rule["repeats"], **rule)
        year = "later26" if args.later else "short"
    if not args.short and not args.prior and sorted(pins) != DATES:
        raise ValueError("unexpected date selection")
    folder = Path("experiments") / cohort
    if stage(folder, pins, download) != pins:
        raise ValueError("edition mismatch")
    out = root / time.strftime("eval" + year + "-%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir()
    print(out, flush=True)
    nets = {}
    hashes = {}
    for seed in plan["seeds"]:
        path = root / f"s{seed}.pt"
        hashes[str(seed)] = hashlib.sha256(path.read_bytes()).hexdigest()
        model = ScaledNet("mlp")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        nets[seed] = model.eval()
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                plan=plan,
                raw=pins,
                models=hashes,
                torch=torch.__version__,
                exploratory=args.prior,
            ),
            indent=2,
        )
    )
    with chdir(folder):
        markets = {day: chain(day) for day in sorted(archive_index())}
    if sorted(markets) != sorted(pins):
        raise ValueError("missing market")
    methods = {"direct": ("classical", None)}
    for seed, m in nets.items():
        for mode in ["hybrid"] if args.short else ["neural", "hybrid"]:
            methods[mode + str(seed)] = (mode, m)

    def fit(x, name):
        mode, net = methods[name]
        return calibrate(
            x,
            mode,
            network=net,
            refined=True,
            cache_phases=True,
            autodiff=net is not None,
            budget=plan["budget"],
            warm_budget=plan.get("warm") if mode == "hybrid" else None,
        )

    eligible = [day for day, x in markets.items() if covered(x)]
    (out / "coverage.json").write_text(json.dumps(eligible))
    if not eligible:
        raise ValueError("all samples outside training range")
    for method in methods:
        fit(markets[eligible[0]], method)
    rng = np.random.default_rng(117)
    rows = []
    for day in eligible:
        x = markets[day]
        for rep in range(plan["repeat"]):
            for name in rng.permutation(list(methods)):
                f = fit(x, name)
                recheck(x, f)
                rows.append(
                    dict(
                        method=name,
                        day=day,
                        rep=rep,
                        seconds=f["seconds"],
                        rmse=f["ql_test_rmse"],
                        gap=f["max_grid_gap"],
                        success=f["stages"][-1]["success"],
                        all_stages=all(s["success"] for s in f["stages"]),
                    )
                )
                if not rep:
                    (out / f"{day}-{name}.json").write_text(
                        json.dumps(f, allow_nan=False)
                    )
        print(day, flush=True)
    pd.DataFrame(rows).to_csv(out / "trials.csv", index=False)
    summary = score(
        rows, sorted(pins), plan["repeat"], "hybrid42" if args.short else "neural42"
    )
    if not args.prior and not args.short:
        d = pd.read_parquet(root / "labels.parquet")
        summary["synthetic"] = {str(seed): audit(net, d) for seed, net in nets.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print("criterion", summary["passed"], flush=True)


if __name__ == "__main__":
    main()
