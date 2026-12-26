"""Recalculate published calibration comparisons with only the standard library."""

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def verify(run, short):
    grouped = defaultdict(list)
    repeats = 5 if short else 3
    methods = (
        {"direct", "hybrid42"}
        if short
        else {"direct", "hybrid42", "hybrid43", "neural42", "neural43"}
    )
    days = set(run["manifest"]["raw"])
    for row in run["trials"]:
        if not all(math.isfinite(row[k]) and row[k] > 0 for k in ["seconds", "rmse"]):
            raise ValueError("Invalid timing or score")
        grouped[row["method"], row["day"]].append(row)
    if len(days) != 6 or set(grouped) != {(m, d) for m in methods for d in days}:
        raise ValueError("Unexpected date or method coverage")
    if any(
        sorted(r["rep"] for r in g) != list(range(repeats)) for g in grouped.values()
    ):
        raise ValueError("Missing or duplicate trial")
    stats = {}
    for m in sorted(methods):
        times = {d: median(r["seconds"] for r in grouped[m, d]) for d in days}
        errors = [median(r["rmse"] for r in grouped[m, d]) for d in days]
        rows = [r for d in days for r in grouped[m, d]]
        reference = run["summary"]["methods"][m]
        for key, value in {
            "median_seconds": median(times.values()),
            "median_rmse": median(errors),
            "worst_rmse": max(errors),
            "max_gap": max(r["gap"] for r in rows),
            "final_success": all(r["success"] for r in rows),
            "all_stages": all(r["all_stages"] for r in rows),
        }.items():
            if not math.isclose(value, reference[key], rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError(f"{m} has inconsistent {key}")
        stats[m] = (
            median(errors),
            median(times.values()),
            times,
            all(r["success"] for r in rows),
        )
    base = stats["direct"]
    challenger = stats["hybrid42" if short else "neural42"]
    passed = (
        base[3]
        and challenger[3]
        and challenger[0] <= base[0] * 1.05
        and challenger[1] < base[1]
    )
    if passed != run["summary"]["passed"]:
        raise ValueError("Decision does not match saved criterion")
    wins = sum(challenger[2][day] < base[2][day] for day in days)
    return stats, wins, passed


def main():
    runs = json.loads(
        (Path(__file__).resolve().parents[1] / "docs/broad_results.json").read_text()
    )["runs"]
    total = sum(len(v["trials"]) for v in runs.values())
    if len(runs) != 4 or total != 300:
        raise ValueError("Expected four studies with 300 trials")
    for name, run in runs.items():
        stats, wins, passed = verify(run, name.startswith("evalshort"))
        print(
            name,
            "criterion met" if passed else "criterion missed",
            f"({wins}/6 faster)",
        )
        for method, (rmse, seconds, _, success) in stats.items():
            print(
                f"  {method:10} {rmse:8.5f} points  {seconds * 1000:7.2f} ms  final convergence {success}"
            )
    print(f"Verified {total} recorded trials.")
    later = json.loads(
        (Path(__file__).resolve().parents[1] / "docs/later_results.json").read_text()
    )
    _, wins, passed = verify(later, True)
    print(
        f"Verified {len(later['trials'])} additional frozen validation trials. Faster on {wins}/6 dates. Criterion met: {passed}."
    )


if __name__ == "__main__":
    main()
