"""First trading day of each month. Select contracts using only opening-day marks."""

import time
from pathlib import Path

import pandas as pd

from quantvol.market import archive_index, chain
from scripts.history import coverage, futures, marks_for_contract, stress


def select_contract(x, f, day):
    calls = x[
        (x.option_type == "CE")
        & (x.quality_flags == "")
        & ((x.expiry_date - pd.Timestamp(day)).dt.days.between(8, 14))
    ].copy()
    calls["distance"] = (calls.strike - calls.spot_price).abs()
    if calls.empty:
        raise ValueError("no qualifying call")
    call = calls.sort_values(["expiry_date", "distance", "strike"]).iloc[0]
    expiry = call.expiry_date.date().isoformat()
    candidates = f[(f.date == day) & (f.volume > 0) & (f.future_expiry >= expiry)]
    if candidates.empty:
        raise ValueError("no qualifying future")
    return expiry, float(call.strike), candidates.future_expiry.min()


def main():
    days = coverage([], "2025-01-01", "2025-12-31")["expected"]
    index = archive_index()
    if any(len(index.get(d, [])) != 1 for d in days):
        raise ValueError("incomplete or ambiguous year")
    out = Path("experiments") / time.strftime("hedges-%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir()
    attempts, results = [], []
    for month in range(1, 13):
        day = next(d for d in days if int(d[5:7]) == month)
        row = dict(day=day)
        attempts.append(row)
        try:
            x = chain(day, False)
            f = futures(Path("data/raw") / x.data_source.iloc[0])
            end, k, fut = select_contract(x, f, day)
            row.update(expiry=end, strike=k, future=fut)
            marks, premium = marks_for_contract(
                [d for d in days if day <= d <= end], end, k, fut
            )
            row["premium"] = premium
            marks.to_csv(out / (day + ".csv"), index=False)
            results.append(stress(marks, premium, k, 0.0002).assign(day=day))
        except ValueError as exc:
            row["error"] = str(exc)
        print(row, flush=True)
    pd.DataFrame(attempts).to_csv(out / "attempts.csv", index=False)
    if results:
        all_rows = pd.concat(results)
        all_rows.to_csv(out / "stress.csv", index=False)
        print(
            out,
            all_rows[all_rows.frequency == 1]
            .groupby(["whole_lots", "cost"])
            .pnl.agg(["count", "median", "min", "max"]),
        )


if __name__ == "__main__":
    main()
