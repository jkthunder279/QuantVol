"""Chronological same-day fits and a fixed-contract NIFTY futures hedge."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from quantvol.calibration import calibrate
from quantvol.heston import heston
from quantvol.market import chain
from quantvol.risk import futures_ledger


def futures(path):
    a = pd.read_csv(path, low_memory=False)
    g = a[(a.TckrSymb == "NIFTY") & (a.FinInstrmTp == "IDF")]
    return g.rename(
        columns={
            "TradDt": "date",
            "XpryDt": "future_expiry",
            "SttlmPric": "future",
            "NewBrdLotQty": "future_lot",
            "UndrlygPric": "spot",
            "TtlTradgVol": "volume",
        }
    )[["date", "future_expiry", "future", "future_lot", "spot", "volume"]]


def transfer(x, parameters):
    """Freeze yesterday's parameters, conditional on today's forwards and discounts."""
    residual = []
    for t, g in x.groupby("time_to_maturity"):
        price = heston(
            float(g.forward_price.iloc[0]),
            g.strike.values,
            t,
            parameters,
            float(g.discount_factor.iloc[0]),
            np.where(g.option_type == "CE", 1, -1),
            n=768,
            end=500 / np.sqrt(t),
        )
        residual.extend((price - g.closing_price.values).tolist())
    return {"rmse": float(np.mean(np.square(residual)) ** 0.5), "residuals": residual}


def walk(days, read=chain, solve=calibrate):
    prior = {}
    previous = None
    for day in sorted(set(days)):
        x = read(day)
        if (
            x.valuation_date.nunique() != 1
            or x.valuation_date.iloc[0].date().isoformat() != day
        ):
            raise ValueError("date mismatch")
        row = {}
        for mode in ["classical", "neural", "hybrid"]:
            if mode != "classical" and not Path("models/mlp.pt").exists():
                continue
            cold = solve(x, mode, refined=True)
            row[mode] = {"cold": cold}
            if mode in prior:
                row[mode]["previous_day"] = previous
                row[mode]["parameter_change"] = (
                    np.asarray(cold["parameters"]) - prior[mode]
                ).tolist()
                row[mode]["conditional_transfer"] = transfer(x, prior[mode])
                row[mode]["warm"] = solve(x, mode, initial=prior[mode], refined=True)
            if cold["stages"][-1]["success"]:
                prior[mode] = cold["parameters"]
            else:
                prior.pop(mode, None)
        previous = day
        yield day, row


def coverage(days, start, expiry):
    """Use NSE 2025 sessions and QuantLib otherwise."""
    import QuantLib as ql

    start, expiry = pd.Timestamp(start), pd.Timestamp(expiry)
    if start >= expiry:
        raise ValueError("start must precede option expiry")
    calendar = ql.India(ql.India.NSE)
    # NSE CMTR65587, FAOP65730. Oct 21 has Muhurat trading.
    closed = set(
        "02-26 03-14 03-31 04-10 04-14 04-18 05-01 08-15 08-27 10-02 10-22 11-05 12-25".split()
    )

    def session(day):
        if day.year == 2025:
            return day.strftime("%m-%d") == "02-01" or (
                day.weekday() < 5 and day.strftime("%m-%d") not in closed
            )
        return calendar.isBusinessDay(ql.Date(day.day, day.month, day.year))

    expected = {
        day.date().isoformat() for day in pd.date_range(start, expiry) if session(day)
    }
    actual = {
        d for d in days if start.date().isoformat() <= d <= expiry.date().isoformat()
    }
    return dict(
        calendar=calendar.name() + " with NSE 2025 exceptions",
        version=ql.__version__,
        expected=sorted(expected),
        missing=sorted(expected - actual),
        unexpected=sorted(actual - expected),
    )


def marks_for_contract(days, expiry, strike, future_expiry):
    if len(days) < 2 or days[-1] != expiry or future_expiry < expiry:
        raise ValueError("need observations through expiry and an unexpired hedge")
    check = coverage(days, days[0], expiry)
    if check["missing"] or check["unexpected"] or days != check["expected"]:
        raise ValueError(f"Incomplete or unordered trading calendar: {check}")
    rows = []
    premium = None
    for day in days:
        x = chain(day, False)
        if x.data_source.nunique() != 1:
            raise ValueError("ambiguous archive edition")
        f = futures(Path("data/raw") / x.data_source.iloc[0])
        match = f[(f.date == day) & (f.future_expiry == future_expiry) & (f.volume > 0)]
        if len(match) != 1:
            raise ValueError("missing or ambiguous future")
        mark = match.iloc[0].to_dict()
        if day < expiry:
            opt = x[
                (x.expiry_date == pd.Timestamp(expiry))
                & (x.strike == strike)
                & (x.option_type == "CE")
                & (x.quality_flags == "")
            ]
            if len(opt) != 1 or not np.isclose(
                mark["spot"], opt.spot_price.iloc[0], rtol=0, atol=0.01
            ):
                raise ValueError("missing or inconsistent option")
            c = opt.iloc[0]
            if premium is None:
                premium = float(c.closing_price)
            mark.update(lot_size=c.lot_size, vol=c.implied_volatility)
        else:
            if not rows or day != expiry:
                raise ValueError("invalid settlement date")
            settlement = x[
                (x.expiry_date == pd.Timestamp(expiry))
                & (x.strike == strike)
                & (x.option_type == "CE")
            ]
            if (
                len(settlement) != 1
                or not np.isclose(
                    settlement.settlement_price.iloc[0], mark["spot"], atol=0.01, rtol=0
                )
                or settlement.lot_size.iloc[0] != rows[0]["lot_size"]
            ):
                raise ValueError("terminal option settlement or multiplier mismatch")
            mark["spot"] = float(settlement.settlement_price.iloc[0])
            # No terminal delta. The ledger uses only spot and the opening multiplier.
            mark.update(lot_size=rows[0]["lot_size"], vol=rows[-1]["vol"])
        rows.append(dict(**mark, expiry=expiry))
    return pd.DataFrame(rows), premium


def matched(days, expiry, strike, future_expiry, cost):
    marks, premium = marks_for_contract(days, expiry, strike, future_expiry)
    return futures_ledger(marks, strike, premium, 0.055, cost=cost)


def stress(marks, premium, strike, cost):
    rows = []
    for whole in [False, True]:
        for frequency in [1, 2, 5]:
            for c in sorted({0.0, 0.0002, 0.001, cost}):
                ledger = futures_ledger(
                    marks,
                    strike,
                    premium,
                    0.055,
                    cost=c,
                    frequency=frequency,
                    whole_lots=whole,
                )
                rows.append(
                    dict(
                        whole_lots=whole,
                        frequency=frequency,
                        cost=c,
                        fees=ledger.fee.sum(),
                        turnover=ledger.traded_lots.abs().sum(),
                        pnl=ledger.cash.iloc[-1],
                    )
                )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--hedge", nargs=3, metavar=("EXPIRY", "STRIKE", "FUTURE_EXPIRY")
    )
    parser.add_argument("--start", help="First included date (required for a hedge)")
    parser.add_argument("--end", help="Last date for coverage or calibration")
    parser.add_argument(
        "--local", type=Path, help="Directory with the two scaled checkpoints"
    )
    parser.add_argument("--cost", type=float, default=0.0002)
    args = parser.parse_args()
    archives = {}
    for path in Path("data/processed").glob("*.parquet"):
        for day in (
            pd.read_parquet(path, columns=["valuation_date"])
            .valuation_date.dt.strftime("%Y-%m-%d")
            .unique()
        ):
            if day in archives:
                raise ValueError("multiple editions for " + day)
            archives[day] = path.stem
    if not archives:
        parser.error("process a daily NSE archive first")
    if args.hedge and not args.start:
        parser.error("provide --start to avoid silently shortening the hedge")
    start = args.start or min(archives)
    end = args.hedge[0] if args.hedge else (args.end or max(archives))
    if args.hedge and args.end and args.end != end:
        parser.error("--end must equal expiry")
    days = sorted(d for d in archives if start <= d <= end)
    check = coverage(days, start, end) if start != end else None
    dest = Path("experiments") / time.strftime("history-%Y%m%dT%H%M%SZ", time.gmtime())
    dest.mkdir()
    meta = dict(
        archives={d: archives[d] for d in days},
        start=start,
        end=end,
        coverage=check,
        local=str(args.local) if args.local else None,
        rate=0.055,
        assumption="constant continuous",
        hedge=args.hedge,
        cost=args.cost,
        stability="pending" if len(days) < 2 else "same-day fits",
    )
    (dest / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(dest, meta, flush=True)
    if not days:
        parser.error("no observations in requested interval")
    if args.hedge:
        if (
            check is None
            or check["missing"]
            or check["unexpected"]
            or days[0] != start
            or days[-1] != end
        ):
            parser.error(f"Incomplete hedge, see {dest}/manifest.json")
        expiry, k, f = args.hedge
        if args.cost < 0 or not np.isfinite(args.cost) or not float(k) > 0:
            raise ValueError("invalid cost or strike")
        marks, premium = marks_for_contract(days, expiry, float(k), f)
        marks.to_csv(dest / "marks.csv", index=False)
        stress(marks, premium, float(k), args.cost).to_csv(
            dest / "stress.csv", index=False
        )
        ledger = futures_ledger(marks, float(k), premium, 0.055, cost=args.cost)
        ledger.to_csv(dest / "ledger.csv", index=False)
    else:
        nets = None
        if args.local:
            from scripts.recovery import eligible, evaluate, models

            nets = models(args.local)
        for day, row in walk(days):
            if nets:
                quotes = chain(day)
                if eligible(quotes):
                    extra = evaluate(quotes, nets, int(day.replace("-", "")))
                else:
                    extra = {
                        "unavailable": "outside frozen local maturity or log-moneyness range"
                    }
                (dest / (day + "-local.json")).write_text(
                    json.dumps(extra, allow_nan=False)
                )
            (dest / (day + ".json")).write_text(json.dumps(row))
            print(day, {k: v["cold"]["test_rmse"] for k, v in row.items()})


if __name__ == "__main__":
    main()
