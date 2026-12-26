"""NSE end-of-day ingestion. Closing trades are not simultaneous quotes."""

import hashlib
import json
import time
import urllib.error
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .pricing import batch_iv, greeks


def download(start, end):
    for day in pd.bdate_range(start, end):
        file = Path(f"data/raw/BhavCopy_NSE_FO_0_0_0_{day:%Y%m%d}_F_0000.csv.zip")
        file.parent.mkdir(parents=True, exist_ok=True)
        if file.exists():
            if not zipfile.is_zipfile(file):
                raise ValueError(
                    f"Invalid existing archive {file}. Preserving it for inspection."
                )
            continue
        url = "https://archives.nseindia.com/content/fo/" + file.name
        for attempt in range(3):
            time.sleep(2**attempt)
            try:
                with urllib.request.urlopen(url, timeout=35) as r:
                    payload = r.read()
                temp = file.with_suffix(".part")
                temp.write_bytes(payload)
                with zipfile.ZipFile(temp) as z:
                    if z.testzip() or len(z.namelist()) != 1:
                        raise ValueError("archive integrity")
                temp.rename(file)
                print(url)
                break
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    print(day, "missing or holiday")
                    break
                if e.code in (401, 403, 429) or attempt == 2:
                    raise
            except (OSError, zipfile.BadZipFile):
                if attempt == 2:
                    raise


def process(path, rate=0.055, futures=None):
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            if (
                len(z.filelist) != 1
                or z.filelist[0].file_size > 400_000_000
                or z.testzip()
            ):
                raise ValueError("invalid ZIP")
    a = pd.read_csv(path, low_memory=False).rename(
        columns=dict(
            TIMESTAMP="TradDt",
            SYMBOL="TckrSymb",
            INSTRUMENT="FinInstrmTp",
            EXPIRY_DT="XpryDt",
            STRIKE_PR="StrkPric",
            OPTION_TYP="OptnTp",
            CLOSE="ClsPric",
            CONTRACTS="TtlTradgVol",
            OPEN_INT="OpnIntrst",
            SETTLE_PR="SttlmPric",
        )
    )
    a = a[(a.TckrSymb == "NIFTY") & a.FinInstrmTp.isin(["IDO", "OPTIDX"])]
    if a.empty:
        raise ValueError("No NIFTY index options")
    x = a.rename(
        columns=dict(
            TradDt="valuation_date",
            TckrSymb="underlying",
            FinInstrmNm="contract_id",
            XpryDt="expiry_date",
            StrkPric="strike",
            OptnTp="option_type",
            UndrlygPric="spot_price",
            ClsPric="closing_price",
            LastPric="last_price",
            SttlmPric="settlement_price",
            TtlTradgVol="volume",
            OpnIntrst="open_interest",
            NewBrdLotQty="lot_size",
        )
    ).copy()
    for col in [
        "spot_price",
        "strike",
        "closing_price",
        "volume",
        "open_interest",
        "lot_size",
        "settlement_price",
        "last_price",
        "bid",
        "ask",
    ]:
        x[col] = pd.to_numeric(x.get(col, np.nan), errors="coerce")
    for col in ["valuation_date", "expiry_date"]:
        x[col] = pd.to_datetime(x[col], errors="coerce")
    if "contract_id" not in x:
        x["contract_id"] = pd.NA
    x["days_to_expiry"] = (x.expiry_date - x.valuation_date).dt.days
    x["time_to_maturity"] = x.days_to_expiry / 365
    x["risk_free_rate"] = rate
    x["rate_source"] = "assumed continuous"
    x["discount_factor"] = np.exp(-rate * x.time_to_maturity)
    x["quality_flags"] = ""
    x["data_source"] = path.name

    def flag(mask, msg):
        x.loc[mask, "quality_flags"] += msg + "|"

    flag(
        x[["valuation_date", "expiry_date", "strike", "volume", "closing_price"]]
        .isna()
        .any(axis=1)
        | ~x.option_type.isin(["CE", "PE"])
        | (x.strike <= 0),
        "missing_or_invalid",
    )
    flag(x.volume <= 0, "zero_volume_stale_risk")
    flag(x.closing_price <= 0, "premium")
    flag(x.days_to_expiry <= 0, "expired")
    flag(
        x.duplicated(
            ["valuation_date", "expiry_date", "strike", "option_type"], keep=False
        ),
        "duplicate",
    )
    flag(
        x.spot_price.ne(x.groupby("valuation_date").spot_price.transform("median"))
        & x.spot_price.notna(),
        "spot",
    )
    x["forward_price"] = np.nan
    x["parity_error"] = np.nan
    for (day, expiry), g in x[x.quality_flags == ""].groupby(
        ["valuation_date", "expiry_date"]
    ):
        p = (
            g.pivot(index="strike", columns="option_type", values="closing_price")
            .reindex(columns=["CE", "PE"])
            .dropna()
        )
        d = g.discount_factor.iloc[0]
        spot = g.spot_price.median()
        est = p.index + (p.CE - p.PE) / d
        if futures is not None:
            f = futures.get((day, expiry), np.nan)
        elif len(p) >= 3:
            f = est.iloc[
                np.argsort(
                    abs(p.index - spot)
                    if np.isfinite(spot)
                    else abs(p.CE - p.PE).values
                )[:9]
            ].median()
        else:
            continue
        if not f > 0:
            continue
        x.loc[g.index, "forward_price"] = f
        x.loc[g.index, "parity_error"] = g.strike.map((est - f) * d)
    flag(x.forward_price.isna() & (x.quality_flags == ""), "no_forward")
    flag(x.parity_error.abs() > 0.001 * x.forward_price, "parity")
    x["log_moneyness"] = np.log(x.strike / x.forward_price)
    g = x[x.quality_flags == ""]
    v = batch_iv(
        g.closing_price.values,
        g.forward_price.values,
        g.strike.values,
        g.time_to_maturity.values,
        g.discount_factor.values,
        np.where(g.option_type == "CE", 1, -1),
    )
    x.loc[g.index, "implied_volatility"] = v
    flag(
        (x.quality_flags == "")
        & (~np.isfinite(x.implied_volatility) | (x.implied_volatility < 1e-8)),
        "bounds",
    )
    g = x[x.quality_flags == ""]
    x.loc[g.index, "vega"] = (
        g.discount_factor
        * greeks(g.forward_price, g.strike, g.time_to_maturity, g.implied_volatility)[
            "vega"
        ]
    )
    flag(x.vega < 1, "low_vega")
    return x


def ingest():
    for folder in ["processed", "manifests"]:
        Path("data/" + folder).mkdir(parents=True, exist_ok=True)
    for p in Path("data/raw").glob("*.csv*"):
        if p.suffix not in (".zip", ".csv"):
            continue
        key = hashlib.sha256(p.read_bytes()).hexdigest()
        dest = Path("data/processed") / (key + ".parquet")
        if dest.exists():
            continue
        x = process(p)
        x.to_parquet(dest, index=False)
        Path("data/manifests", key + ".json").write_text(
            json.dumps(
                dict(
                    file=p.name,
                    sha256=key,
                    url="https://archives.nseindia.com/content/fo/" + p.name
                    if p.name.startswith("BhavCopy")
                    else None,
                    flags=x.quality_flags.value_counts().to_dict(),
                ),
                indent=2,
            )
        )


@lru_cache(maxsize=4)
def _index(files):
    import duckdb

    result = {}
    if files:
        with duckdb.connect(config={"threads": 1}) as db:
            rows = db.execute(
                "select distinct valuation_date,filename from read_parquet(?,filename=true,union_by_name=true)",
                [list(files)],
            ).fetchall()
        for day, path in rows:
            if day:
                result.setdefault(str(day)[:10], []).append(path)
    return result


def archive_index():
    # Processed files are append-only and named by raw content hash.
    return _index(
        tuple(
            sorted(str(p.resolve()) for p in Path("data/processed").glob("*.parquet"))
        )
    )


def chain(day="2025-12-15", sample=True):
    import duckdb

    files = archive_index().get(str(day)[:10], [])
    if len(files) > 1:
        raise ValueError(
            "Multiple archive editions for this date. Select one before analysis."
        )
    if not files:
        raise ValueError("No archive for requested date")
    with duckdb.connect(config={"threads": 1}) as db:
        x = db.execute(
            "select * from read_parquet(?) where valuation_date=?", [files[0], day]
        ).df()
    if x.data_source.nunique() > 1:
        raise ValueError(
            "Multiple archive editions for this date. Select one before analysis."
        )
    if not sample:
        return x
    x = x[(x.quality_flags == "") & x.days_to_expiry.between(8, 90)].copy()
    x = x[x.groupby(["expiry_date", "strike"]).option_type.transform("size") == 2]
    return (
        x.assign(distance=(x.spot_price - x.strike).abs())
        .sort_values(["expiry_date", "distance", "strike", "option_type"])
        .groupby("expiry_date")
        .head(50)
        .head(100)
        .reset_index(drop=True)
    )
