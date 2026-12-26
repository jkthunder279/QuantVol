# From exchange closes to model inputs
```mermaid
flowchart LR
 Archive --> ZIP[CRC and member checks]
 ZIP --> Rows[Normalize NIFTY IDO or OPTIDX]
 Rows --> Pair[Match by date expiry and strike]
 Pair --> Estimate[Median nearby parity forward]
 Estimate --> IV[Bounds and Black inversion]
 IV --> PQ[Flagged Parquet]
 PQ --> DB[DuckDB]
 DB --> Sample[Liquid pairs]
```
Use the official [daily derivatives reports](https://www.nseindia.com/all-reports-derivatives). Run the import commands in README. The SHA-256 manifest identifies the supplied file. Missing quotes remain null. Under the older format fields without a matching column stay empty. Manual historical rate and maturity-matched forward overrides are available through process(path, rate, futures). Futures keys are valuation and expiry timestamp tuples.

The filter rejects invalid dates, types, premiums, duplicate keys, stale-risk zero volume, spot disagreement, missing forwards, parity gaps above ten basis points of forward, non-interior IV and vega below one point per unit. A flag describes a diagnostic, not an allegation of mispricing. The source has no synchronized executable spreads. Raw and filtered rows stay separate through the quality_flags field. Do not combine multiple revisions of the same day without selecting a canonical file.
