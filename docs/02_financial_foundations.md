# financial foundations

## What does the premium buy?

A European call gives the holder the choice to buy at strike K only at expiry. Exercise if the final underlying S exceeds K. Otherwise walk away. Subtract the premium carried to expiry to measure profit.

$$C_T=\max(S_T-K,0),\quad P_T=\max(K-S_T,0)$$

The kink is at the strike. The December 23 call cost 180.45 points on December 15. Its premium moves break-even above the kink. This is a payoff diagram, not a forecast.

[Run lesson 1](../notebooks/01_financial_options_basics.ipynb)

**Check your reasoning** — Discount the payoff difference to derive parity. How does the lot size affect profit?

## Where does the forward come from?

A long call and short put at the same strike replicate a forward payoff. Discount it, rearrange for F and estimate it separately for each expiry. Take the median across the nine nearest traded pairs to limit the effect of stale closing trades.

$$C-P=D(F-K)\Rightarrow F=K+(C-P)/D$$

The 26,000 call and put closed at 180.45 and 108.75. The assumed 5.5% rate produces a pooled forward near 26,071.79. Scatter reflects inconsistent pair estimates. Missing bid and ask remain missing.

[Run lesson 4](../notebooks/04_nse_market_data.ipynb)

**Check your reasoning** — Recompute the median using five pairs and quantify the change in IV.
