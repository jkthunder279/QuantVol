# dynamic hedging

## Does a locally accurate delta control terminal losses?

Start with the premium for a short call. Finance the stock position from cash. Each rebalance debits the change in shares times spot and proportional fees. Accrue funding between dates, liquidate and pay the call holder at expiry.

$$B_i=B_{i-1}e^{rh}-S_i(\Delta_i-\Delta_{i-1})-cost_i$$

Identical seeds give common simulated paths. Heston delta holds variance fixed. Correlated volatility risk can make a minimum-variance hedge different. A simulated tradable stock is distinct from the NIFTY index.

[Run lesson 16](../notebooks/16_dynamic_hedging.ipynb)

**Check your reasoning** — Double costs and compare daily with every fourth step. Inspect the first path ledger.

The full simulated path is generated before trading, but the decision at step i reads only current spot, current variance, remaining maturity and the prior account. Simulated variance is observable by assumption. The diffusion minimum-variance hedge adds ρξ times the variance derivative divided by spot to fixed-variance delta. This correction is not used by the simulator.

For historical inputs use risk.futures_ledger with date, expiry, future_expiry, spot, future, lot_size, future_lot and vol. Each volatility must be known at that close. Positions mark to market from the prior close before rebalancing. Use a single series whose expiry covers the call. A missing roll is rejected. No such historical hedge study was possible on one day.
