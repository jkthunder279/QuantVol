# model calibration

## How does implied risk vary by strike and expiry?

Map strike to log distance k from the forward. Accumulated variance w is annual variance times years. SVI shifts the minimum using m, tilts with ρ and rounds the centre with s. Fit the five numbers to squared variance residuals, then differentiate prices numerically to check convexity.

$$w=a+b[\rho(k-m)+\sqrt{(k-m)^2+s^2}]$$

A descending smile means lower strikes have higher IV. Discrete slope checks can miss violations between grid points. Limit interpolation to observed support.

[Run lesson 6](../notebooks/06_volatility_surfaces.ipynb)

**Check your reasoning** — Compare slice SVI with joint Heston. Which has more free parameters?

## Can one parameter vector explain many contracts?

Collect residuals between model prices and observed closes. Minimize their squared sum subject to parameter bounds. Locally the Jacobian maps a change in parameters to price changes. Small singular values reveal directions that barely move the observed prices.

$$\hat p=\arg\min_{p\in B}\sum_{i\in train}(C_i(p)-y_i)^2$$

The held-out calls and puts share strikes. The forward uses the whole matched market, so the test measures conditional same-day fit. With two short maturities long-run parameters can be weakly identified.

[Run lesson 11](../notebooks/11_heston_calibration.ipynb)

**Check your reasoning** — Switch to hold='maturity'. Explain any large increase in error.

## When does a fast approximation solve the wrong problem?

Replace the pricing function in the objective with the learned map. Even small approximation errors can attract an optimizer to a weakly identified region. Reinsert the resulting parameters into the Fourier engine. Hybrid fitting spends part of its budget refining under that engine.

$$RMSE=\sqrt{\sum_{i\in test}(C_i^{exact}(\hat p)-y_i)^2/n}$$

Compare exact held-out errors before comparing latency. A solver can report successful termination even at economically poor parameters. This notebook shows a single run. Use E10 for repeated timings.

[Run lesson 15](../notebooks/15_neural_calibration.ipynb)

**Check your reasoning** — Repeat across three starting vectors and inspect bound hits.
