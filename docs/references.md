# Reading notes
- [Black and Scholes](https://doi.org/10.1086/260062) motivates replication. [Heston](https://doi.org/10.1093/rfs/6.2.327) supplies the affine model.
- [Cui, del Baño Rollin and Germano](https://arxiv.org/abs/1511.08718) study nonlinear least squares and analytic gradients. Our benchmark uses numerical parameter derivatives.
- [Horvath, Muguruza and Tomas](https://arxiv.org/abs/1901.09647) separate offline learning from online model calibration. Our per-contract network is batched across strikes.
- [Gatheral and Jacquier](https://arxiv.org/abs/1204.0646) discuss sufficient conditions for arbitrage-free surfaces. Raw SVI here has sampled diagnostics only.
- [Bühler et al.](https://arxiv.org/abs/1802.03042) optimize hedging under frictions. Our comparisons use fixed delta rules.
- [Andersen](https://www.risk.net/journal-of-computational-finance/2160370/simple-and-efficient-simulation-of-the-heston-stochastic-volatility-model) motivates conditional moment matching. See the two variance branches in simulation.paths_sv.
- [Glasserman](https://link.springer.com/book/10.1007/978-0-387-21617-1) for simulation uncertainty, [Shreve](https://link.springer.com/book/9780387401010) for Itô calculus, [Hull](https://www.pearson.com/en-ca/subject-catalog/p/options-futures-and-other-derivatives/P200000005938/9780136940104) for contracts, and [Gatheral](https://www.wiley-vch.de/en/areas-interest/finance-economics-law/the-volatility-surface-978-0-471-79251-2) for smile dynamics.
- The [NSE report archive](https://www.nseindia.com/all-reports-derivatives) is the intended source. The demonstration uses the user-supplied ZIP. QuantLib AnalyticHestonEngine is used only for comparison.
