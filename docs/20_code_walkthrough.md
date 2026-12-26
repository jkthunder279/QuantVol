# Follow one contract
1. In market.process inspect the raw NIFTY IDO fields. Find 23 December, strike 26,000 and option type CE. Carry the 180.45 close through the paired median and batch_iv.
2. Under pricing.black evaluate the forward with the observed strike. Check that inverting then repricing returns the close. Repeat at 20% to see the difference.
3. In calibration.calibrate follow groups, exact and residual. Every fifth strike is used for scoring only after fitting. Compare the singular values before interpreting parameters.
4. In synthetic.generate compare the two integration grids. In neural.train trace the buffers for train-only normalization and the saved validation checkpoint. Inspect violations for the unequal strike denominators.
5. In hedging.hedge follow one cash balance from sale through liquidation. Compare against the analytic two-date test in tests/test_extended.py.
6. Inspect research.run and scripts/diagnostics.py. Each recorded number should be traceable to a pricing, simulation or timing function. The React UI requests data from quantvol.api.