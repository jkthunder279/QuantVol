# arbitrage constraints

## Can local pricing rules shape learning?

Convert predicted IV to normalized calls. A call spread payoff lies between zero and strike spacing, so its signed slope must be between −1 and 0. A butterfly is nonnegative, so successive slopes must increase. Penalize positive parts of violations plus falling total variance at fixed k.

$$s_i=(c_{i+1}-c_i)/(K_{i+1}-K_i),\quad -1\le s_i\le s_{i+1}\le0$$

Each perturbation holds the other features fixed. Log spacing implies unequal strike gaps. A soft penalty and a finite grid cannot establish global absence of arbitrage.

[Run lesson 14](../notebooks/14_arbitrage_aware_learning.ipynb)

**Check your reasoning** — Move to high vol-of-vol and short expiry. Check sensitivity to the numerical threshold.
