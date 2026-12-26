# monte carlo

## How can a continuous path be simulated?

Independent Brownian increments have variance equal to elapsed time h. Multiply standard normals by √h and sum. Itô’s formula for log spot subtracts half the variance from drift. Exponentiating the sum gives an exact transition for constant coefficients.

$$S_{t+h}=S_t\exp[(r-q-\sigma^2/2)h+\sigma\sqrt{h}Z]$$

Reusing the same seed isolates discretization effects. Euler adds a linear shock. Milstein adds half the variance times the centred squared increment. Only the exponential update guarantees positive prices here.

[Run lesson 7](../notebooks/07_brownian_motion_and_gbm.ipynb)

**Check your reasoning** — Increase volatility and reduce steps until Euler produces a negative value.

## How noisy is a simulated price?

Discount each payoff and take its sample mean. For independent samples the variance of that mean is sample variance divided by count. An antithetic pair shares a shock, so count pair averages. Randomized Sobol uncertainty comes from means across independent scrambles.

$$\widehat C=\bar Y,\quad SE=s_Y/\sqrt n$$

A control subtracts a correlated stock payoff with known mean. Its coefficient is estimated on an independent pilot. A single interval can miss the truth, especially with just 16 scrambles.

[Run lesson 8](../notebooks/08_monte_carlo_simulation.ipynb)

**Check your reasoning** — Repeat across seeds and estimate interval coverage.
