# mathematical derivations

## How do we value a random payoff today?

Under risk-neutral geometric Brownian motion, write terminal spot as F times exp(−w²/2+wZ), where Z is standard normal and w is volatility times square root of years. Exercise requires Z above −d₂. Integrating the strike gives KN(d₂). Completing the square shifts the asset integral by w and gives FN(d₁). Multiply the difference by discount D.

$$d_1=\log(F/K)/w+w/2,\ d_2=d_1-w,\ C=D[FN(d_1)-KN(d_2)]$$

Check the one-year call against 10.450583572. Greater dispersion raises the value of a convex payoff at unchanged forward. A common volatility across all strikes is a restrictive hypothesis.

[Run lesson 2](../notebooks/02_black_scholes_derivation.ipynb)

**Check your reasoning** — Add a dividend yield and check put-call parity by hand.

## How many units offset a small price move?

Differentiate the Black value in spot. The two density terms cancel because the discounted strike density equals the dividend-adjusted spot density. Differentiate delta again using the normal density φ to obtain gamma. Taylor expansion leaves a second-order hedge error.

$$\Delta=e^{-qT}N(d_1),\quad\Gamma=e^{-qT}\phi(d_1)/(S\sigma\sqrt T)$$

Compare analytic, central and automatic derivatives. A large gamma demands more frequent hedging. Annual theta measures calendar decay. Divide by 365 for a daily linear approximation. Divide vega and rho by 100 for percentage-point bumps.

[Run lesson 3](../notebooks/03_option_greeks.ipynb)

**Check your reasoning** — Change to a put. Which second derivatives stay unchanged?

## Which volatility matches the close?

Hold F, strike K, T and D fixed. Subtract the observed premium from the Black price. Its derivative in volatility is vega, positive for an interior contract. Bracket a sign change, then try a tangent step and fall back to the midpoint when the step exits the bracket.

$$\sigma_{n+1}=\sigma_n-\frac{C(\sigma_n)-C_{obs}}{\mathrm{Vega}(\sigma_n)}$$

The root near 9.23% explains a price far below the 20% benchmark. In the wings tiny vega can turn a small price discrepancy into a very large IV discrepancy.

[Run lesson 5](../notebooks/05_implied_volatility.ipynb)

**Check your reasoning** — Perturb the close by one point. Compare the IV change with inverse vega.

## How do we integrate out stochastic variance?

For log return relative to the forward, insert an exponential affine transform exp(A+Bv) into the backward equation. Match constant and variance terms. Starting at A=B=0 gives A′=κθB and the Riccati equation below. Integrate it, then invert the transform at u and u−i for cash and asset probabilities.

$$B'=\tfrac12\xi^2 B^2+(i\rho\xi u-\kappa)B-\tfrac12(u^2+iu)$$

The two inversions share the transform. QuantLib gives an independent implementation. A fixed cutoff can leave bias even as node count increases. The small-root representation reduces cancellation.

[Run lesson 10](../notebooks/10_heston_fourier_pricing.ipynb)

**Check your reasoning** — Repeat at eight days and change the cutoff independently of node count.
