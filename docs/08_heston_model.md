# heston model

## Why model variance separately?

Let instantaneous variance v move toward θ at speed κ. Its random increment scales with ξ√v. Combine two independent Gaussian shocks to obtain correlation ρ between return and variance shocks. Negative correlation can produce equity downside skew.

$$dv=\kappa(\theta-v)dt+\xi\sqrt v\,dW_v,\quad dW_s=\rho dW_v+\sqrt{1-\rho^2}dW_2$$

The Feller inequality 2κθ ≥ ξ² keeps the continuous variance away from zero for positive starts. Its failure does not invalidate pricing. QE matches conditional moments with a quadratic Gaussian or a mixture containing zero.

[Run lesson 9](../notebooks/09_heston_model.ipynb)

**Check your reasoning** — Compare full truncation Euler and QE near zero. Count negative raw Euler states.

## How do we integrate out stochastic variance?

For log return relative to the forward, insert an exponential affine transform exp(A+Bv) into the backward equation. Match constant and variance terms. Starting at A=B=0 gives A′=κθB and the Riccati equation below. Integrate it, then invert the transform at u and u−i for cash and asset probabilities.

$$B'=\tfrac12\xi^2 B^2+(i\rho\xi u-\kappa)B-\tfrac12(u^2+iu)$$

The two inversions share the transform. QuantLib gives an independent implementation. A fixed cutoff can leave bias even as node count increases. The small-root representation reduces cancellation.

[Run lesson 10](../notebooks/10_heston_fourier_pricing.ipynb)

**Check your reasoning** — Repeat at eight days and change the cutoff independently of node count.

## From the Riccati equation to code
Set \(h=\kappa-i\rho\xi u,\ d=\sqrt{h^2+\xi^2u(u+i)}\) with nonnegative real part. Write \(m=h-d=-\xi^2 u(u+i)/(h+d)\) and \(g=m/(h+d)\). Separating the two roots of the quadratic gives

$$B(T)=\frac{m(1-e^{-dT})}{\xi^2(1-ge^{-dT})},\quad A(T)=\frac{\kappa\theta}{\xi^2}\left[mT-2\log\frac{1-ge^{-dT}}{1-g}\right].$$

The transform of log terminal spot relative to its forward is \(\phi(u)=\exp(A+Bv_0)\). The implementation uses expm1 and log1p to preserve small differences. The principal square root and decaying exponential avoid the growing exponential representation. All quoted tests use κ > ρξ. The deterministic limit uses the average integrated variance \(\theta+(v_0-\theta)(1-e^{-\kappa T})/(\kappa T)\).

In the inversion, integrate the real part of \(e^{-iuk}[F\phi(u-i)-K\phi(u)]/(iu)\) over positive frequencies, divide by π, add half the forward intrinsic difference and discount. Shift by −i/2 for the Lewis check. Keep both the cutoff and node count under review.
