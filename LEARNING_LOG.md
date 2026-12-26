# QuantVol learning log

Work through the notebooks in order. Run from this repository with the local data and checkpoints. Figures are computed when executed. Rates and volatilities use decimals.

## 01 · What does the premium buy?

A European call gives the holder the choice to buy at strike K only at expiry. Exercise if the final underlying S exceeds K. Otherwise walk away. Subtract the premium carried to expiry to measure profit.

$$C_T=\max(S_T-K,0),\quad P_T=\max(K-S_T,0)$$

```python
K=26000; S=np.linspace(25500,26500,101)
c=np.maximum(S-K,0); p=np.maximum(K-S,0)
assert np.allclose(c-p,S-K)
plt.plot(S,c,label='Call'); plt.plot(S,p,label='Put');plt.legend()
print('Call break-even ignoring financing',K+180.45)
```

### Interpretation

The kink is at the strike. The December 23 call cost 180.45 points on December 15. Its premium moves break-even above the kink. This is a payoff diagram, not a forecast.

### Exercise

Discount the payoff difference to derive parity. How does the lot size affect profit?

**Next** — How do we value a random payoff today?

## 02 · How do we value a random payoff today?

Under risk-neutral geometric Brownian motion, write terminal spot as F times exp(−w²/2+wZ), where Z is standard normal and w is volatility times square root of years. Exercise requires Z above −d₂. Integrating the strike gives KN(d₂). Completing the square shifts the asset integral by w and gives FN(d₁). Multiply the difference by discount D.

$$d_1=\log(F/K)/w+w/2,\ d_2=d_1-w,\ C=D[FN(d_1)-KN(d_2)]$$

```python
from quantvol.pricing import bs
s=np.linspace(60,140,101)
for v in [.1,.2,.4]:plt.plot(s,bs(s,100,1,v,.05),label=str(v))
plt.legend();print(bs(100,100,1,.2,.05))
```

### Interpretation

Check the one-year call against 10.450583572. Greater dispersion raises the value of a convex payoff at unchanged forward. A common volatility across all strikes is a restrictive hypothesis.

### Exercise

Add a dividend yield and check put-call parity by hand.

**Next** — How many units offset a small price move?

## 03 · How many units offset a small price move?

Differentiate the Black value in spot. The two density terms cancel because the discounted strike density equals the dividend-adjusted spot density. Differentiate delta again using the normal density φ to obtain gamma. Taylor expansion leaves a second-order hedge error.

$$\Delta=e^{-qT}N(d_1),\quad\Gamma=e^{-qT}\phi(d_1)/(S\sigma\sqrt T)$$

```python
from quantvol.pricing import greeks,numerical
from quantvol.risk import autodiff
a=(100,100,1,.2,.05);print(greeks(*a),numerical(*a),autodiff(*a))
fig,axes=plt.subplots(2,2,figsize=(9,6),layout='constrained')
for i,ax in enumerate(axes.flat):
 z=list(a);z[i]=np.linspace(.4*a[i],1.6*a[i],101)
 ax.plot(z[i],greeks(*z)['gamma']);ax.set(xlabel=['Spot','Strike','Years','Volatility'][i],ylabel='Gamma')
```

### Interpretation

Compare analytic, central and automatic derivatives. A large gamma demands more frequent hedging. Annual theta measures calendar decay. Divide by 365 for a daily linear approximation. Divide vega and rho by 100 for percentage-point bumps.

### Exercise

Change to a put. Which second derivatives stay unchanged?

**Next** — Where does the forward come from?

## 04 · Where does the forward come from?

A long call and short put at the same strike replicate a forward payoff. Discount it, rearrange for F and estimate it separately for each expiry. Take the median across the nine nearest traded pairs to limit the effect of stale closing trades.

$$C-P=D(F-K)\Rightarrow F=K+(C-P)/D$$

```python
from quantvol.market import chain,ingest
ingest(); x=chain();g=x[x.days_to_expiry==8]
p=g.pivot(index='strike',columns='option_type',values='closing_price')
f=p.index+(p.CE-p.PE)/g.discount_factor.iloc[0]
plt.scatter(p.index,f);plt.axhline(g.forward_price.iloc[0]);print(p.loc[26000],g.forward_price.iloc[0])
```

### Interpretation

The 26,000 call and put closed at 180.45 and 108.75. The assumed 5.5% rate produces a pooled forward near 26,071.79. Scatter reflects inconsistent pair estimates. Missing bid and ask remain missing.

### Exercise

Recompute the median using five pairs and quantify the change in IV.

**Next** — Which volatility matches the close?

## 05 · Which volatility matches the close?

Hold F, strike K, T and D fixed. Subtract the observed premium from the Black price. Its derivative in volatility is vega, positive for an interior contract. Bracket a sign change, then try a tangent step and fall back to the midpoint when the step exits the bracket.

$$\sigma_{n+1}=\sigma_n-\frac{C(\sigma_n)-C_{obs}}{\mathrm{Vega}(\sigma_n)}$$

```python
from quantvol.pricing import black,implied
from quantvol.market import chain
g=chain().query('strike==26000 and days_to_expiry==8 and option_type=="CE"').iloc[0]
f=g.forward_price;d=g.discount_factor;t=8/365
v=implied(g.closing_price,f,26000,t,d);print(v,black(f,26000,t,.2,d))
u=np.linspace(.01,.3,100);plt.plot(u,black(f,26000,t,u,d)-g.closing_price);plt.axhline(0);plt.axvline(v)
```

### Interpretation

The root near 9.23% explains a price far below the 20% benchmark. In the wings tiny vega can turn a small price discrepancy into a very large IV discrepancy.

### Exercise

Perturb the close by one point. Compare the IV change with inverse vega.

**Next** — How does implied risk vary by strike and expiry?

## 06 · How does implied risk vary by strike and expiry?

Map strike to log distance k from the forward. Accumulated variance w is annual variance times years. SVI shifts the minimum using m, tilts with ρ and rounds the centre with s. Fit the five numbers to squared variance residuals, then differentiate prices numerically to check convexity.

$$w=a+b[\rho(k-m)+\sqrt{(k-m)^2+s^2}]$$

```python
from quantvol.surface import surfaces
from quantvol.market import chain
from quantvol.calibration import calibrate
x=chain(); curves=surfaces(x,calibrate(x)['parameters'])
for g in curves:
 plt.scatter(g['k'],g['market']);plt.plot(g['k'],g['svi'],label=str(g['days'])+'d');print(g['skew'],g['butterfly'])
plt.legend()
```

### Interpretation

A descending smile means lower strikes have higher IV. Discrete slope checks can miss violations between grid points. Limit interpolation to observed support.

### Exercise

Compare slice SVI with joint Heston. Which has more free parameters?

**Next** — How can a continuous path be simulated?

## 07 · How can a continuous path be simulated?

Independent Brownian increments have variance equal to elapsed time h. Multiply standard normals by √h and sum. Itô’s formula for log spot subtracts half the variance from drift. Exponentiating the sum gives an exact transition for constant coefficients.

$$S_{t+h}=S_t\exp[(r-q-\sigma^2/2)h+\sigma\sqrt{h}Z]$$

```python
from quantvol.simulation import gbm
for scheme in ['exact','euler','milstein']:
 w,s=gbm(100,1,.2,paths=1000,steps=32,scheme=scheme);plt.plot(s[:,0],label=scheme);print(s[-1].mean())
plt.legend()
```

### Interpretation

Reusing the same seed isolates discretization effects. Euler adds a linear shock. Milstein adds half the variance times the centred squared increment. Only the exponential update guarantees positive prices here.

### Exercise

Increase volatility and reduce steps until Euler produces a negative value.

**Next** — How noisy is a simulated price?

## 08 · How noisy is a simulated price?

Discount each payoff and take its sample mean. For independent samples the variance of that mean is sample variance divided by count. An antithetic pair shares a shock, so count pair averages. Randomized Sobol uncertainty comes from means across independent scrambles.

$$\widehat C=\bar Y,\quad SE=s_Y/\sqrt n$$

```python
from quantvol.simulation import monte
from quantvol.pricing import bs
for method in ['plain','antithetic','control','sobol']:
 rows=[monte(100,100,1,.2,paths=2**n,method=method) for n in range(10,17)]
 plt.loglog([a['paths'] for a in rows],[a['se'] for a in rows],label=method);print(method,rows[-1],bs(100,100,1,.2))
plt.legend()
```

### Interpretation

A control subtracts a correlated stock payoff with known mean. Its coefficient is estimated on an independent pilot. A single interval can miss the truth, especially with just 16 scrambles.

### Exercise

Repeat across seeds and estimate interval coverage.

**Next** — Why model variance separately?

## 09 · Why model variance separately?

Let instantaneous variance v move toward θ at speed κ. Its random increment scales with ξ√v. Combine two independent Gaussian shocks to obtain correlation ρ between return and variance shocks. Negative correlation can produce equity downside skew.

$$dv=\kappa(\theta-v)dt+\xi\sqrt v\,dW_v,\quad dW_s=\rho dW_v+\sqrt{1-\rho^2}dW_2$$

```python
from quantvol.simulation import paths_sv
from quantvol.heston import HestonParameters
for xi in [.2,.8]:
 p=HestonParameters(xi=xi);s,v=paths_sv(100,1,p);print(p.feller,v.min());plt.plot(v[:,0],label=str(xi))
plt.legend()
```

### Interpretation

The Feller inequality 2κθ ≥ ξ² keeps the continuous variance away from zero for positive starts. Its failure does not invalidate pricing. QE matches conditional moments with a quadratic Gaussian or a mixture containing zero.

### Exercise

Compare full truncation Euler and QE near zero. Count negative raw Euler states.

**Next** — How do we integrate out stochastic variance?

## 10 · How do we integrate out stochastic variance?

For log return relative to the forward, insert an exponential affine transform exp(A+Bv) into the backward equation. Match constant and variance terms. Starting at A=B=0 gives A′=κθB and the Riccati equation below. Integrate it, then invert the transform at u and u−i for cash and asset probabilities.

$$B'=\tfrac12\xi^2 B^2+(i\rho\xi u-\kappa)B-\tfrac12(u^2+iu)$$

```python
from quantvol.heston import heston,reference,HestonParameters
p=HestonParameters(); ref=reference(100.,100.,365,p);print(ref)
n=[32,64,128,192,320]
for method in ['prob','lewis']:
 plt.semilogy(n,[abs(heston(100,100,1,p,n=j,method=method)-ref) for j in n],label=method)
plt.legend()
```

### Interpretation

The two inversions share the transform. QuantLib gives an independent implementation. A fixed cutoff can leave bias even as node count increases. The small-root representation reduces cancellation.

### Exercise

Repeat at eight days and change the cutoff independently of node count.

**Next** — Can one parameter vector explain many contracts?

## 11 · Can one parameter vector explain many contracts?

Collect residuals between model prices and observed closes. Minimize their squared sum subject to parameter bounds. Locally the Jacobian maps a change in parameters to price changes. Small singular values reveal directions that barely move the observed prices.

$$\hat p=\arg\min_{p\in B}\sum_{i\in train}(C_i(p)-y_i)^2$$

```python
from quantvol.calibration import calibrate,baselines
from quantvol.market import chain
x=chain();a=calibrate(x);print(a['parameters'],a['condition'],a['test_rmse'],baselines(x)['flat']['test_rmse'])
plt.scatter(x.strike,a['residuals'],c=a['held_out']);plt.axhline(0)
```

### Interpretation

The held-out calls and puts share strikes. The forward uses the whole matched market, so the test measures conditional same-day fit. With two short maturities long-run parameters can be weakly identified.

### Exercise

Switch to hold='maturity'. Explain any large increase in error.

**Next** — How do we create training labels without future quotes?

## 12 · How do we create training labels without future quotes?

Scale all monetary quantities by DF. The normalized call depends only on K/F, maturity and five Heston parameters. Each Sobol point defines a full surface. Compare two quadrature grids and invert only reliable prices. Shuffle complete parameter groups before splitting to avoid systematic Sobol patterns.

$$c=C/(DF),\quad K/F=e^k,\quad c= N(d_1)-e^kN(d_2)$$

```python
import pandas as pd
from quantvol.synthetic import generate
x=pd.read_parquet(generate());print(x.groupby(['split','numerical_quality_flag']).size())
assert x.groupby('surface_id').split.nunique().max()==1
x.numerical_quality_flag.value_counts().plot.bar()
```

### Interpretation

Rejected wings matter. Prices close to intrinsic value can be accurate in price units but unstable in volatility units. Smoke data are for testing code paths only.

### Exercise

Plot rejection rate by maturity and discuss distribution shift.

**Next** — How does a network learn the volatility map?

## 13 · How does a network learn the volatility map?

Subtract each training-feature mean and divide by training standard deviation. A multilayer network maps standardized features to one scalar. Softplus makes IV positive. AdamW updates weights from squared-error gradients. Keep the epoch with smallest validation MAE.

$$\mathcal L=n^{-1}\sum_i(\log(1+e^{f_\theta(x_i)})-\sigma_i)^2$$

```python
import torch,pandas as pd
from quantvol.neural import Net,FEATURES
from quantvol.synthetic import generate
torch.manual_seed(42);df=pd.read_parquet(generate()).query('split=="train" and numerical_quality_flag=="ok"')
x=torch.tensor(df[FEATURES].values,dtype=torch.float32);y=torch.tensor(df.implied_volatility.values,dtype=torch.float32)
m=Net('mlp');m.mu.copy_(x.mean(0));m.scale.copy_(x.std(0));opt=torch.optim.AdamW(m.parameters());curve=[]
for _ in range(15):
 loss=(m(x)-y).square().mean();opt.zero_grad();loss.backward();opt.step();curve.append(loss.item())
plt.plot(curve);print(curve[-1])
```

### Interpretation

This short fit teaches the update without replacing a research checkpoint. A falling training loss alone says nothing about generalization. Compare the separate validation curve in the dashboard.

### Exercise

Train with and without standardization under identical seeds.

**Next** — Can local pricing rules shape learning?

## 14 · Can local pricing rules shape learning?

Convert predicted IV to normalized calls. A call spread payoff lies between zero and strike spacing, so its signed slope must be between −1 and 0. A butterfly is nonnegative, so successive slopes must increase. Penalize positive parts of violations plus falling total variance at fixed k.

$$s_i=(c_{i+1}-c_i)/(K_{i+1}-K_i),\quad -1\le s_i\le s_{i+1}\le0$$

```python
import torch
from quantvol.neural import load,violations
x=torch.tensor([[.04,2,.04,.3,-.7,k,.2] for k in np.linspace(-.19,.19,101)],dtype=torch.float32)
for name in ['mlp','constrained']:
 a=violations(load(name),x).detach().numpy();plt.plot(x[:,5],a.max(1),label=name);print(name,a.max())
plt.legend()
```

### Interpretation

Each perturbation holds the other features fixed. Log spacing implies unequal strike gaps. A soft penalty and a finite grid cannot establish global absence of arbitrage.

### Exercise

Move to high vol-of-vol and short expiry. Check sensitivity to the numerical threshold.

**Next** — When does a fast approximation solve the wrong problem?

## 15 · When does a fast approximation solve the wrong problem?

Replace the pricing function in the objective with the learned map. Even small approximation errors can attract an optimizer to a weakly identified region. Reinsert the resulting parameters into the Fourier engine. Hybrid fitting spends part of its budget refining under that engine.

$$RMSE=\sqrt{\sum_{i\in test}(C_i^{exact}(\hat p)-y_i)^2/n}$$

```python
from quantvol.calibration import calibrate
from quantvol.market import chain
x=chain();a=[calibrate(x,m) for m in ['classical','neural','hybrid']]
plt.bar([i['mode'] for i in a],[i['test_rmse'] for i in a]);print([(i['mode'],i['seconds'],i['test_rmse']) for i in a])
```

### Interpretation

Compare exact held-out errors before comparing latency. A solver can report successful termination even at economically poor parameters. This notebook shows a single run. Use E10 for repeated timings.

### Exercise

Repeat across three starting vectors and inspect bound hits.

**Next** — Does a locally accurate delta control terminal losses?

## 16 · Does a locally accurate delta control terminal losses?

Start with the premium for a short call. Finance the stock position from cash. Each rebalance debits the change in shares times spot and proportional fees. Accrue funding between dates, liquidate and pay the call holder at expiry.

$$B_i=B_{i-1}e^{rh}-S_i(\Delta_i-\Delta_{i-1})-cost_i$$

```python
from quantvol.hedging import hedge
for name in ['none','bs','heston','neural']:
 a=hedge(name,paths=64);plt.hist(a['pnl'],alpha=.35,label=name);print(name,a['rmse'],a['es'])
plt.legend()
```

### Interpretation

Identical seeds give common simulated paths. Heston delta holds variance fixed. Correlated volatility risk can make a minimum-variance hedge different. A simulated tradable stock is distinct from the NIFTY index.

### Exercise

Double costs and compare daily with every fourth step. Inspect the first path ledger.

**Next** — Which computation benefits from native code?

## 17 · Which computation benefits from native code?

Hold strike batch and precision fixed. Warm each engine before measuring repeated wall time. Divide reference median latency by candidate median. Compare with maximum absolute price difference to catch changes in the calculation.

$$speedup=t_{base}/t_{candidate}$$

```python
from quantvol.bench import benchmark
b=benchmark();print({k:v['max_error'] for k,v in b.items()})
plt.bar(list(b),[a['median_ms'] for a in b.values()]);plt.yscale('log');plt.xticks(rotation=30)
```

### Interpretation

For 128 strikes one transform can serve a whole maturity. Binding overhead matters for small workloads. The network is approximate and uses a different precision. Optional native rows require a local build.

### Exercise

Repeat with 16 and 1,024 strikes. Include warm-up and note the crossover.

**Next** — How much can we infer from a single trading date?

## 18 · How much can we infer from a single trading date?

Separate repeatability of runtime from uncertainty across financial regimes. For five repeated runs sort the latencies and take the middle value. A paired comparison on the same contracts removes sample differences but cannot establish future-day generalization.

$$\Delta_i=(C_i^A-y_i)^2-(C_i^B-y_i)^2$$

```python
import json
e=json.loads(Path('reports/latest.json').read_text())['results'];d=e['E10']['result']
a,b=[np.array(d[k]['runs'][0]['residuals']) for k in ['classical','neural']];mask=d['classical']['runs'][0]['held_out']
plt.bar(np.arange(sum(mask)),(a*a-b*b)[mask]);print({k:(v['median'],v['runs'][0]['test_rmse']) for k,v in d.items()})
```

### Interpretation

Positive bars favour the surrogate on that contract. The sign of the average is more informative than counting wins when outliers dominate. Verify the date and parameter bounds before interpreting the comparison.

### Exercise

Design a paired block bootstrap by trading date once enough dates exist.

**Next** — Revisit the research protocol when new dates arrive.

## 19 - Checkpoint verification, 23 December
A matching SHA-256 verifies the stored bytes. To check feature scaling too, evaluated load(kind) at (.04,2,.04,.3,-.7,0,1). MLP, residual, constrained and smoke IVs were .190758, .191239, .190758 and .239224 respectively. These are model predictions at K/F = exp(0) = 1. Loading successfully says nothing about inverse calibration accuracy. See PROGRESS for the isolated test commands and limitations.

## 20 / Why near-forward errors matter
See PROGRESS for commands and file names. The dashboard now separates maturity slices and shows the full residual trace. Market IV is decimal and total variance is IV squared times years. With two expiries, drawing a smooth surface through unobserved maturities implies extra assumptions.
The inverse audit compares three quantities at identical parameters. Network versus QuantLib isolates surrogate error. Fourier versus QuantLib isolates integration error. Repriced premium versus close measures fit. The largest 320-node discrepancy was 4.37 points, well below the 100.11-point network gap. At v0 up to .015, theta up to .02, maturity up to .04 and absolute log moneyness up to .04, 93 of 108 training candidates failed grid agreement. Broad synthetic MAE conceals this missing coverage. In the first focused run even zero flagged arbitrages accompanied bad fits. A near-zero IV map can pass local inequalities.

## 21 / Local approximation and generalization
The new ScaledNet predicts sqrt(v0) times a positive function. Dividing squared IV residual by v0 trains the corresponding ratio. For initial variance .01, initial volatility is .10, so an IV of .09 requires a ratio of .9. Scaling, learning rate and clipping changed together. The fresh 512-case test in scripts.challenge reduced IV MAE from 1.22925 percentage points to .09305 and .09355. Market RMSE varied from 1.940 to 2.338. Relative kappa derivative errors remained 9.77 and 1.81. A small price error can still distort a weakly identified parameter. See PROGRESS and RESEARCH for commands, failed runs and holdout limitations.

## 22 / Time, hedging and hardware
A warm start uses previous parameters to start a new optimization. Conditional transfer freezes them but updates forwards and discounts. Neither predicts tomorrow without information from tomorrow. The December 30 future basis on December 15 was 26108.7 minus 26027.3 = 81.4. A one-point settlement change on one lot would transfer 75 cash units. Without the next mark we cannot measure that gain. scripts.history rejects incomplete paths.
DirectML profiles verify placement of the fused network. Timing includes host transfers and excludes pricing and calibration. The 128-row ONNX CPU to DirectML ratio was about 1.31. End-to-end gains depend on repeated inference, optimization and numerical verification. The paper and progress log separate these scopes.

## 23 / Parameter recovery and execution granularity
A noise-free synthetic chain has known latent parameters. For each fitted parameter subtract the truth, divide by its allowed range and compute RMS over five entries. In 32 cases the frozen neural models achieved median normalized errors .2042 and .1249, despite convergence on every case. FP64 autograd differentiates the sum of row prices with respect to a separate parameter vector per row. Independence gives the full Jacobian without five extra perturbed calls. Errors remained .2044 and .1264. More accurate derivatives did not solve identification.
For one short 26000 call, initial cash was 180.45 x 75. Add 9.45 funding and 668.56 futures variation, subtract 13286.25 expiry payoff and 928.52 fees to obtain about -3.01. Fractional futures let the fit approach the hedge ratio continuously. Nearest whole lots instead produced -13242.23 under the same 2 bp cost assumption. The difference measures sensitivity to rounding on one observed path. See PROGRESS for run IDs and commands.

## 2026-12-24 | Archive, GPU, and hedge extension

Use Python 3.12 from the project root. Retain the local v2 snapshot. Never run scripts.reproduce in the original research tree because it writes baseline paths. For a fresh, authorized data workspace use the following sequence.

    python -m scripts.archive_bank --year
    python -m scripts.import_bank --wait 1000
    python -m scripts.import_daily experiments/special2025
    python -m scripts.annual experiments/scaled-20261223T164354Z --expected 249
    python -m scripts.history --start 2025-12-15 --hedge 2025-12-23 26000 2025-12-30 --cost 0.0002
    python -m scripts.monthly_hedges

Before import_daily, place only the [February 1 NSE ZIP](https://archives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_20250201_F_0000.csv.zip) in experiments/special2025. Verify SHA-256 525095eb4971385618e888e9087934bb18f6135c297794354b9c572874c76cbb. The [pinned public mirror](https://github.com/SantoshSrinivas79/NSE-FNO-Data-bank/tree/0e793a9aa7c0c6e0925cebfa90305ec9729ad11d/data/2025) supplies 248 weekday archives. Only the December 15 control and six December follow-up files were cross-checked byte for byte. Calendar references include NSE circulars CMTR65587 and FAOP65730 and the October 21 Muhurat file. Keep raw data, weights, private manifests and GPU packages outside version control. The annual command needs the local restricted-domain checkpoints for both seeds.

We used an isolated Torch 2.6.0+cu124 install with experiments/cuda124 first on PYTHONPATH for python -m scripts.device_check and python -m scripts.cuda_replica experiments/scaled-20261223T164354Z. The RTX 3050 Laptop completed 24 epochs in 35.166 seconds. IV MAE was 0.090204 percentage points with zero flags in 70,308 sampled checks. QuantLib RMSE on the tuning date was 1.9522 points. Finite checks cannot guarantee arbitrage freedom.

The first session of each month determines the earliest clean call expiry 8 to 14 days ahead, then the nearest strike to spot and first traded future lasting through expiry. The daily ledger accrues cash at 5.5 percent continuously, adds previous holdings times futures price changes and lot size, deducts proportional fees on turnover, then pays the option payoff at expiry. In hedges-20261224T035109Z, 11 of 12 paths passed. The April 7 parity flag excluded April. At 2 bp daily rebalancing, fractional and whole-lot median terminal cash were INR 1402.35 and 451.15. Worst results were -23019.12 and -40152.46. At 10 bp both medians became negative. These simulated hedges omit execution slippage, rolls and margin funding. Selection on data quality may omit stressed markets.

Files include scripts/archive_bank.py, import_bank.py, import_daily.py, annual.py, monthly_hedges.py, history.py, cuda_replica.py, quantvol/market.py, api.py, local.py, frontend/src.tsx and tests/test_research_extension.py. The isolated pytest suite passed 49 tests. Ruff check quantvol tests scripts and mypy --ignore-missing-imports quantvol passed after formatting three legacy scripts and annotating the API. Frontend tsc --noEmit and vite build passed with large bundle warnings. HTTP returned 249 dates and rejected the out-of-range December 16 local request. Next, assess solver failures and validate the report.

## 2026-12-24 | Completed 2025 study and solver audit

Run python -m scripts.annual experiments/scaled-20261223T164354Z --expected 249. The authoritative run is annual-20261224T034857Z. The earlier annual-20261224T034532Z excluded the budget Saturday and is preserved for audit. All 249 dates matched the corrected calendar. Of these, 142 met the local domain. Median daily held-out RMSE was 3.280646 points and p95 was 8.850114 across all dates. The prior successful vector applied to current forwards gave median 8.782838 across all contracts on available transfers. Different evaluation sets preclude a paired claim.

The cached Fourier phase exp(-iu log(K/F)) depends only on the contract and grid. Duplicate strikes share this factor. Tests compared both call and put prices with the original integrator. Direct least squares converged on 236 dates. python -m scripts.budget_check experiments/annual-20261224T034532Z saved budget-20261224T035201Z. Confirmed the same 13 failures and original scores in the full study. All repeats converged at budget 320 versus 80, absolute test changes below 0.0014. No substitution in published metrics.

First sessions for January, February, May, August and September were outside the local domain. On seven eligible first sessions QuantLib median held-out RMSE was 3.066 classical, 3.425 seed 42, 3.481 seed 43. On five eligible sessions after Dec 15 it was 3.739, 3.850, 3.718. Hybrid all-stage convergence was only 3/5 and 2/5 on the later sample. No prospective superiority established.

Updated scripts/annual.py, scripts/budget_check.py, frontend/src.tsx and paper/quantvol_2025.tex. Built output/pdf/quantvol_2025.pdf via experiments/tex-tool/tectonic.exe --untrusted --only-cached --keep-logs --outdir output/pdf paper/quantvol_2025.tex. Rendered with pdftoppm and checked key figures with pypdf. Five pages after layout revision. Nonfatal Fontconfig warning. API diagnostics returned 249 scored dates. UI rebuild passed, visual recheck of all 12 pages after changes remains outstanding. Next, address restricted domain and hybrid failures, run expanded arbitrage penalty comparisons, test independent years, and verify clean-room installation before public release.

## 24 December 2026 | Independent data and installation checks

QV-03 and QV-04 are under test. scripts/focused.py now accepts custom strikes, maturities and probe limits. python -m scripts.wide with isolated CUDA produced 225577 usable labels from 258048 candidate rows under wide-20261224T040208Z. The full 2025 sample spans 8 to 47 days and maximum absolute log-moneyness 0.091881. The wider synthetic grid spans 0.02 to 0.13 years and +/-0.10. Six first Wednesdays in January through June 2026 were downloaded with curl.exe from archives.nseindia.com/content/fo and validated by scripts.import_daily in experiments/holdout26. configs/holdout26.json pins hashes. All six dates are outside the range selection sample.

QV-06 review found a test timing issue. A 300 ms debounce delayed chart requests. scripts/dashboard_check.cjs now waits for charts and compares headings after stripping numeric prefixes. Desktop captures in ui-1798085146004 show all 12 pages, including calibration and volatility surface. No dashboard-width overflow. Verify final assertions after the research update.

QV-07 resolved for the Windows Python environment. uv venv and uv pip install --offline -r requirements-win-py312.lock installed 87 packages into clean-83256e2e-566b-4321-ba39-1f9801a6c252. Six fixture setup errors arose from temporary-directory access. Setting TMP and TEMP to the isolated folder and using a unique pytest --basetemp resolved them. python -m pytest -q -rs passed 45 tests, skipping three private-data tests and one native build test. CI now checks scripts and mypy. Hosted CI remains unexecuted.

QV-08 open. April 1, 2026 hit all five local parameter limits in direct calibration with 165.95 points held-out error. Test wider Heston parameter bounds and exact refinement without changing the primary holdout.

## 2026-12-24 | Wide contracts, separate 2026 sessions and financial constraints

The research log in PROBLEMS.md tracks failures and fixes. The six-page paper is paper/quantvol_2026.tex with compiled output in output/pdf/quantvol_2026.pdf. See docs/validation_2026.json for machine-readable results and checkpoint fingerprints. Original v2 artifacts are unchanged.

### Reproduction from the project root
Use the 249-date archive described in the 2025 section. Run the commands below, replacing each dollar-prefixed variable with the new directory printed by its preceding command. The hashes in configs/holdout26.json identify the first Wednesday in each month from January to June. The importer checks the six official NSE files in experiments/holdout26 without adding them to the 2025 market selector.

    python -m scripts.holdout
    python -m scripts.wide
    python -m scripts.wide_eval $wide
    python -m scripts.refine $scores
    python -m scripts.bounds_check
    python -m scripts.collocation $wide
    python -m scripts.hard_probes $wide
    python -m scripts.hard_probes $wide --stress
    python -m scripts.wide_eval $wide --weights $stress64
    python -m scripts.confirm_grid $stress64

The wide run used isolated Torch 2.6.0+cu124 on a laptop RTX 3050. Use the CPU environment for evaluation and follow-ups. Hardware and package differences can affect results. In wide-20261224T040208Z, generation and parquet writing took about 56 seconds from file timestamps. Four 24-epoch GPU fits took 54.82, 199.79, 41.23 and 161.64 seconds, roughly 513 seconds total including generation. These concurrent-workload times exclude downstream experiments.

### Baseline and follow-ups
scores-20261224T040627Z includes 90 fits over 18 dates. All converged. Every fifth strike is withheld by expiry. For each returned parameter vector the square root of mean squared QuantLib price residuals measures error on held-out contracts. The 2025 monthly medians were 3.336 direct and 3.496 or 3.348 neural. The corresponding six 2026 medians were 4.746 and 5.621 or 5.486. These are same-day fits. Only the primary analysis treats the six 2026 dates as a new sample.

refine-20261224T040753Z used full variance bounds and 320 evaluations from cold, local direct and two seed 42 neural starts. All 72 exact refinements converged. The six-session median was 3.960 points for all four methods to three decimals. bounds-20261224T041136Z isolated bound sensitivity at both budgets. The restricted box excludes high initial variance. Broad estimation removed much of the March and April error. Fit quality remains regime dependent.

A positive penalty on ordinary training coordinates left 18 and 29 flags per 156416 probes. collocation-20261224T040831Z and mined-20261224T041111Z also failed to reduce counts against equal-step controls. In stress64-20261224T041337Z, 1024 independent Sobol draws transformed by squared sine emphasized parameter limits. On 128 difficult probes, the loss added 10 times the mean of the 32 largest squared violation sums to scaled IV prediction loss. Call slopes use actual strike spacing. Decreasing call slopes across adjacent intervals indicate convexity violations. Total variance must be nondecreasing across maturity under fixed log-forward moneyness assumptions.

After 120 updates, controls flagged 16 and 30 test probes. Both constrained models flagged zero. Independent confirm-20261224T041448Z used 512 fresh surfaces. Each control flagged two surfaces with 10 and 9 total flags. Neither constrained model flagged any. IV MAE in percentage points rose from 0.07209 to 0.07305 and from 0.06992 to 0.07452. Exploratory scores-20261224T041358Z gave constrained median 2026 RMSE of 5.683 and 5.301. No guarantee of global arbitrage freedom or general speed benefit follows. No checkpoint was promoted.

### Verification and next steps
Changes span scripts/wide.py, wide_eval.py, holdout.py, refine.py, bounds_check.py, collocation.py, hard_probes.py, confirm_grid.py, focused.py and dashboard_check.cjs, tests/test_wide.py, conftest.py, test_pipeline.py, test_continuation.py, frontend/src.tsx and the CI workflow. Commands included python -m pytest -q, ruff check quantvol tests scripts, mypy --ignore-missing-imports quantvol, tsc --noEmit and vite build. All 53 local tests passed, with one Starlette warning. Clean Windows install passed 49 with four skips for the optional native extension and private archives. Large Plotly bundle warning remains. Run node scripts/dashboard_check.cjs with Playwright, Edge and both servers installed and running, then repeat with --mobile. Both passed. The Tectonic build used --untrusted --only-cached --keep-logs --outdir output/pdf and produced a nonfatal Fontconfig warning. Inspected all pages rendered with pdftoppm. Further validation needs a frozen high-variance model tested on unseen dates. Docker and hosted CI remain unverified.

## QV-07 | Local source release validation on 24 December 2026
Created output/QuantVol-source-20261224.zip from 125 allowlisted files with notebook output cells cleared in the copy. SHA-256 97fba7c2d28eaabffd2fe1c16eb2462ccb8328de6598666b2c7b7b22e85abf37. Python zipfile.testzip passed. Extracted into the fresh Windows environment and ran python -m pytest -q -rs with a unique temporary folder and no project PYTHONPATH. 49 passed and four optional tests skipped. This packaging phase made no mathematical changes. No upload or Git publication. Next verify Docker and hosted CI when available.

## 24 December 2026 | QV-10 higher-variance benchmark and QV-11 deployment checks

The earlier fit capped initial variance at 0.025 and long-run variance at 0.06. scripts/broad.py now generates both with log-uniform Sobol coordinates up to 0.16. scripts/focused.py accepts an explicit parameter design and retains legacy defaults. CUDA training in broad-20261224T042130Z admitted 229575 of 258048 labels. Generation took 23.22 seconds. The two 24-epoch fits took 20.89 and 17.57 seconds. Used python -m scripts.broad with isolated CUDA. The preselected dates are the second Wednesdays of July through December 2024. Six official NSE downloads via curl.exe were validated using scripts.holdout.stage and pinned in configs/holdout24.json. The protocol is stored in design.json. Prior 2026 data is for diagnosis only.

No docker or podman executable, installed WSL distribution or Git remote was found. Added a Docker build and container endpoint checks to .github/workflows/test.yml and selected CPU Torch for Dockerfile. Hosted checks require a runner. No remote publication or system-wide installation.

### QV-12 | Frozen primary failed the accuracy threshold

scripts.broad_eval on broad-20261224T042130Z produced eval24-20261224T042303Z and --prior eval26-20261224T042334Z. The primary seed 42 median was 4.967 points in 86.23 ms versus direct 3.853 points in 156.28 ms. Both hybrid seeds exhausted the 80-evaluation exact stage on 13 November. The primary result remains negative. Before collecting further data, fixed configs/refinement.json to use a 12-evaluation warm start and 148 exact evaluations on fourth Tuesdays of July to December 2024. These are separate dates within the same six months. Report convergence, accuracy and paired time ratios. Existing hybrid defaults stay unchanged.

## 24 December 2026 | Broader calibration and short warm starts

The latest seven-page report is paper/quantvol_broad.tex, locally compiled to output/pdf/quantvol_broad.pdf. docs/broad_results.json contains 300 timed trials plus manifests and model fingerprints. All new artifacts remain separate from v2.

### Reproduce
Use Python 3.12 with the pinned project environment. For the first command only, the recorded training run prepended experiments/cuda124 to PYTHONPATH. Substitute the new run directory printed by the first command for $broad. Evaluation downloads only the authorized, pinned 2024 and 2026 NSE files through scripts/holdout.py if missing. Existing mismatched editions fail validation. Use a fresh experiments tree for a clean reproduction.

    python -m scripts.broad
    python -m scripts.broad_eval $broad
    python -m scripts.broad_eval $broad --prior
    python -m scripts.broad_eval $broad --short
    python -m scripts.broad_eval $broad --short

The project used broad-20261224T042130Z, eval24-20261224T042303Z and eval26-20261224T042334Z. The variance transform is low times (high / low) raised to a uniform Sobol coordinate. This retains small variances and covers values through 0.16. The same-day test holds out every fifth strike and independently prices the fitted vector with QuantLib. Seeds 42 and 43 had synthetic IV MAE 0.12287 and 0.11585 percentage points, with 8 and 6 flags per 156416 checks. These broad models were trained without penalties.

### QV-10 | Primary criterion failed
On six second Wednesdays of July through December 2024, seed 42 median RMSE was 4.96668 versus 3.85329 direct. Respective median calibration times were 86.23 and 156.28 ms. The 5 percent accuracy tolerance was missed. On the previously examined first half of 2026, the broad seed 42 improved March and April errors to 15.189 and 5.576 points, but its median across six dates was 6.186 versus direct 3.960. The comparison is retrospective. The broader model was not promoted.

### QV-12 | Follow-up passed on six new dates with mixed paired timings
The prior equal split exhausted exact refinement on November 13. quantvol/calibration.py now accepts optional warm_budget, preserving the original equal split by default. configs/refinement.json fixed a cap of 12 neural and 148 exact evaluations before collecting six fourth Tuesdays in the same months. configs/tuesday24.json and configs/holdout24.json pin the two samples. For each method, five warmed timings per date were reduced to their median before taking the median over dates. Timings include optimizer setup, exact diagnostics and residuals. They exclude model loading and external QuantLib scoring.

In evalshort-20261224T103524Z, concurrent with local build activity, direct and hybrid medians were 466.13 and 410.89 ms with four faster hybrid dates. In evalshort-20261224T103703Z after the build they were 568.14 and 495.29 ms with three faster hybrid dates. Both had median RMSE 4.49359 points. Each run completed all 30 hybrid exact stages. All neural warm starts stopped at their cap. Paired ratios vary by date and the repeat used the same observations. No general speed advantage is established.

Retrospective retry-20261224T103837Z used calibrate with mode hybrid, warm_budget 12, refined, cache_phases and autodiff enabled. Both November 13 failures converged at budget 160. January 7, 2026 seed 43 required a separate retry at 320 to converge, scoring 3.843508. No primary score was replaced. Next, test frozen settings over independent market regimes before deployment.

### QV-11 | Local checks complete, container and remote execution pending
New tests in tests/test_broad.py cover parameter sampling, stage budget errors, missing dates, convergence and timing criteria. python -m pytest -q passed 59, with one Starlette deprecation warning. Ruff check quantvol scripts tests and mypy --ignore-missing-imports quantvol passed. CMake with Ninja, GCC 15.2 and OpenMP rebuilt the native module in an isolated copy. The intermediate suite there passed 50 with three private data skips. npm ci --offline --no-audit --no-fund installed 45 packages after cache permission was available. tsc --noEmit and vite build passed, retaining the large Plotly chunk warning. Tectonic --untrusted --only-cached --keep-logs --outdir output/pdf paper/quantvol_broad.tex compiled with a Fontconfig warning. Poppler and pypdf checks passed. All 13 baseline file hashes and the original archive still match.

The Dockerfile uses the CPU Torch index. The GitHub workflow now checks Compose, builds the image and tests health and empty dates when a runner is available. No Docker engine, WSL distribution or connected Git remote was available locally. Workflow and Compose YAML were parsed locally only. No publication took place. Run python -m scripts.source_package for a new source ZIP without private datasets, model weights or notebook outputs.

### QV-11 release verification
python -m scripts.source_package produced output/QuantVol-source-20261224T104009Z.zip with 134 files. SHA-256 49761c3192d3bb0af3742f44e275b03f8d913719dee034dc6bde4f99731774f4. ZIP integrity and private-directory exclusion checks passed. Extracted release with PYTHONPATH cleared passed 55 tests and skipped three requiring local archives and one requiring the optional native build. Existing v2 artifacts remain unchanged. Docker and hosted CI are still pending.

## QV-13 | Single-server deployment and release review

The earlier container served only API routes. Added quantvol/dashboard.py to serve the built React index and assets alongside the API. Dockerfile now builds the frontend in a separate Node stage and runs Python as a non-root user. .dockerignore and explicit COPY paths exclude private archives. docker-compose.yml supports a local port override and read-only data mounts. .github/workflows/test.yml now starts the Compose stack and runs scripts/check_deployment.py with --empty. tests/test_deployment.py covers error paths, loopback binding and read-only mounts. scripts/dashboard_check.cjs accepts --production. Updated README.md and docs/15, 16, 17 and 21. No training changes.

The host run used python -m uvicorn quantvol.dashboard:app --host 127.0.0.1 --port 18000, python -m scripts.check_deployment http://127.0.0.1:18000 and node scripts/dashboard_check.cjs --production. Both the temporary empty workspace and normal workspace passed HTTP checks. They returned 0 and 249 dates respectively. For spot and strike 100, one year, volatility 20 percent and continuous rate 5 percent, the Black-Scholes call S N(d1) minus K exp(-rT) N(d2) evaluated to 10.450583572185584. Both assets loaded and four private paths returned 404. All twelve views passed in ui-1798128186938. python -m pytest -q passed 61 tests with one dependency deprecation warning. Ruff and mypy passed. All 13 protected hashes and the original archive hash matched.

Host deployment verified. No Docker engine or Git remote is available. Actual image and hosted CI remain open. No external upload or release occurred. Use docs/17_installation_and_usage.md for the remaining runner checks.
QV-13 release check. output/QuantVol-source-20261224T160453Z.zip contained 138 files. Verified SHA-256 b49c65da0e5028c14e65107690dbac38cce1ed0374d37a7e2dbcede29e350fb0, ZIP integrity and exclusion of private directories. Extracted clean release passed 57 tests with three archive and one native-extension skip.

## QV-14 | GitHub release preparation, 26 December 2026

The local project includes a private project brief, market files and checkpoints. The publication copy uses scripts/source_package.py to select technical sources, anonymized research records, documentation and the compiled report. Notebook cells are cleared in the copy. Added docs/latency.svg and scripts/verify_results.py. The standard-library check groups trials by date, takes medians within date and then across dates, and checks every published comparison against the declared accuracy, latency and final convergence rules. Running python -I scripts/verify_results.py reproduced 300 trials and three of six faster dates in the hybrid repeat. The primary neural criterion still failed. No re-estimation or checkpoint updates were performed.

## QV-15 | Public repository and hosted checks, 26 December 2026

The previously unavailable container environment was supplied by GitHub Actions after publication to [jkthunder279/QuantVol](https://github.com/jkthunder279/QuantVol). The [verified run](https://github.com/jkthunder279/QuantVol/actions/runs/51902973856) on commit 86417ad completed both jobs successfully. The Python job reproduced all 300 trials, compiled the C++ module, passed Ruff and mypy, ran 60 tests with three private-archive skips and one warning, and built the React frontend. The local workspace passed all 63 tests. The isolated source release passed 59 tests with four skips before the optional native build.

The container job validated Compose, built and started the image and ran python -m scripts.check_deployment with --empty. It loaded both frontend assets, returned zero market dates and priced the reference call at 10.450583572185584. This matches the analytical check in QV-13. Deployment verification does not change the original research results. QV-07, QV-11 and QV-13 are closed for the hosted build. Local Docker Desktop was not installed. Rerun the workflow when dependencies or deployment files change.

## QV-16 | GitHub Actions runtime warning, 26 December 2026

The hosted checks passed on 5c79a18, but GitHub warned that older actions required a runtime fallback. Verified the Node 24 runtime in each official action manifest and pinned checkout, setup-python and setup-node to full release commit IDs in .github/workflows/test.yml. The test commands, inputs and research results remain unchanged. The live badge on the README reports the latest check status.

### QV-16 verification receipt
Public main at https://github.com/jkthunder279/QuantVol is commit 579f31ed5ea37aff0a7ae8a0353af3dbcc65333e. Hosted run https://github.com/jkthunder279/QuantVol/actions/runs/51903799974 passed the Python, native, frontend and Docker Compose checks without the previous runtime annotation. The curated checkout is output/github/QuantVol. The 140 tracked files matched output/QuantVol-source-20261226T053534Z.zip with SHA-256 749d66a8f2abdcc574e86ce278fa0d81561515de63347f823bfff55600df4c17. The main branch bundle is output/QuantVol-579f31e.bundle. All protected hashes matched. No raw market archive, private model weights or personal project brief was published.

## Frozen July to December 2026 validation and public dashboard

The protocol in configs/later26_plan.json retained the seed 42 checkpoint, 12 warm-start evaluations, 148 exact evaluations and five repetitions. Six first Wednesdays were chosen before looking at the new market chains. Each archive came from the NSE derivatives archive and was verified by date and checksum (configs/later26.json). Running python -m scripts.broad_eval experiments/broad-20261224T042130Z --later produced evallater26-20261226T132616Z. The checkpoint fingerprint matched the original experiment. All six samples met the contract limits.

Across 60 timed fits the direct and hybrid median QuantLib RMSE values were 2.99352633 and 2.99352659. Median times were 384.60 and 422.14 ms. The hybrid won on 4/6 paired dates. Final-stage success counts out of 30 were 25 direct and 25 hybrid. The frozen criterion failed and all trials remain included. Each score takes the root mean square over withheld strike residuals. Timing is aggregated within each date and then over dates. Results depend on these six historical sessions and this computer.

docs/index.html and docs/studies.js let readers select studies and candidates and inspect date-level results using aggregate JSON on GitHub Pages. The hosted view reads published measurements. Live Python pricing and simulations are available through the Docker application. Verify the records with python -I scripts/verify_results.py.
