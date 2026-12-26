# neural surrogate

## How do we create training labels without future quotes?

Scale all monetary quantities by DF. The normalized call depends only on K/F, maturity and five Heston parameters. Each Sobol point defines a full surface. Compare two quadrature grids and invert only reliable prices. Shuffle complete parameter groups before splitting to avoid systematic Sobol patterns.

$$c=C/(DF),\quad K/F=e^k,\quad c= N(d_1)-e^kN(d_2)$$

Rejected wings matter. Prices close to intrinsic value can be accurate in price units but unstable in volatility units. Smoke data are for testing code paths only.

[Run lesson 12](../notebooks/12_synthetic_dataset_generation.ipynb)

**Check your reasoning** — Plot rejection rate by maturity and discuss distribution shift.

## How does a network learn the volatility map?

Subtract each training-feature mean and divide by training standard deviation. A multilayer network maps standardized features to one scalar. Softplus makes IV positive. AdamW updates weights from squared-error gradients. Keep the epoch with smallest validation MAE.

$$\mathcal L=n^{-1}\sum_i(\log(1+e^{f_\theta(x_i)})-\sigma_i)^2$$

This short fit teaches the update without replacing a research checkpoint. A falling training loss alone says nothing about generalization. Compare the separate validation curve in the dashboard.

[Run lesson 13](../notebooks/13_neural_network_training.ipynb)

**Check your reasoning** — Train with and without standardization under identical seeds.
