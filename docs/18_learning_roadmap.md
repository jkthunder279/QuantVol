# Learning roadmap

Start with payoff replication. At each step derive the displayed equation, run the notebook and change one input before proceeding. The simulated and historical examples are labelled in the lessons.

1. [What does the premium buy?](../notebooks/01_financial_options_basics.ipynb)
2. [How do we value a random payoff today?](../notebooks/02_black_scholes_derivation.ipynb)
3. [How many units offset a small price move?](../notebooks/03_option_greeks.ipynb)
4. [Where does the forward come from?](../notebooks/04_nse_market_data.ipynb)
5. [Which volatility matches the close?](../notebooks/05_implied_volatility.ipynb)
6. [How does implied risk vary by strike and expiry?](../notebooks/06_volatility_surfaces.ipynb)
7. [How can a continuous path be simulated?](../notebooks/07_brownian_motion_and_gbm.ipynb)
8. [How noisy is a simulated price?](../notebooks/08_monte_carlo_simulation.ipynb)
9. [Why model variance separately?](../notebooks/09_heston_model.ipynb)
10. [How do we integrate out stochastic variance?](../notebooks/10_heston_fourier_pricing.ipynb)
11. [Can one parameter vector explain many contracts?](../notebooks/11_heston_calibration.ipynb)
12. [How do we create training labels without future quotes?](../notebooks/12_synthetic_dataset_generation.ipynb)
13. [How does a network learn the volatility map?](../notebooks/13_neural_network_training.ipynb)
14. [Can local pricing rules shape learning?](../notebooks/14_arbitrage_aware_learning.ipynb)
15. [When does a fast approximation solve the wrong problem?](../notebooks/15_neural_calibration.ipynb)
16. [Does a locally accurate delta control terminal losses?](../notebooks/16_dynamic_hedging.ipynb)
17. [Which computation benefits from native code?](../notebooks/17_performance_benchmarks.ipynb)
18. [How much can we infer from a single trading date?](../notebooks/18_research_results.ipynb)