# System architecture
```mermaid
flowchart LR
 Browser[React and Plotly] --> API[FastAPI]
 API --> Workflows
 CLI --> Workflows
 Workflows --> M[Market and surface]
 Workflows --> C[Calibration and hedging]
 C --> N[PyTorch IV]
 C --> H[Fourier and Black]
 N --> L[Validated synthetic labels]
 L --> H
 M --> H
 H -. regression tests .-> Q[QuantLib]
```
Pricing kernels do not import neural or HTTP modules. The optional native extension is exercised independently in benchmarks. Timings for calibration use NumPy Fourier throughout. Checkpoints include feature normalization. Jobs live in one API process and are lost on restart. Long computations belong in the local runner for persistence.