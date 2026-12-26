# Installation and checks
Follow [Windows setup](../README.md). Verify the interpreter with python -V and confirm torch.cuda.is_available() before claiming GPU runs. The v2 pilot used CPU PyTorch. Later training used an isolated CUDA environment. Native compilation is optional. A missing libgomp-1.dll usually means the MinGW bin directory is absent from PATH.

In a separate experimental copy, run python -m scripts.diagnostics after training to generate bootstrap heatmaps, maturity checks, optimizer comparisons and fee stresses. Run python -m pytest -q for local checks. The real-data test skips without the private archive and native tests skip without a compiled extension. A green portable run alone cannot establish either result. API job IDs live in memory and should be polled at /api/jobs/{key}.
## Serve the built dashboard and API together

Use the repository root and an activated Python environment with requirements.txt installed. A clean source checkout needs Node 24 to build the frontend. The following PowerShell commands use the locked frontend dependencies.

    Push-Location frontend
    npm.cmd ci
    .\node_modules\.bin\tsc.cmd --noEmit
    .\node_modules\.bin\vite.cmd build
    Pop-Location
    python -m uvicorn quantvol.dashboard:app --host 127.0.0.1 --port 18000

In another terminal run the checks from the root.

    python -m scripts.check_deployment http://127.0.0.1:18000

Open [the dashboard](http://127.0.0.1:18000/) or [API docs](http://127.0.0.1:18000/docs). The verification fetches the entry page, JS and CSS, health and archive list. It prices the default one-year call with spot and strike 100, 20 percent volatility, 5 percent continuous rate and zero yield. The reference value is 10.4505835722. It also checks that selected private paths fail. Add --empty when verifying a source-only release with no dates. For the optional visual regression run, install Playwright for Node and Edge and use node scripts/dashboard_check.cjs --production in a prepared workspace with the December sample and checkpoints.

## Docker Compose on a Docker host

Stop any server already using the chosen port or select a different port. Compose mounts data, models and reports read-only. The image excludes these files. The optional experiments directory is excluded too, so experiment-only views need the workspace launch above. This is a local application without public authentication.

    $env:QUANTVOL_PORT="18000"
    docker compose config --quiet
    docker compose up --build --wait --wait-timeout 180
    python -m scripts.check_deployment http://127.0.0.1:18000
    docker compose down

The GitHub workflow uses a clean checkout, starts the same Compose stack and requires an empty archive list. Local host tests alone do not verify the Linux image or hosted runner.
