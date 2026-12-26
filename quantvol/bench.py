import os
import shutil
import statistics
import time
from pathlib import Path

import numpy as np

from .heston import HestonParameters, heston, nodes
from .neural import load, predict
from .pricing import black


def native():
    if os.name == "nt" and shutil.which("g++"):
        with os.add_dll_directory(str(Path(shutil.which("g++")).parent)):
            import qv_native
    else:
        import qv_native
    return qv_native


def benchmark(repeats=10):
    p = HestonParameters()
    k = np.linspace(0.8, 1.2, 128)
    u, w = nodes(192, 120)
    truth = heston(1, k, 1, p)

    def scalar():
        return [heston(1, i, 1, p) for i in k]

    runs = {"python_loop": scalar, "numpy": lambda: heston(1, k, 1, p)}
    try:
        lib = native()
        for n in [1, 4]:
            runs[f"cpp{n}"] = lambda n=n: lib.fourier(1, k, 1, p, u, w, n)
    except ImportError:
        pass
    if Path("models/mlp.pt").exists():
        model = load()
        runs["neural_cpu"] = lambda: black(1, k, 1, predict(model, p, np.log(k), 1))
    results = {}
    for key, fn in runs.items():
        fn()
        times = []
        for _ in range(repeats):
            s = time.perf_counter()
            a = fn()
            times.append(1000 * (time.perf_counter() - s))
        results[key] = dict(
            median_ms=statistics.median(times),
            p95_ms=float(np.percentile(times, 95)),
            max_error=float(abs(a - truth).max()),
            raw_ms=times,
        )
    return results
