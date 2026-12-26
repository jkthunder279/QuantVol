"""Compare resident neural inference with synchronized identical FP32 inputs."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from quantvol.heston import heston
from quantvol.neural import call, load


@torch.inference_mode()
def main():
    result = dict(
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        rows=[],
    )
    for size in (128, 4096, 16384):
        x = torch.tensor(
            [[0.04, 2, 0.04, 0.3, -0.7, 0, 1]], dtype=torch.float32
        ).repeat(size, 1)
        x[:, 5] = torch.linspace(-0.18, 0.18, size)
        ref = np.concatenate(
            [
                heston(1, np.exp(a), 1)
                for a in np.array_split(
                    x[:, 5].numpy().astype(float), max(1, size // 512)
                )
            ]
        )
        for device in ["cpu", "cuda"] if result["gpu"] else ["cpu"]:
            model = load().to(device)
            z = x.to(device)

            def evaluate():
                price = call(z[:, 5], z[:, 6], model(z))
                if device == "cuda":
                    torch.cuda.synchronize()
                return price

            for _ in range(5):
                evaluate()
            times = []
            for _ in range(30):
                start = time.perf_counter()
                y = evaluate()
                times.append(1000 * (time.perf_counter() - start))
            row = dict(
                device=device,
                size=size,
                median_ms=float(np.median(times)),
                p95_ms=float(np.percentile(times, 95)),
                max_error=float(abs(y.cpu().numpy() - ref).max()),
            )
            print(row, flush=True)
            result["rows"].append(dict(**row, raw=times))
    path = Path("experiments") / time.strftime(
        "devices-%Y%m%dT%H%M%SZ.json", time.gmtime()
    )
    with path.open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
