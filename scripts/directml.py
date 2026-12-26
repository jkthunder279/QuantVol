"""Optional Windows ONNX benchmark. Includes device transfers. Reports provider placement."""

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from quantvol.neural import load


def session(path, provider, profile=False):
    opts = ort.SessionOptions()
    opts.enable_mem_pattern = False
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.intra_op_num_threads = 2
    opts.enable_profiling = profile
    opts.profile_file_prefix = str(path.with_suffix("")) + "-" + provider
    s = ort.InferenceSession(str(path), opts, providers=[provider])
    if provider not in s.get_providers():
        raise RuntimeError("Requested provider unavailable")
    s.disable_fallback()
    return s


def main():
    out = Path("experiments") / time.strftime("directml-%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir()
    m = load()
    providers = ["CPUExecutionProvider", "DmlExecutionProvider"]
    result = dict(
        version=ort.__version__, providers=ort.get_available_providers(), rows=[]
    )
    print(out, result, flush=True)
    for size in [128, 4096, 16384]:
        a = torch.tensor([[0.04, 2, 0.04, 0.3, -0.7, 0, 1]]).repeat(size, 1)
        a[:, 5] = torch.linspace(-0.18, 0.18, size)
        ref = m(a).detach().numpy()
        path = out / f"batch{size}.onnx"
        torch.onnx.export(
            m, (a,), str(path), input_names=["features"], opset_version=17, dynamo=False
        )
        batch = {"features": a.numpy()}
        for provider in providers:
            if provider not in result["providers"]:
                continue
            profile = session(path, provider, True)
            profile.run(None, batch)
            trace = json.loads(Path(profile.end_profiling()).read_text())
            ops = {}
            for event in trace:
                args = event.get("args", {})
                if args.get("provider"):
                    ops.setdefault(args["provider"], []).append(args.get("op_name"))
            del profile
            sess = session(path, provider)
            for _ in range(5):
                sess.run(None, batch)
            times = []
            for _ in range(30):
                start = time.perf_counter()
                y = sess.run(None, batch)[0]
                times.append(1000 * (time.perf_counter() - start))
            row = dict(
                size=size,
                provider=provider,
                ops=ops,
                max_iv_difference=float(abs(y - ref).max()),
                median_ms=float(np.median(times)),
                p95_ms=float(np.percentile(times, 95)),
            )
            print(row, flush=True)
            result["rows"].append(dict(**row, times=times))
            (out / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
