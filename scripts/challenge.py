"""Fresh off-grid synthetic test, gradient audit and repeated local calibration."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import qmc

from quantvol.calibration import calibrate
from quantvol.heston import reference
from quantvol.market import chain
from quantvol.neural import call, load
from quantvol.pricing import batch_iv
from scripts.focused import HI, LO, ScaledNet, recheck


def sample():
    u = qmc.Sobol(7, seed=815).random_base2(9)
    p = LO + u[:, :5] * (HI - LO)
    k = (u[:, 5] - 0.5) * 0.08
    days = 8 + (u[:, 6] * 14).astype(int)
    z = np.array(
        [reference(1.0, float(np.exp(a)), int(d), b) for a, d, b in zip(k, days, p)]
    )
    return np.column_stack([p, k, days / 365]), z


def run(root):
    out = Path("experiments") / time.strftime("challenge-%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir()
    x, z = sample()
    v = batch_iv(z, 1, np.exp(x[:, 5]), x[:, 6])
    mask = np.isfinite(v) & (v > 1e-6)
    np.savez(out / "reference.npz", x=x, z=z, iv=v)
    market = chain()
    assert (
        market.time_to_maturity.between(0.02, 0.06).all()
        and market.log_moneyness.abs().max() <= 0.04
    )
    p = json.loads((root / "classical.json").read_text())["parameters"]
    k = market.log_moneyness.values
    days = market.days_to_expiry.values
    t = days / 365

    def ref(p):
        return np.array(
            [reference(1.0, float(np.exp(a)), int(b), p) for a, b in zip(k, days)]
        )

    jac = np.column_stack([(ref(p + h) - ref(p - h)) / 2e-6 for h in np.eye(5) * 1e-6])
    result = dict(run=root.name, valid_iv=int(mask.sum()), seed=815, models={})
    nets = {"v2": load()}
    for seed in [42, 43]:
        m = ScaledNet("mlp")
        m.load_state_dict(
            torch.load(
                root / f"s{seed}-n1536-w0.pt", weights_only=True, map_location="cpu"
            )
        )
        nets[str(seed)] = m.eval()
    for name, m in nets.items():
        features = torch.tensor(x, dtype=torch.float32)
        with torch.no_grad():
            y = m(features)
            price = call(features[:, 5], features[:, 6], y).numpy()
        a = torch.tensor(
            np.column_stack([np.tile(p, (len(k), 1)), k, t]),
            dtype=torch.float64,
            requires_grad=True,
        )
        import copy

        net = copy.deepcopy(m).double()
        grad = torch.autograd.grad(call(a[:, 5], a[:, 6], net(a)).sum(), a)[0].numpy()[
            :, :5
        ]
        stats = dict(
            price_mae=float(abs(price - z).mean()),
            iv_mae=float(abs(y.numpy() - v)[mask].mean()),
            relative_column_errors=(
                np.linalg.norm(grad - jac, axis=0) / np.linalg.norm(jac, axis=0)
            ).tolist(),
        )
        print(name, stats, flush=True)
        result["models"][name] = stats
    jobs = [("classical", None)] + [
        (mode, n) for mode in ["neural", "hybrid"] for n in ["42", "43"]
    ]
    runs = {}
    for i in range(6):
        for j in np.random.default_rng(100 + i).permutation(len(jobs)):
            mode, name = jobs[j]
            fit = calibrate(
                market, mode, network=nets.get(name), limits=(LO, HI), refined=True
            )
            if i:
                runs.setdefault(mode + str(name or ""), []).append(recheck(market, fit))
    for name, rows in runs.items():
        print(
            name,
            np.percentile([r["seconds"] for r in rows], [50, 95]),
            rows[0]["ql_test_rmse"],
            flush=True,
        )
    (out / "summary.json").write_text(json.dumps(dict(**result, runs=runs), indent=2))
    print(out)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
