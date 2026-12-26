"""Load a frozen local study without replacing a global model."""

import json
from pathlib import Path

import numpy as np
import torch

from .neural import Net
from .synthetic import FEATURES


class ScaledNet(Net):
    def forward(self, x):
        return x[:, 0].sqrt() * super().forward(x)


def available():
    for folder in sorted(Path("experiments").glob("scaled-*"), reverse=True):
        try:
            config = json.loads((folder / "config.json").read_text())
            if config["features"] != FEATURES or config["grid"][1] != [
                0.02,
                0.03,
                0.045,
                0.06,
            ]:
                continue
            if not np.array_equal(
                config["bounds"],
                [[0.003, 0.5, 0.005, 0.1, -0.95], [0.025, 5, 0.06, 1, 0.2]],
            ):
                continue
            if all((folder / f"s{s}-n1536-w0.pt").exists() for s in (42, 43)):
                return folder
        except (ValueError, OSError, KeyError, TypeError):
            continue
    return None


def local_fit(x, seed):
    root = available()
    if seed not in (42, 43) or root is None:
        raise ValueError("Local checkpoint unavailable")
    if x.empty or not (
        x.time_to_maturity.between(0.02, 0.06).all()
        and x.log_moneyness.abs().le(0.04).all()
    ):
        raise ValueError(
            "Sample exceeds local limits. Select one expiry within 8 to 21 days and absolute log moneyness up to 0.04, or choose a global model."
        )
    net = ScaledNet("mlp")
    net.load_state_dict(
        torch.load(root / f"s{seed}-n1536-w0.pt", weights_only=True, map_location="cpu")
    )
    bounds = json.loads((root / "config.json").read_text())["bounds"]
    return root.name, net.eval(), tuple(np.asarray(a) for a in bounds)
