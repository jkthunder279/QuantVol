"""IV surrogates with differentiable Black and local no-arbitrage penalties."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .synthetic import FEATURES, generate

torch.set_num_threads(2)


class Net(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.register_buffer("mu", torch.zeros(7))
        self.register_buffer("scale", torch.ones(7))
        self.first = nn.Sequential(nn.Linear(7, 128), nn.SiLU())
        self.body = nn.Sequential(
            nn.Linear(128, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
        )
        self.last = nn.Sequential(nn.SiLU(), nn.Linear(128, 1), nn.Softplus())
        self.residual = kind == "residual"

    def forward(self, x):
        h = self.first((x - self.mu) / self.scale)
        return self.last(self.body(h) + (h if self.residual else 0)).flatten()


def call(k, t, v):
    w = v * t.sqrt()
    a = -k / w + w / 2
    return torch.special.ndtr(a) - k.exp() * torch.special.ndtr(a - w)


def violations(model, x):
    def value(d=0.0, dt=0.0):
        z = x.clone()
        z[:, 5] += d
        z[:, 6] += dt
        v = model(z)
        return call(z[:, 5], z[:, 6], v), v * v * z[:, 6]

    c, w = value()
    lower, _ = value(-0.01)
    r, _ = value(0.01)
    _, later = value(dt=0.01)
    K = x[:, 5].exp()
    left = (c - lower) / (K * (1 - np.exp(-0.01)))
    right = (r - c) / (K * np.expm1(0.01))
    return torch.stack(
        [right, -1 - left, left - right, (w - later) / 0.01, (1 - K).relu() - c, c - 1],
        1,
    ).relu()


def load(kind="mlp"):
    a = torch.load(f"models/{kind}.pt", weights_only=True, map_location="cpu")
    m = Net(kind)
    m.load_state_dict(a["weights"])
    return m.eval()


def train(kind="mlp", size="smoke", epochs=30, weight=0.1, seed=42, device=None):
    import time

    start = time.perf_counter()
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    root = generate(size, seed)
    df = pd.read_parquet(root).query("numerical_quality_flag=='ok'")

    def data(split):
        g = df[df.split == split]
        return tuple(
            torch.tensor(a, dtype=torch.float32, device=device)
            for a in (g[FEATURES].values, g.implied_volatility.values)
        )

    x, y = data("train")
    vx, vy = data("validation")
    model = Net(kind).to(device)
    model.mu.copy_(x.mean(0))
    model.scale.copy_(x.std(0))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    history = []
    best = float("inf")
    wait = 0
    for epoch in range(epochs):
        for idx in torch.randperm(len(x), device=device).split(1024):
            z = x[idx]
            loss = (model(z) - y[idx]).square().mean()
            if kind == "constrained":
                loss = loss + weight * violations(model, z[:256]).square().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
        scheduler.step()
        with torch.no_grad():
            val = float((model(vx) - vy).abs().mean())
            history.append([float((model(x[:4096]) - y[:4096]).abs().mean()), val])
        wait += 1
        if val < best:
            best = val
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        if wait >= 10:
            break
    model.load_state_dict(state)
    metrics = {}
    with torch.no_grad():
        for split in ["test", "ood"]:
            z, target = data(split)
            v = model(z)
            k, t = z[:, 5], z[:, 6]
            grid = torch.cartesian_prod(
                torch.linspace(-0.19, 0.19, 61, device=device),
                torch.linspace(0.021, 1.98, 20, device=device),
            )
            checks = torch.cat(
                [
                    violations(model, torch.cat([p.expand(len(grid), 5), grid], 1))
                    for p in z[:, :5].unique(dim=0)
                ]
            )
            metrics[split] = dict(
                iv_mae=float((v - target).abs().mean()),
                price_mae=float((call(k, t, v) - call(k, t, target)).abs().mean()),
                frequency=float((checks.max(1).values > 1e-5).float().mean()),
                worst=float(checks.max()),
                mean_violation=float(checks.mean()),
                pairs=torch.stack([target[:100], v[:100]], 1).tolist(),
            )
    info = dict(
        kind=kind,
        dataset=str(root),
        features=FEATURES,
        train_rows=len(x),
        seed=seed,
        weight=weight,
        epochs=epochs,
        history=history,
        metrics=metrics,
        device=device,
        seconds=time.perf_counter() - start,
    )
    Path("models").mkdir(exist_ok=True)
    torch.save(dict(weights=state, **info), f"models/{kind}.pt")
    import json

    Path(f"models/{kind}.json").write_text(json.dumps(info, indent=2))
    print(kind, len(x), metrics["test"]["iv_mae"], flush=True)
    return info


def predict(model, p, k, t):
    a, b = np.broadcast_arrays(k, t)
    x = np.column_stack([np.tile(p, (a.size, 1)), a.ravel(), b.ravel()])
    with torch.no_grad():
        return (
            model(torch.tensor(x, dtype=torch.float32))
            .numpy()
            .astype(float)
            .reshape(a.shape)
        )

