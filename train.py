"""Small-scale reproduction of I-CFM and OT-CFM on synthetic distributions."""
import csv
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch
from torch import nn

OUT = Path(__file__).resolve().parent / "results"
TASKS = [("normal", "moons"), ("normal", "eight"), ("moons", "eight")]
SEEDS = (0, 1, 2)
METHODS = ("independent", "ot")
BATCH = 128
UPDATES = 3000


def sample(kind, n, generator):
    def noise():
        return torch.randn((n, 2), generator=generator)
    if kind == "normal":
        return noise()
    if kind == "moons":
        a = math.pi * torch.rand(n, generator=generator)
        signs = 2 * torch.randint(2, (n, 1), generator=generator) - 1
        return 2 * (torch.stack((a.cos() - .5, a.sin() - .25), 1)*signs + .06*noise())
    if kind == "eight":
        a = torch.randint(8, (n,), generator=generator) * (math.pi/4)
        return 3 * torch.stack((a.cos(), a.sin()), 1) + .20*noise()
    raise ValueError(kind)


def match(x, y):
    cost = cdist(x.numpy(), y.numpy(), "sqeuclidean")
    _, ids = linear_sum_assignment(cost)
    return y[torch.from_numpy(ids)]


class Velocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, 64), nn.SELU(), nn.Linear(64, 64),
                                 nn.SELU(), nn.Linear(64, 64), nn.SELU(), nn.Linear(64, 2))

    def forward(self, x, t):
        return self.net(torch.cat((x, torch.ones_like(x[:, :1])*t), dim=-1))


def checkpoint(source, target, method, seed):
    return OUT / f"{source}_{target}_{method}_{seed}.pt"


def train(source, target, method, seed):
    torch.manual_seed(seed)
    net = Velocity()
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=1e-5)
    rng = torch.Generator().manual_seed(500+seed)
    losses = []
    for _ in range(UPDATES):
        x, y = sample(source, BATCH, rng), sample(target, BATCH, rng)
        if method == "ot":
            y = match(x, y)
        t = torch.rand(BATCH, 1, generator=rng)
        v = net((1-t)*x+t*y, t)
        loss = (v-(y-x)).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    if not np.all(np.isfinite(losses)):
        raise RuntimeError("Nonfinite training loss")
    torch.save(net.state_dict(), checkpoint(source, target, method, seed))
    return float(np.mean(losses[-100:]))


def load(source, target, method, seed):
    net = Velocity()
    net.load_state_dict(torch.load(checkpoint(source, target, method, seed),
                                   weights_only=True, map_location="cpu"))
    return net.eval().requires_grad_(False)


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    with (OUT/"training.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["source", "target", "method", "seed", "seconds", "last100_loss"])
        for seed in SEEDS:
            for src, dst in TASKS:
                for method in METHODS:
                    start = perf_counter()
                    loss = train(src, dst, method, seed)
                    row = (src, dst, method, seed, round(perf_counter()-start, 2), loss)
                    writer.writerow(row)
                    stream.flush()
                    print(*row, flush=True)


if __name__ == "__main__":
    main()
