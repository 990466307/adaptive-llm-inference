"""Descriptive CPU timing for the frozen pixel solvers, excluding setup and I/O."""
from statistics import median
from time import perf_counter

import torch

from images import SOURCES
from pixel_solver import noise, reference, two_stage
from pixel_train import load
from pixel_transfer import read_grid
from replicate import OUT, write
from train import SEEDS


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    x = noise(9013, 64)
    for ds in SOURCES:
        for seed in SEEDS:
            net = load(ds, seed)
            grids = {s: read_grid(ds, s, seed) for s in ("midpoint", "both")}
            order = ["midpoint", "both", "reference"]
            for i in range(-2, 9):
                start = i % 3
                for name in order[start:]+order[:start]:
                    t = perf_counter()
                    y = reference(net, x) if name == "reference" else two_stage(net, x, *grids[name])
                    ms = 1000*(perf_counter()-t)
                    assert torch.isfinite(y).all()
                    if i >= 0:
                        rows.append(dict(dataset=ds, seed=seed, solver=name, repeat=i,
                                         nfe=64 if name=="reference" else 4, batch=len(x), ms=ms))
    write("timing", rows)
    for name in order:
        values = [median(r["ms"] for r in rows if (r["dataset"], r["seed"], r["solver"]) == (ds, seed, name))
                  for ds in SOURCES for seed in SEEDS]
        print(name, "ms/batch", values, "median", median(values))


if __name__ == "__main__":
    main()
