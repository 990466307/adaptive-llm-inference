"""Compare training couplings and fixed-budget solvers on disjoint samples."""
import csv
import json
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from train import OUT, TASKS, METHODS, SEEDS, load, sample

BUDGETS = (2, 4, 8)
GRID = 64
CAL = 512
TEST = 1024
TUNE = 50


@torch.no_grad()
def reference(net, x):
    """Dense RK4 rollout. The endpoint is numerical, not the data target."""
    points = [x]
    h = 1 / GRID
    for j in range(GRID):
        t = j*h
        a = net(x, t)
        b = net(x + h*a/2, t+h/2)
        c = net(x + h*b/2, t+h/2)
        d = net(x + h*c, t+h)
        x = x + (h/6)*(a+2*b+2*c+d)
        points.append(x)
    return torch.stack(points)


@torch.no_grad()
def local_costs(net, path):
    """Squared one-step Euler discrepancy along a dense reference path."""
    costs = np.full((GRID+1, GRID+1), np.inf)
    for i in range(GRID):
        v = net(path[i], i/GRID)
        h = torch.arange(1, GRID+1-i)[:, None, None]/GRID
        errors = path[i]+h*v-path[i+1:]
        costs[i, i+1:] = errors.square().sum(-1).mean(-1).numpy()
    return costs


def dp_schedule(costs, k):
    n = len(costs)-1
    if not 1 <= k <= n:
        raise ValueError("Invalid step count")
    best = np.full((k+1, n+1), np.inf)
    parent = np.zeros_like(best, dtype=int)
    best[0, 0] = 0
    for step in range(1, k+1):
        for end in range(step, n+1):
            candidates = best[step-1, :end]+costs[:end, end]
            parent[step, end] = candidates.argmin()
            best[step, end] = candidates.min()
    knots = [n]
    for step in range(k, 0, -1):
        knots.append(parent[step, knots[-1]])
    return torch.tensor(np.diff(knots[::-1])/n, dtype=torch.float32)


def rollout(net, x, widths, midpoint=False):
    t = 0.
    for h in widths:
        v = net(x, t)
        if midpoint:
            v = net(x+h*v/2, t+h/2)
        x = x+h*v
        t = t+h
    return x


def refine(net, path, widths, midpoint=False):
    """Only step lengths receive updates. Softmax enforces a unit total time."""
    logits = widths.log().requires_grad_()
    optimizer = torch.optim.Adam([logits], lr=.06)
    best, answer = float("inf"), widths
    for _ in range(TUNE):
        h = logits.softmax(0)
        final = rollout(net, path[0], h, midpoint=midpoint)
        loss = (final-path[-1]).square().sum(-1).mean()
        if float(loss.detach()) < best:
            best, answer = float(loss.detach()), h.detach()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return answer


def w2_squared(x, y):
    cost = cdist(x.numpy(), y.numpy(), "sqeuclidean")
    a, b = linear_sum_assignment(cost)
    return float(cost[a,b].mean())


def measure(net, src, dst, seed):
    # Same random inputs for both learned fields and all solvers, no test tuning.
    cal = sample(src, CAL, torch.Generator().manual_seed(10000+seed))
    x = sample(src, TEST, torch.Generator().manual_seed(20000+seed))
    y = sample(dst, TEST, torch.Generator().manual_seed(30000+seed))
    start = perf_counter()
    path = reference(net, cal)
    costs = local_costs(net, path)
    prep = perf_counter()-start
    true_end = reference(net, x)[-1]
    reference_gap = w2_squared(true_end, y)
    for k in BUDGETS:
        uniform = torch.ones(k)/k
        start = perf_counter()
        dp = dp_schedule(costs, k)
        dp_time = perf_counter()-start
        timings = dict(uniform=0., midpoint=0., local=prep+dp_time)
        schedules = dict(uniform=uniform, midpoint=torch.ones(k//2)/(k//2), local=dp)
        for key, init in [("global", uniform), ("local_global", dp)]:
            start = perf_counter()
            schedules[key] = refine(net, path, init)
            timings[key] = prep+ (dp_time if key=="local_global" else 0.) + perf_counter()-start
        for solver, widths in schedules.items():
            prediction = rollout(net, x, widths, midpoint=solver=="midpoint")
            yield dict(nfe=k, solver=solver, w2_sq=w2_squared(prediction, y),
                       endpoint_mse=(prediction-true_end).square().sum(-1).mean().item(),
                       rk4_w2_sq=reference_gap, setup_s=timings[solver],
                       widths=json.dumps(widths.tolist()))


def main():
    torch.set_num_threads(1)
    rows = []
    for src, dst in TASKS:
        for method in METHODS:
            for seed in SEEDS:
                net = load(src, dst, method, seed)
                for metric in measure(net, src, dst, seed):
                    rows.append(dict(source=src, target=dst, method=method, seed=seed, **metric))
                print(src, dst, method, seed, flush=True)
    with (OUT/"scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
