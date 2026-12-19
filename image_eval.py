"""Evaluate fixed-budget solvers on held-out PCA coordinates, without class labels."""
import csv
import json
from time import perf_counter

import torch
from torch.nn.functional import normalize

from evaluate import reference, local_costs, dp_schedule, refine, rollout, BUDGETS, CAL, TEST
from images import SOURCES, ImageVelocity, pixels, encode, DIM, DIR
from train import METHODS, SEEDS


def rng(seed):
    return torch.Generator().manual_seed(seed)


def sliced_error(x, y, directions):
    """Mean squared 1-D Wasserstein distance over fixed unit projections."""
    a = (x @ directions).sort(dim=0).values
    b = (y @ directions).sort(dim=0).values
    return (a-b).square().mean().item()


def model(ds, method, seed):
    net = ImageVelocity()
    net.load_state_dict(torch.load(DIR/f"{ds}_{method}_{seed}.pt", weights_only=True))
    return net.eval().requires_grad_(False)


def inputs(seed, n=TEST):
    return torch.randn(n, DIM, generator=rng(20000+seed))


def score(ds, data, method, seed):
    net = model(ds, method, seed)
    cal = torch.randn(CAL, DIM, generator=rng(10000+seed))
    x = inputs(seed)
    order = torch.randperm(len(data), generator=rng(30000+seed))
    y = data[order[:TEST]]
    dirs = normalize(torch.randn(DIM, 256, generator=rng(40000+seed)), dim=0)
    start = perf_counter()
    path = reference(net, cal)
    t_ref = perf_counter()-start
    start = perf_counter()
    costs = local_costs(net, path)
    t_local = perf_counter()-start
    end = reference(net, x)[-1]
    teacher_dist = sliced_error(end, y, dirs)
    sampling_floor = sliced_error(data[order[TEST:2*TEST]], y, dirs)
    for k in BUDGETS:
        u = torch.ones(k)/k
        start = perf_counter()
        dp = dp_schedule(costs, k)
        t_dp = t_local+perf_counter()-start
        widths = dict(uniform=u, midpoint=torch.ones(k//2)/(k//2), local=dp)
        setup = dict(uniform=0., midpoint=0., local=t_ref+t_dp)
        for name, initial in [("global",u), ("local_global",dp)]:
            start = perf_counter()
            widths[name] = refine(net, path, initial)
            setup[name] = t_ref+(t_dp if name=="local_global" else 0)+perf_counter()-start
        for name, h in widths.items():
            pred = rollout(net, x, h, midpoint=(name=="midpoint"))
            yield dict(dataset=ds, method=method, seed=seed, nfe=k, solver=name,
                       sw2_sq=sliced_error(pred, y, dirs),
                       endpoint_mse=(pred-end).square().sum(1).mean().item(),
                       rk4_sw2_sq=teacher_dist, real_pair_sw2_sq=sampling_floor,
                       setup_seconds=setup[name], widths=json.dumps(h.tolist()))


def main():
    torch.set_num_threads(1)
    rows = []
    for ds in SOURCES:
        pca = torch.load(DIR/f"{ds}_pca.pt", weights_only=True)
        test = encode(pixels(ds, False), pca)
        for method in METHODS:
            for seed in SEEDS:
                rows.extend(score(ds, test, method, seed))
                print(ds, method, seed, flush=True)
    with (DIR/"scores.csv").open("w",newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
