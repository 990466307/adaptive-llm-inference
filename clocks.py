"""Separate geometry from timing by changing only the clock along a frozen flow."""
import csv
import json
import math
from pathlib import Path

import torch
from torch.nn.functional import normalize

from evaluate import CAL, TEST, reference, rollout, refine, w2_squared
from train import OUT, TASKS, METHODS, SEEDS, sample, load
from images import DIR, DIM, SOURCES, encode, pixels
from image_eval import model, rng, sliced_error

DEST = OUT / "clocks"
NFE = 4
AMPLITUDE = .75


def warp(t, amplitude):
    phase = torch.as_tensor(t)*2*math.pi
    return t+amplitude*phase.sin()/(2*math.pi), 1+amplitude*phase.cos()


class Clock:
    def __init__(self, net, amplitude):
        if abs(amplitude) >= 1:
            raise ValueError("Time must increase strictly")
        self.net = net
        self.amplitude = amplitude

    def __call__(self, x, t):
        tau, speed = warp(t, self.amplitude)
        return speed*self.net(x, tau)


def geometry(path):
    """Aggregate length excess vs chord and normalized nonconstant velocity energy."""
    diff = path.diff(dim=0).double()
    chords = (path[-1]-path[0]).double()
    excess = diff.norm(dim=-1).sum()/chords.norm(dim=-1).sum().clamp_min(1e-12)-1
    v = len(diff)*diff
    variance = (v-chords).square().mean()/v.square().mean().clamp_min(1e-12)
    return float(excess), float(variance)


def image_holdout(ds):
    # Disjoint from every test and real-pair subset used in image_eval.py.
    test = pixels(ds, False)
    available = torch.ones(len(test), dtype=torch.bool)
    for seed in SEEDS:
        available[torch.randperm(len(test),generator=rng(30000+seed))[:2*TEST]] = False
    assert available.sum() >= TEST*len(SEEDS)
    pca = torch.load(DIR/f"{ds}_pca.pt",weights_only=True)
    return encode(test[available],pca)


def cases():
    for src, dst in TASKS:
        for method in METHODS:
            for seed in SEEDS:
                yield (src+"_"+dst, method, seed, load(src,dst,method,seed),
                       sample(src,CAL,rng(50000+seed)), sample(src,TEST,rng(60000+seed)),
                       sample(dst,TEST,rng(70000+seed)), None)
    for ds in SOURCES:
        data = image_holdout(ds)
        for method in METHODS:
            for seed in SEEDS:
                yield (ds, method, seed, model(ds,method,seed),
                       torch.randn(CAL,DIM,generator=rng(50000+seed)),
                       torch.randn(TEST,DIM,generator=rng(60000+seed)),
                       data[seed*TEST:(seed+1)*TEST],
                       normalize(torch.randn(DIM,256,generator=rng(80000+seed)),dim=0))


def run(case):
    task, method, seed, net, cal, test, y, directions = case
    cal_path = reference(net,cal)
    ref = reference(net,test)
    for alpha in (0., AMPLITUDE, -AMPLITUDE):
        field = net if alpha == 0 else Clock(net,alpha)
        other = ref if alpha == 0 else reference(field,test)
        drift = (other[-1]-ref[-1]).square().sum(1).mean().item()
        excess, variance = geometry(other)
        for midpoint in (False,True):
            count = NFE//(2 if midpoint else 1)
            uniform = torch.ones(count)/count
            tuned = refine(field,cal_path,uniform,midpoint=midpoint)
            for label,h in [("uniform",uniform),("tuned",tuned)]:
                pred = rollout(field,test,h,midpoint=midpoint)
                metric = (w2_squared(pred,y) if directions is None
                          else sliced_error(pred,y,directions))
                yield dict(task=task,method=method,seed=seed,amplitude=alpha,
                           solver="midpoint" if midpoint else "euler",schedule=label,nfe=NFE,
                           length_excess=excess,velocity_variation=variance,
                           rk4_drift=drift,endpoint_mse=(pred-ref[-1]).square().sum(1).mean().item(),
                           metric="W2_sq" if directions is None else "SW2_sq",
                           distribution_error=metric,widths=json.dumps(h.tolist()))


def main():
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    records = []
    for case in cases():
        records.extend(run(case))
        print(*case[:3],flush=True)
    with (DEST/"scores.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=records[0],lineterminator="\n")
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    main()
