"""Regenerate seed comparisons and a disjoint real-image replication.

Run after pixel_train.py (seeds 0, 1, 2), pixel_solver.py (same seeds),
pixel_metrics.py and pixel_transfer.py. No validation or selection on new images.
"""
import csv
from statistics import mean, stdev

import torch
from image_eval import rng, sliced_error
from images import pixels, SOURCES
from pixel_metrics import test_partition, load_probe, comparison, feature_distance
from pixel_solver import noise, two_stage
from pixel_train import DIR, folder, load
from pixel_transfer import read_grid, evaluate
from train import SEEDS

OUT = DIR / "replication"
PRIMARY = ["midpoint", "time", "stage", "both"]
SCORES = ["pixel_sw2_sq", "feature_distance", "endpoint_per_pixel"]


def write(name, rows):
    with (OUT/f"{name}.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def confirmation(ds, seed, probe):
    """Use the reserved complement, a fresh noise seed and new projections."""
    net = load(ds,seed)
    idx = test_partition()[1]
    real = pixels(ds,False)[idx]
    x = noise(32001,len(idx))
    directions = torch.nn.functional.normalize(torch.randn(784,512,generator=rng(32002)),dim=0)
    feat = probe[:-1]
    y = feat(real)
    scale = y.std(0).clamp_min(.01)
    other = "fashion" if ds=="mnist" else "mnist"
    for solver in PRIMARY + ["transferred"]:
        h,c = read_grid(other,"both",seed) if solver=="transferred" else read_grid(ds,solver,seed)
        pred = torch.cat([two_stage(net,b,h,c) for b in x.split(64)])
        generated = ((pred+1)*.5).clamp(0,1)
        yield dict(dataset=ds,seed=seed,solver=solver,n=len(real),nfe=4,
                   pixel_sw2_sq=sliced_error(generated,real,directions),
                   feature_distance=feature_distance(feat(generated)/scale,y/scale))


def paired_summary(rows,metrics):
    """Equal weight for independent training runs. Each input has one row per run."""
    grouped = {}
    for row in rows:
        group = grouped.setdefault((row["dataset"],row["solver"]),{})
        seed = int(row["seed"])
        if seed in group:
            raise ValueError("Duplicate seed in summary")
        group[seed] = row
    for (ds,solver),group in grouped.items():
        if set(group)!=set(SEEDS):
            raise ValueError(f"Incomplete {ds}, {solver}")
        for metric in metrics:
            if metric=="endpoint_per_pixel" and solver=="reference":
                continue
            values = [float(group[s][metric]) for s in SEEDS]
            base = grouped[ds,"midpoint"]
            gains = [100*(1-v/float(base[s][metric])) for s,v in zip(SEEDS,values)]
            yield dict(dataset=ds,solver=solver,metric=metric,mean=mean(values),sd=stdev(values),
                       gain_pct=mean(gains),gain_sd=stdev(gains),wins=sum(g>0 for g in gains),
                       **{f"seed_{s}_gain":g for s,g in zip(SEEDS,gains)})


def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    runs, repeats, fresh, noise_means = [], [], [], []
    for ds in SOURCES:
        probe = load_probe(ds)
        for seed in SEEDS:
            if seed==0:
                scores = [r for r in records(DIR/"metrics.csv") if r["dataset"]==ds
                          and not r["solver"].startswith("pca_")]
                trials = [r for r in records(DIR/"transfer.csv") if r["dataset"]==ds]
            else:
                scores = list(comparison(ds,probe,seed))
                trials = list(evaluate(ds,"fashion" if ds=="mnist" else "mnist",seed))
            runs.extend(dict(seed=seed,**r) for r in scores)
            repeats.extend(dict(seed=seed,**r) for r in trials)
            for name in PRIMARY+["transferred"]:
                vals=[float(r["pixel_sw2_sq"]) for r in trials if r["solver"]==name]
                assert len(vals)==5
                noise_means.append(dict(dataset=ds,seed=seed,solver=name,pixel_sw2_sq=mean(vals)))
            fresh.extend(confirmation(ds,seed,probe))
    for name,rows,metrics in [("main",runs,SCORES),("fresh",fresh,SCORES[:2]),
                              ("noise",noise_means,SCORES[:1])]:
        write(name,rows)
        write(name+"_summary",list(paired_summary(rows,metrics)))
    write("repeats",repeats)


if __name__=="__main__":
    main()
