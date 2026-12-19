"""Offline consistency checks on the published CSVs and local links (stdlib only)."""
import csv
import json
import math
import re
from itertools import product
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PIX = RESULTS / "pixels"
REP = PIX / "replication"
DATASETS = ("mnist", "fashion")
SEEDS = ("0", "1", "2")
SCORES = ("pixel_sw2_sq", "feature_distance", "endpoint_per_pixel")
SOLVERS = ("midpoint", "time", "stage", "both")
MAIN = SOLVERS + ("euler", "heun", "ralston")
CHECK = SOLVERS + ("transferred",)


def read(path, n):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == n, (path, len(rows), n)
    return rows


def index(rows, *fields):
    result = {tuple(r[k] for k in fields): r for r in rows}
    assert len(result) == len(rows), ("duplicate", fields)
    return result


def check(value, expected, tol=1e-9):
    assert math.isclose(float(value), expected, rel_tol=tol, abs_tol=1e-12), (value, expected)


def budget(row):
    widths = json.loads(row["widths"])
    assert min(widths) > 0
    check(sum(widths), 1., 1e-6)
    rk = row["solver"] == "midpoint" or ("stages" in row and row["solver"] != "euler")
    assert len(widths)*(2 if rk else 1) == int(row["nfe"])


def earlier():
    for folder, size, fields, metrics, count in [
            (RESULTS, 270, (), ("w2_sq", "endpoint_mse"), 9),
            (RESULTS/"images", 180, ("dataset",),
             ("sw2_sq", "endpoint_mse", "rk4_sw2_sq", "real_pair_sw2_sq", "setup_seconds"), 3)]:
        raw = read(folder/"scores.csv", size)
        keys = fields + ("method", "solver", "nfe")
        table = index(read(folder/"summary.csv", size//count), *keys)
        index(raw, *(fields or ("source", "target")), "seed", "method", "solver", "nfe")
        for row in raw:
            budget(row)
        for key, summary in table.items():
            group = [r for r in raw if tuple(r[k] for k in keys) == key]
            assert len(group) == count
            for metric in metrics:
                vals = [float(r[metric]) for r in group]
                check(summary[metric if fields else "mean_"+metric], mean(vals))
                if fields:
                    check(summary[metric+"_sd"], stdev(vals))
    keys = ("task", "method", "seed", "amplitude", "solver")
    clocks = RESULTS/"clocks"
    runs = index(read(clocks/"scores.csv", 360), *keys, "schedule")
    for r in runs.values():
        budget(r)
        assert r["nfe"] == "4"
    for key, row in index(read(clocks/"paired.csv", 180), *keys).items():
        for source, gain in [("endpoint_mse","endpoint_gain"), ("distribution_error","distribution_gain")]:
            check(row[gain], 1-float(runs[key+("tuned",)][source])/float(runs[key+("uniform",)][source]))
    print("2D, PCA and clock budgets and aggregates OK")


def schedules():
    for ds, seed in product(DATASETS, SEEDS):
        folder = PIX if seed == "0" else PIX/f"seed_{seed}"
        trace = read(folder/f"{ds}_training.csv", 9)
        assert int(trace[-1]["updates"]) == 4000
        assert all(math.isfinite(float(r["mean_loss"])) for r in trace)
        table = index(read(folder/f"{ds}_schedules.csv", 7), "solver")
        for name in MAIN:
            row = table[name,]
            budget(row)
            assert row["nfe"] == "4"
            stages = json.loads(row["stages"])
            assert len(stages) == (0 if name == "euler" else 2)
            assert all(.25 <= c <= 1 for c in stages)
            if name in ("midpoint", "time"):
                assert stages == [.5, .5]
            if name in ("midpoint", "stage"):
                assert json.loads(row["widths"]) == [.5, .5]
    print("Six training logs and 42 solver settings OK")


def replication():
    original = index(read(PIX/"metrics.csv", 20), "dataset", "solver")
    transfer = index(read(PIX/"transfer.csv", 50), "dataset", "solver", "repeat")
    fields = ("dataset", "solver", "seed")
    repeats = index(read(REP/"repeats.csv", 150), *fields, "repeat")
    for name, solvers, metrics in [("main", MAIN+("reference",), SCORES),
                                   ("fresh", CHECK, SCORES[:2]), ("noise", CHECK, SCORES[:1])]:
        raw = index(read(REP/f"{name}.csv", 6*len(solvers)), *fields)
        n = 2*(len(solvers)*len(metrics) - int(name=="main"))
        summary = index(read(REP/f"{name}_summary.csv", n), "dataset", "solver", "metric")
        for ds, solver in product(DATASETS, solvers):
            group = [raw[ds, solver, s] for s in SEEDS]
            for row in group:
                if name == "noise":
                    vals = [float(repeats[ds, solver, row["seed"], str(i)][SCORES[0]]) for i in range(5)]
                    check(row[SCORES[0]], mean(vals))
                    if row["seed"] == "0":
                        for i, val in enumerate(vals):
                            check(transfer[ds, solver, str(i)][SCORES[0]], val)
                else:
                    assert row["nfe"] == ("64" if solver=="reference" else "4")
                    if name == "fresh":
                        assert row["n"] == "933"
                    elif row["seed"] == "0":
                        for metric in metrics:
                            check(row[metric], float(original[ds, solver][metric]))
            for metric in metrics:
                values = [float(r[metric]) for r in group]
                if solver=="reference" and metric=="endpoint_per_pixel":
                    assert values == [0., 0., 0.]
                    continue
                assert all(math.isfinite(v) and v >= 0 for v in values)
                gains = [100*(1-v/float(raw[ds, "midpoint", s][metric])) for s, v in zip(SEEDS, values)]
                record = summary[ds, solver, metric]
                for column, value in [("mean", mean(values)), ("sd", stdev(values)),
                                      ("gain_pct", mean(gains)), ("gain_sd", stdev(gains)),
                                      ("wins", sum(v > 0 for v in gains))]:
                    check(record[column], value)
                for seed, v in zip(SEEDS, gains):
                    check(record[f"seed_{seed}_gain"], v)
        print(name, "paired summaries OK")


def timing():
    runs = index(read(REP/"timing.csv", 162), "dataset", "seed", "solver", "repeat")
    for name in ("midpoint", "both", "reference"):
        medians = []
        for ds, seed in product(DATASETS, SEEDS):
            group = [runs[ds, seed, name, str(i)] for i in range(9)]
            for row in group:
                assert row["nfe"] == ("64" if name=="reference" else "4")
                assert row["batch"] == "64" and 0 < float(row["ms"]) < math.inf
            medians.append(median(float(r["ms"]) for r in group))
        print(name, round(median(medians), 2), "ms/batch")


def links():
    for path in [*ROOT.glob("*.md"), *RESULTS.rglob("*.md")]:
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if not link.startswith(("http://", "https://", "#")):
                assert (path.parent/link.split("#")[0]).is_file(), (path, link)
    print("Local Markdown links OK")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable checks")
    earlier()
    schedules()
    replication()
    timing()
    links()
