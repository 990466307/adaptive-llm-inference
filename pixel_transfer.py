"""Paired noise repeats and a cross-dataset schedule transfer check without refitting."""
import csv
import json

import torch

from images import pixels, SOURCES
from image_eval import rng, sliced_error
from pixel_train import DIR, folder, load
from pixel_solver import noise, two_stage, TEST_N
from pixel_metrics import heldout_indices


def read_grid(ds,solver,model_seed=0):
    with (folder(model_seed)/f"{ds}_schedules.csv").open() as f:
        r=next(row for row in csv.DictReader(f) if row["solver"]==solver)
    return tuple(torch.tensor(json.loads(r[k])) for k in ["widths","stages"])


def evaluate(target,other,model_seed=0):
    net=load(target,model_seed)
    y=pixels(target,False)[heldout_indices()]
    settings={name:read_grid(target,name,model_seed) for name in ["midpoint","time","stage","both"]}
    settings["transferred"]=read_grid(other,"both",model_seed)
    for seed in range(5):
        x=noise(20100+seed,TEST_N)
        directions=torch.nn.functional.normalize(torch.randn(784,512,generator=rng(20200+seed)),dim=0)
        for name,(widths,stages) in settings.items():
            pred=torch.cat([two_stage(net,b,widths,stages) for b in x.split(64)])
            distance=sliced_error(((pred+1)*.5).clamp(0,1),y,directions)
            yield dict(dataset=target,solver=name,repeat=seed,pixel_sw2_sq=distance)
        print(target,seed,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    rows=[r for ds in SOURCES for r in evaluate(ds,"fashion" if ds=="mnist" else "mnist")]
    with (DIR/"transfer.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
