"""Small pixel-space U-Net for unconditional independent flow matching on CPU."""
import argparse
import copy
import csv
import time

import torch
from torch import nn
from torch.nn import functional as F

from images import SOURCES, pixels
from train import OUT

DIR = OUT / "pixels"
BATCH = 48
STEPS = 4000
SEED = 0


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(4, cout),
                         nn.SiLU())


class PixelFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("freq", torch.arange(1, 9)*torch.pi)
        self.time = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 5*48))
        self.inp = nn.Conv2d(4, 24, 3, padding=1)
        self.enc = block(24, 24)
        self.down = nn.Conv2d(24, 48, 2, stride=2)
        self.low = nn.ModuleList([block(48, 48) for _ in range(3)])
        self.dec = block(48+24, 24)
        self.out = nn.Conv2d(24, 4, 3, padding=1)

    def forward(self, x, t):
        phase = self.freq[None, :] * torch.as_tensor(t).reshape(-1,1)
        cond = self.time(torch.cat([phase.sin(), phase.cos()], dim=1)).chunk(5, dim=1)
        high = self.inp(F.pixel_unshuffle(x.reshape(-1,1,28,28), 2))
        high = high + self.enc(high+cond[0][:,:24,None,None])
        low = self.down(high)
        for layer, bias in zip(self.low, cond[1:4]):
            low = low + layer(low+bias[:,:,None,None])
        both = torch.cat([F.interpolate(low,scale_factor=2),high],dim=1)
        y = high + self.dec(both+F.pad(cond[4], (0,24))[:,:,None,None])
        return F.pixel_shuffle(self.out(y),2).flatten(1)


def folder(seed):
    return DIR if seed == 0 else DIR / f"seed_{seed}"


def load(ds, seed=SEED):
    net = PixelFlow()
    net.load_state_dict(torch.load(folder(seed)/f"{ds}.pt",map_location="cpu",weights_only=True))
    return net.eval().requires_grad_(False)


def train(ds, seed=SEED):
    dest = folder(seed)
    dest.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(8400+seed)
    data = pixels(ds, True)*2-1
    net = PixelFlow()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.00012)
    start = time.monotonic()
    with (dest/f"{ds}_training.csv").open("w",newline="") as stream:
        log = csv.writer(stream, lineterminator="\n")
        log.writerow(["updates","mean_loss","seconds"])
        losses = []
        for step in range(1,STEPS+1):
            y = data[torch.randint(len(data),(BATCH,),generator=rng)]
            x = torch.randn(y.shape,generator=rng)
            t = torch.rand(BATCH,1,generator=rng)
            loss = (net(x.lerp(y,t),t)-(y-x)).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            scheduler.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),max(.01,1/step))
            losses.append(loss.item())
            if step==50 or step%500==0:
                elapsed = round(time.monotonic()-start,2)
                print(ds,step,round(sum(losses)/len(losses),5),elapsed,flush=True)
                log.writerow([step,sum(losses)/len(losses),elapsed])
                stream.flush()
                losses.clear()
    torch.save(ema.state_dict(),dest/f"{ds}.pt")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--dataset",choices=list(SOURCES)+["all"],default="all")
    parser.add_argument("--seed",type=int,default=SEED)
    args=parser.parse_args()
    torch.set_num_threads(2)
    for ds in (SOURCES if args.dataset=="all" else [args.dataset]):
        train(ds,args.seed)
