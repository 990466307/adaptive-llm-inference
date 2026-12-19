"""Train flow matching on continuous 32-dimensional PCA coordinates of 28x28 images."""
import gzip
import hashlib
import struct
import urllib.request
from time import perf_counter

import numpy as np
import torch
from torch import nn

from train import OUT, SEEDS, METHODS, BATCH, match

DATA = OUT.parent / "data"
DIR = OUT / "images"
DIM = 32
STEPS = 5000
SOURCES = {
    "mnist": ("cvdf-datasets/mnist", "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
              "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6"),
    "fashion": ("tensorflow/tf-keras-datasets", "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
                "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073"),
}


def pixels(dataset, train):
    DATA.mkdir(exist_ok=True)
    base, tr, te = SOURCES[dataset]
    name = ("train" if train else "t10k") + "-images-idx3-ubyte.gz"
    path = DATA / (("fashion-" if dataset == "fashion" else "") + name)
    if path.exists():
        payload = path.read_bytes()
    else:
        with urllib.request.urlopen(f"https://storage.googleapis.com/{base}/{name}", timeout=90) as stream:
            payload = stream.read()
    if hashlib.sha256(payload).hexdigest() != (tr if train else te):
        raise ValueError(f"Checksum mismatch: {path}")
    if not path.exists():
        path.write_bytes(payload)
    raw = gzip.decompress(payload)
    n = 60000 if train else 10000
    if struct.unpack(">4I", raw[:16]) != (2051, n, 28, 28):
        raise ValueError("Unexpected IDX dimensions")
    return torch.from_numpy(np.frombuffer(raw, np.uint8, offset=16).reshape(n,784).copy()).float()/255


def fit_pca(x):
    mean = x.mean(0)
    x = x - mean
    values, vectors = torch.linalg.eigh(x.T @ x)
    basis = vectors[:, -DIM:]
    scores = x @ basis
    scale = scores.square().mean().sqrt()
    return dict(mean=mean, basis=basis, scale=scale, retained=values[-DIM:].sum()/values.sum())


def encode(x, pca):
    return (x-pca["mean"]) @ pca["basis"] / pca["scale"]


def decode(z, pca):
    return (pca["mean"] + z*pca["scale"] @ pca["basis"].T).clamp(0, 1)


class ImageVelocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(DIM+1, 192), nn.SiLU(), nn.Linear(192, 192),
                                    nn.SiLU(), nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, DIM))

    def forward(self, x, t):
        return self.layers(torch.cat([x, torch.ones_like(x[:, :1])*t*5], dim=1))


def train(data, method, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(1000+seed)
    net = ImageVelocity()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.0001)
    for _ in range(STEPS):
        x = torch.randn((BATCH, DIM), generator=rng)
        y = data[torch.randint(len(data), (BATCH,), generator=rng)]
        if method == "ot":
            y = match(x,y)
        t = torch.rand((BATCH, 1), generator=rng)
        loss = (net((1-t)*x+t*y,t) - (y-x)).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
    if not torch.isfinite(loss):
        raise ValueError("Training failed")
    return net


def main():
    torch.set_num_threads(1)
    DIR.mkdir(parents=True, exist_ok=True)
    for ds in SOURCES:
        x = pixels(ds, True)
        pca = fit_pca(x)
        torch.save(pca, DIR/f"{ds}_pca.pt")
        z = encode(x, pca)
        print(ds, "retained variance", pca["retained"].item(), flush=True)
        for seed in SEEDS:
            for method in METHODS:
                start = perf_counter()
                net = train(z, method, seed)
                torch.save(net.state_dict(), DIR/f"{ds}_{method}_{seed}.pt")
                print(ds, method, seed, round(perf_counter()-start, 2), flush=True)


if __name__ == "__main__":
    main()
