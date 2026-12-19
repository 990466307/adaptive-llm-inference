"""Independent evaluator. The flow and solver never see the labels or this network."""
import csv
import gzip
import hashlib
import struct
import urllib.request

import numpy as np
import torch
from torch import nn

from evaluate import TEST, rollout
from images import DATA, SOURCES, pixels, decode, DIR as PCA_DIR
from image_eval import sliced_error, rng, model
from pixel_train import DIR, folder
from pixel_solver import TEST_N

LABELS = {
    "mnist": ("3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
              "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6"),
    "fashion": ("a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
                "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5")
}


def labels(ds, train):
    name = ("train" if train else "t10k")+"-labels-idx1-ubyte.gz"
    p = DATA/(("fashion-" if ds=="fashion" else "")+name)
    if p.exists():
        payload = p.read_bytes()
    else:
        with urllib.request.urlopen(f"https://storage.googleapis.com/{SOURCES[ds][0]}/{name}",timeout=60) as stream:
            payload = stream.read()
    if hashlib.sha256(payload).hexdigest()!=LABELS[ds][0 if train else 1]:
        raise ValueError("Label checksum mismatch")
    if not p.exists():
        p.write_bytes(payload)
    raw = gzip.decompress(payload)
    n = 60000 if train else 10000
    if struct.unpack(">II",raw[:8])!=(2049,n) or len(raw)!=n+8:
        raise ValueError("Malformed label bank")
    return torch.from_numpy(np.frombuffer(raw,np.uint8,offset=8).copy()).long()


def test_partition():
    # Match the ordering and exclusions from image_eval and clocks.image_holdout.
    mask = torch.ones(10000,dtype=torch.bool)
    for seed in (0,1,2):
        mask[torch.randperm(10000,generator=rng(30000+seed))[:2*TEST]]=False
    unused = torch.where(mask)[0][3*TEST:]
    assert len(unused)>=TEST_N
    permuted = unused[torch.randperm(len(unused),generator=rng(9014))]
    return permuted[:TEST_N], permuted[TEST_N:]


def heldout_indices():
    return test_partition()[0]


def probe_model():
    return nn.Sequential(nn.Unflatten(1,(1,28,28)), nn.PixelUnshuffle(2),
                        nn.Conv2d(4,24,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(24,48,3,padding=1), nn.ReLU(), nn.Flatten(),
                        nn.Linear(48*7*7,64), nn.ReLU(), nn.Linear(64,10))


def load_probe(ds):
    net = probe_model()
    net.load_state_dict(torch.load(DIR/f"{ds}_probe.pt",weights_only=True,map_location="cpu"))
    return net.eval().requires_grad_(False)


def train_probe(ds):
    torch.manual_seed(543)
    net = probe_model()
    inputs, targets = pixels(ds,True), labels(ds,True)
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    gen = rng(550)
    for _ in range(4):
        for ids in torch.randperm(len(inputs),generator=gen).split(128):
            loss = nn.functional.cross_entropy(net(inputs[ids]),targets[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    net.eval().requires_grad_(False)
    torch.save(net.state_dict(),DIR/f"{ds}_probe.pt")
    return net


def feature_distance(a,b):
    # Frechet distance on 64 features, using a symmetric PSD matrix square root.
    a,b = a.double(),b.double()
    ca,cb = torch.cov(a.T),torch.cov(b.T)
    w,v = torch.linalg.eigh(ca)
    root = (v*w.clamp_min(0).sqrt())@v.T
    cross = torch.linalg.eigvalsh(root@cb@root).clamp_min(0).sqrt().sum()
    value = (a.mean(0)-b.mean(0)).square().sum()+ca.trace()+cb.trace()-2*cross
    return value.clamp_min(0).item()


def comparison(ds,probe,seed=0):
    idx = heldout_indices()
    y = pixels(ds,False)[idx]
    acc = (probe(y).argmax(1)==labels(ds,False)[idx]).float().mean().item()
    print(ds,"classifier accuracy",acc,flush=True)
    features = probe[:-1]
    feat = features(y)
    scale = feat.std(0).clamp_min(.01)
    samples = torch.load(folder(seed)/f"{ds}_samples.pt",weights_only=True)
    reference = samples["reference"]
    if seed == 0:
        pca = torch.load(PCA_DIR/f"{ds}_pca.pt",weights_only=True)
        latent = torch.randn(TEST_N,32,generator=rng(9013))
        for method in ("independent","ot"):
            old = model(ds,method,0)
            pred = rollout(old,latent,torch.tensor([.5,.5]),midpoint=True)
            samples["pca_"+method] = decode(pred,pca)*2-1
    directions = nn.functional.normalize(torch.randn(784,512,generator=rng(9015)),dim=0)
    for name,raw in samples.items():
        image = ((raw+1)*.5).clamp(0,1)
        fd = feature_distance(features(image)/scale,feat/scale)
        yield dict(dataset=ds,solver=name,nfe=64 if name=="reference" else 4,
                   classifier_accuracy=acc,feature_distance=fd,
                   pixel_sw2_sq=sliced_error(image,y,directions),
                   endpoint_per_pixel=None if name.startswith("pca_") else
                   (raw-reference).square().mean().item())


if __name__=="__main__":
    torch.set_num_threads(2)
    DIR.mkdir(exist_ok=True,parents=True)
    probes = {ds:train_probe(ds) for ds in SOURCES}
    rows = [r for ds in SOURCES for r in comparison(ds,probes[ds])]
    with (DIR/"metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
