"""OOD evaluation for a checkpoint produced by train.py.

Score modes:
* ``static``       sampler-independent score = -logsumexp(classifier(x))
* ``sgld``         refinement score after K SGLD steps from x_test
* ``pc``           refinement score after K PC steps from x_test
* ``all``          runs static + sgld + pc

    python evaluation/eval_ood.py \\
        --ckpt runs/sgld_seed42/ckpts/ckpt_ep104.pth \\
        --output-scores data/ood_scores \\
        --output-summary runs/sgld_seed42/ood_eval.json \\
        --sampler all \\
        --ood-datasets svhn,cifar100,dtd,lsun,isun \\
        --run-tag sgld_seed42
"""
from __future__ import annotations

import argparse
import json
import os
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc


# LSUN-Resize and iSUN are not part of torchvision; fetched from the standard
# ODIN/LogitNorm OOD benchmark mirror on first use.
LSUN_URL = "https://www.dropbox.com/s/moqh2wh8696c3yl/LSUN_resize.tar.gz?dl=1"
ISUN_URL = "https://www.dropbox.com/s/ssz7qxfqae0cca5/iSUN.tar.gz?dl=1"


class WideBasic(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride, padding=1, bias=True)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=stride, bias=True),
            )

    def forward(self, x):
        out = self.conv1(F.leaky_relu(x, 0.2))
        out = self.conv2(F.leaky_relu(out, 0.2))
        return out + self.shortcut(x)


class WideResNet(nn.Module):
    # Keep this in sync with training/train.py:WideResNet.
    def __init__(self, depth=28, widen_factor=10, num_classes=10):
        super().__init__()
        assert (depth - 4) % 6 == 0
        n = (depth - 4) // 6
        k = widen_factor
        stages = [16, 16 * k, 32 * k, 64 * k]
        self.conv1 = nn.Conv2d(3, stages[0], 3, stride=1, padding=1, bias=True)
        self.in_planes = stages[0]
        self.layer1 = self._wide_layer(stages[1], n, stride=1)
        self.layer2 = self._wide_layer(stages[2], n, stride=2)
        self.layer3 = self._wide_layer(stages[3], n, stride=2)
        self.linear = nn.Linear(stages[3], num_classes)

    def _wide_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(WideBasic(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.leaky_relu(out, 0.2)
        out = F.avg_pool2d(out, 8)
        out = out.view(out.size(0), -1)
        return self.linear(out)


class JEM(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def f(self, x):
        return self.model(x).logsumexp(dim=1)


class FlatImageDataset(Dataset):
    """Walks one directory only; replaces ImageFolder for LSUN-R / iSUN to avoid
    accidentally pulling in sibling directories extracted under the same root."""

    EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

    def __init__(self, root: Path, transform=None):
        paths = []
        for dp, _dn, fn in os.walk(root):
            for f in fn:
                if f.lower().endswith(self.EXTS):
                    paths.append(os.path.join(dp, f))
        paths.sort()
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, 0


def _ensure_extracted(url: str, out_dir: Path, archive_name: str, cache_root: Path) -> Path:
    """Pure-Python download + extract, cross-platform (no wget/tar dependencies)."""
    cache_root.mkdir(parents=True, exist_ok=True)
    target = cache_root / out_dir
    if target.is_dir() and any(target.iterdir()):
        return target
    archive = cache_root / archive_name
    if not archive.is_file():
        print(f"  [fetch] {url}")
        urllib.request.urlretrieve(url, archive)
    print(f"  [extract] {archive}")
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(cache_root)
    return target


def load_ood_dataset(name: str, transform, data_dir: Path, ood_cache: Path):
    name = name.strip().lower()
    if name == "svhn":
        return torchvision.datasets.SVHN(root=str(data_dir / "svhn"), split="test",
                                         download=True, transform=transform)
    if name == "cifar100":
        return torchvision.datasets.CIFAR100(root=str(data_dir / "cifar100"), train=False,
                                             download=True, transform=transform)
    if name == "dtd":
        return torchvision.datasets.DTD(root=str(data_dir / "dtd"), split="test",
                                        download=True, transform=transform)
    if name == "lsun":
        return FlatImageDataset(_ensure_extracted(LSUN_URL, Path("LSUN_resize"),
                                                  "LSUN_resize.tar.gz", ood_cache),
                                transform=transform)
    if name == "isun":
        return FlatImageDataset(_ensure_extracted(ISUN_URL, Path("iSUN"),
                                                  "iSUN.tar.gz", ood_cache),
                                transform=transform)
    raise ValueError(f"Unknown OOD dataset: {name!r}")


def sgld_refine(net, x_init, n_steps, alpha, sigma):
    x = x_init.clone().detach().requires_grad_(True)
    for _ in range(n_steps):
        g = torch.autograd.grad(net.f(x).sum(), [x])[0]
        with torch.no_grad():
            x.data = (x.data + alpha * g + sigma * torch.randn_like(x)).clamp_(-1, 1)
    return x.detach()


def pc_refine(net, x_init, n_outer, k_c, alpha, sigma):
    x = x_init.clone().detach().requires_grad_(True)
    for _ in range(n_outer):
        g = torch.autograd.grad(net.f(x).sum(), [x])[0]
        with torch.no_grad():
            x.data = (x.data + alpha * g).clamp_(-1, 1)
        for _ in range(k_c):
            g = torch.autograd.grad(net.f(x).sum(), [x])[0]
            with torch.no_grad():
                x.data = (x.data + alpha * g + sigma * torch.randn_like(x)).clamp_(-1, 1)
    return x.detach()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--sampler", choices=["static", "sgld", "pc", "all"], default="all")
    p.add_argument("--k-steps", type=int, default=20)
    p.add_argument("--pc-corrector-steps", type=int, default=1)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--sigma", type=float, default=0.01)
    p.add_argument("--batch-size", type=int, default=200)
    p.add_argument("--ood-datasets", default="svhn,cifar100,dtd,lsun,isun")
    p.add_argument("--output-summary", type=Path, required=True)
    p.add_argument("--output-scores", type=Path, default=None,
                   help="Directory for per-image .npz score dumps; omit to skip dumps")
    p.add_argument("--run-tag", default="",
                   help="Stem prefix for score-dump filenames (e.g. 'sgld_seed42')")
    p.add_argument("--data-dir", type=Path, default=Path("data/cifar10"))
    p.add_argument("--ood-cache", type=Path, default=Path("data/ood_cache"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = JEM(WideResNet(28, 10, 10)).to(device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    net.load_state_dict(ck["model"])
    net.eval()
    epoch = ck.get("epoch", "?")

    transform = transforms.Compose([
        transforms.Resize(32),
        transforms.CenterCrop(32),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    cifar_test = torchvision.datasets.CIFAR10(str(args.data_dir), train=False,
                                              download=True, transform=transform)
    cifar_loader = DataLoader(cifar_test, batch_size=args.batch_size, shuffle=False)

    ood_loaders = {}
    for name in [n.strip() for n in args.ood_datasets.split(",") if n.strip()]:
        ds = load_ood_dataset(name, transform, args.data_dir, args.ood_cache)
        ood_loaders[name] = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    samplers = []
    if args.sampler in ("sgld", "all"):
        samplers.append(("sgld", lambda x: sgld_refine(net, x, args.k_steps, args.alpha, args.sigma)))
    if args.sampler in ("pc", "all"):
        n_outer_pc = args.k_steps // (1 + args.pc_corrector_steps)
        samplers.append((f"pc_kc{args.pc_corrector_steps}",
                         lambda x: pc_refine(net, x, n_outer_pc, args.pc_corrector_steps,
                                             args.alpha, args.sigma)))

    if args.output_scores is not None:
        args.output_scores.mkdir(parents=True, exist_ok=True)

    ckpt_stem = args.ckpt.stem
    tag = f"_{args.run_tag}" if args.run_tag else ""

    def dump(scores, sampler_label, dataset_label):
        if args.output_scores is None:
            return
        path = args.output_scores / f"{ckpt_stem}{tag}__{sampler_label}__{dataset_label}.npz"
        np.savez_compressed(path, scores=scores)

    def static_scores(loader):
        es = []
        with torch.no_grad():
            for x, _ in loader:
                es.append((-net.f(x.to(device))).cpu().numpy())
        return np.concatenate(es)

    def refine_scores(loader, refine_fn, label):
        es = []
        for x, _ in tqdm(loader, desc=label, leave=False):
            x_refined = refine_fn(x.to(device))
            with torch.no_grad():
                es.append((-net.f(x_refined)).cpu().numpy())
        return np.concatenate(es)

    results = {"checkpoint": ckpt_stem, "epoch": epoch}

    static_in = static_scores(cifar_loader) if args.sampler in ("static", "all") else None
    if static_in is not None:
        dump(static_in, "static", "cifar10")
    refine_in_cache = {}
    for label, fn in samplers:
        refine_in_cache[label] = refine_scores(cifar_loader, fn, f"cifar10/{label}")
        dump(refine_in_cache[label], label, "cifar10")

    for ood_name, ood_loader in ood_loaders.items():
        results[ood_name] = {}

        if static_in is not None:
            out = static_scores(ood_loader)
            dump(out, "static", ood_name)
            labels = np.concatenate([np.zeros(len(static_in)), np.ones(len(out))])
            scores = np.concatenate([static_in, out])
            precision, recall, _ = precision_recall_curve(labels, scores)
            results[ood_name]["static"] = {
                "auroc": float(roc_auc_score(labels, scores)),
                "aupr": float(auc(recall, precision)),
                "energy_in_mean": float(static_in.mean()),
                "energy_out_mean": float(out.mean()),
                "inverted": bool(out.mean() < static_in.mean()),
            }
            print(f"  [static]   {ood_name:10s}  AUROC={results[ood_name]['static']['auroc']:.4f}")

        for label, fn in samplers:
            out = refine_scores(ood_loader, fn, f"{ood_name}/{label}")
            dump(out, label, ood_name)
            in_ = refine_in_cache[label]
            labels = np.concatenate([np.zeros(len(in_)), np.ones(len(out))])
            scores = np.concatenate([in_, out])
            precision, recall, _ = precision_recall_curve(labels, scores)
            results[ood_name][label] = {
                "auroc": float(roc_auc_score(labels, scores)),
                "aupr": float(auc(recall, precision)),
                "energy_in_mean": float(in_.mean()),
                "energy_out_mean": float(out.mean()),
                "inverted": bool(out.mean() < in_.mean()),
            }
            print(f"  [{label:9s}] {ood_name:10s}  AUROC={results[ood_name][label]['auroc']:.4f}")

    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_summary, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[saved] {args.output_summary}")


if __name__ == "__main__":
    main()
