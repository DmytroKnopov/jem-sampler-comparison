"""Canonical Grathwohl buffer-FID for a checkpoint produced by train.py.

The buffer-FID protocol reads the replay buffer out of the checkpoint and
computes FID against the CIFAR-10 training set, without any additional
sampler steps. This matches the protocol Grathwohl et al. (2020) used to
report FID = 38.4: "using the training buffer is exactly the same as
resampling from the model".

    python evaluation/eval_buffer_fid.py \\
        --ckpt-dir runs/sgld_seed42/ckpts \\
        --output runs/sgld_seed42/fid_buffer.json
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
import torchvision
import torchvision.transforms as transforms
import torchvision.utils as vutils
from torch.utils.data import DataLoader
from tqdm import tqdm
from pytorch_fid.fid_score import calculate_fid_given_paths


def cache_reference_images(num_real: int, data_dir: Path, dest: Path, batch_size: int = 100):
    dest.mkdir(parents=True, exist_ok=True)
    if len(list(dest.glob("*.png"))) >= num_real:
        return
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    trainset = torchvision.datasets.CIFAR10(str(data_dir), train=True, download=True, transform=transform)
    loader = DataLoader(trainset, batch_size=batch_size, shuffle=False)
    saved = 0
    for batch, _ in tqdm(loader, total=num_real // batch_size, desc="cache CIFAR-10"):
        if saved >= num_real:
            break
        imgs = (batch * 0.5) + 0.5
        for i in range(imgs.size(0)):
            if saved >= num_real:
                break
            vutils.save_image(imgs[i], dest / f"{saved}.png")
            saved += 1


def dump_buffer(ckpt_path: Path, dest: Path):
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("buffer") is None:
        raise RuntimeError(f"No replay buffer found in {ckpt_path}")
    imgs = torch.clamp((ckpt["buffer"] * 0.5) + 0.5, 0, 1)
    for i in tqdm(range(imgs.size(0)), desc=f"dump {ckpt_path.name}"):
        vutils.save_image(imgs[i], dest / f"{i}.png")
    return ckpt.get("epoch", "?")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt-dir", type=Path, required=True,
                   help="Directory containing ckpt_ep*.pth files")
    p.add_argument("--checkpoints", default="",
                   help="Comma-separated checkpoint filenames; empty = process every ckpt_ep*.pth")
    p.add_argument("--output", type=Path, required=True, help="Path of the output JSON")
    p.add_argument("--data-dir", type=Path, default=Path("data/cifar10"))
    p.add_argument("--num-real", type=int, default=10000)
    p.add_argument("--workspace", type=Path, default=None,
                   help="Scratch directory for cached real images and per-ckpt buffer dumps "
                        "(default: <ckpt-dir>/../fid_workspace)")
    args = p.parse_args()

    workspace = args.workspace or args.ckpt_dir.parent / "fid_workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    real_dir = workspace / f"real_cifar_train_{args.num_real}"

    if args.checkpoints.strip():
        ckpts = [args.ckpt_dir / s.strip() for s in args.checkpoints.split(",")]
    else:
        ckpts = sorted(args.ckpt_dir.glob("ckpt_ep*.pth"))
    if not ckpts:
        raise SystemExit(f"No checkpoints found in {args.ckpt_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_reference_images(args.num_real, args.data_dir, real_dir)

    results = {}
    for ckpt_path in ckpts:
        if not ckpt_path.exists():
            results[ckpt_path.name] = {"error": "missing"}
            continue
        fake_dir = workspace / f"buffer_{ckpt_path.stem}"
        epoch = dump_buffer(ckpt_path, fake_dir)
        fid = calculate_fid_given_paths([str(real_dir), str(fake_dir)],
                                        batch_size=50, device=device, dims=2048)
        print(f"  {ckpt_path.name}  ep={epoch}  FID = {fid:.4f}")
        results[ckpt_path.name] = {"fid": float(fid), "epoch": epoch}

        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
    print(f"[saved] {args.output}")


if __name__ == "__main__":
    main()
