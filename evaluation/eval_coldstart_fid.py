"""Seeded cold-start generation quality (FID and KID) for SGLD vs the PC adaptation.

Unlike the buffer-FID protocol, this starts from uniform noise with no replay
buffer, at a matched gradient-evaluation budget: SGLD takes ``--grad-evals``
noisy Langevin steps, the PC adaptation takes ``grad_evals / (1 + K_c)`` outer
iterations of one deterministic predictor step plus K_c noisy corrector steps.
Both samplers consume the same initial-noise stream within a seed, so the
difference is paired; repeat over several seeds to separate the method effect
from generation noise.

    python evaluation/eval_coldstart_fid.py \\
        --ckpt runs/sgld_seed42/ckpts/ckpt_ep104.pth \\
        --gen-seeds 0 1 2 \\
        --output data/tables/fid_kid_seeded.json

KID requires ``clean-fid``; pass --no-kid to skip it. Note that pytorch-fid
calls ``scipy.linalg.sqrtm(..., disp=False)``, which SciPy removed in 1.16, so
this script needs ``scipy<1.16``.
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics as st
from pathlib import Path

import torch
import torchvision
import torchvision.transforms as transforms
import torchvision.utils as vutils
from torch.utils.data import DataLoader
from tqdm import tqdm
from pytorch_fid.fid_score import calculate_fid_given_paths

from eval_ood import JEM, WideResNet


def cache_reference_images(num_real: int, data_dir: Path, dest: Path, batch_size: int = 100):
    dest.mkdir(parents=True, exist_ok=True)
    if len(list(dest.glob("*.png"))) >= num_real:
        return
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    trainset = torchvision.datasets.CIFAR10(str(data_dir), train=True, download=True,
                                            transform=transform)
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


def sgld_sample(net, x_init, n_steps, alpha, sigma):
    x = x_init.clone().detach().requires_grad_(True)
    for _ in range(n_steps):
        grad = torch.autograd.grad(net.f(x).sum(), [x], retain_graph=False)[0]
        with torch.no_grad():
            x.data = x.data + alpha * grad + sigma * torch.randn_like(x)
            x.data.clamp_(-1, 1)
    return x.detach()


def pc_sample(net, x_init, n_outer, k_c, alpha, sigma):
    x = x_init.clone().detach().requires_grad_(True)
    for _ in range(n_outer):
        grad = torch.autograd.grad(net.f(x).sum(), [x], retain_graph=False)[0]
        with torch.no_grad():
            x.data = x.data + alpha * grad          # predictor: deterministic
            x.data.clamp_(-1, 1)
        for _ in range(k_c):
            grad = torch.autograd.grad(net.f(x).sum(), [x], retain_graph=False)[0]
            with torch.no_grad():
                x.data = x.data + alpha * grad + sigma * torch.randn_like(x)
                x.data.clamp_(-1, 1)
    return x.detach()


def generate(net, sampler, out_dir: Path, n_samples, batch_size, grad_evals,
             k_c, alpha, sigma, gen_seed, device):
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    # A dedicated generator feeds only the initial-noise draws, so both samplers
    # see identical x_init sequences under the same seed regardless of how many
    # Langevin-noise draws each consumes.
    torch.manual_seed(gen_seed)
    g_init = torch.Generator(device=device).manual_seed(gen_seed)
    n_outer = grad_evals // (1 + k_c)
    saved = 0
    for _ in tqdm(range((n_samples + batch_size - 1) // batch_size),
                  desc=f"{sampler} seed={gen_seed}"):
        bs = min(batch_size, n_samples - saved)
        x_init = torch.empty(bs, 3, 32, 32, device=device).uniform_(-1, 1, generator=g_init)
        x_gen = (sgld_sample(net, x_init, grad_evals, alpha, sigma) if sampler == "sgld"
                 else pc_sample(net, x_init, n_outer, k_c, alpha, sigma))
        imgs = torch.clamp((x_gen.cpu() * 0.5) + 0.5, 0, 1)
        for i in range(imgs.size(0)):
            vutils.save_image(imgs[i], out_dir / f"{saved}.png")
            saved += 1


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--gen-seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n-samples", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--grad-evals", type=int, default=1000)
    p.add_argument("--corrector-steps", type=int, default=1, help="K_c for the PC adaptation")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--sigma", type=float, default=0.01)
    p.add_argument("--no-kid", action="store_true")
    p.add_argument("--data-dir", type=Path, default=Path("data/cifar10"))
    p.add_argument("--workspace", type=Path, default=Path("data/coldstart_workspace"))
    p.add_argument("--output", type=Path, default=Path("data/tables/fid_kid_seeded.json"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = JEM(WideResNet(28, 10, 10)).to(device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    net.load_state_dict(ck["model"])
    net.eval()

    real_dir = args.workspace / f"real_{args.n_samples}"
    cache_reference_images(args.n_samples, args.data_dir, real_dir, args.batch_size)

    per_seed = {}
    for seed in args.gen_seeds:
        per_seed[str(seed)] = {}
        for sampler in ("sgld", "pc"):
            fake_dir = args.workspace / f"fake_{sampler}_s{seed}"
            generate(net, sampler, fake_dir, args.n_samples, args.batch_size,
                     args.grad_evals, args.corrector_steps, args.alpha, args.sigma,
                     seed, device)
            fid = calculate_fid_given_paths([str(real_dir), str(fake_dir)],
                                            batch_size=50, device=device, dims=2048)
            entry = {"fid": float(fid)}
            if not args.no_kid:
                from cleanfid import fid as cleanfid
                entry["kid"] = float(cleanfid.compute_kid(str(real_dir), str(fake_dir),
                                                          device=device))
            per_seed[str(seed)][sampler] = entry
            kid_str = f"  KID = {entry['kid']:.6f}" if "kid" in entry else ""
            print(f"  seed {seed}  {sampler.upper():4s}: FID = {fid:.4f}{kid_str}")

    sg_f = [per_seed[s]["sgld"]["fid"] for s in per_seed]
    pc_f = [per_seed[s]["pc"]["fid"] for s in per_seed]
    d_f = [p - s for p, s in zip(pc_f, sg_f)]
    summary = {
        "sgld_fid_mean": st.mean(sg_f), "pc_fid_mean": st.mean(pc_f),
        "delta_fid_mean": st.mean(d_f),
        "delta_fid_min": min(d_f), "delta_fid_max": max(d_f),
    }
    if len(sg_f) > 1:
        summary |= {"sgld_fid_sd": st.stdev(sg_f), "pc_fid_sd": st.stdev(pc_f),
                    "delta_fid_sd": st.stdev(d_f)}
    if not args.no_kid:
        sg_k = [per_seed[s]["sgld"]["kid"] for s in per_seed]
        pc_k = [per_seed[s]["pc"]["kid"] for s in per_seed]
        summary |= {"sgld_kid_mean": st.mean(sg_k), "pc_kid_mean": st.mean(pc_k),
                    "delta_kid_mean": st.mean([p - s for p, s in zip(pc_k, sg_k)])}
        if len(sg_k) > 1:
            summary |= {"sgld_kid_sd": st.stdev(sg_k), "pc_kid_sd": st.stdev(pc_k)}

    print(f"\n  SGLD FID {summary['sgld_fid_mean']:.2f}  "
          f"PC FID {summary['pc_fid_mean']:.2f}  "
          f"paired delta {summary['delta_fid_mean']:+.2f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({
            "protocol": f"cold-start generation, {args.n_samples} samples, "
                        f"{args.grad_evals} grad evals, paired initial-noise seeds "
                        f"{args.gen_seeds}",
            "checkpoint": str(args.ckpt),
            "metrics": "FID via pytorch-fid (2048-dim Inception pool3); KID via clean-fid",
            "per_seed": per_seed,
            "summary": summary,
        }, f, indent=2)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
