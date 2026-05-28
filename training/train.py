"""Train a JEM on CIFAR-10 with either SGLD or Predictor-Corrector sampling.

    python training/train.py --sampler sgld --seed 42 --output-dir runs/sgld_seed42
    python training/train.py --sampler pc   --seed 42 --output-dir runs/pc_seed42
    python training/train.py --sampler pc   --seed 123 --output-dir runs/pc_seed123

Both samplers receive the same 40 gradient evaluations per minibatch and
identical hyperparameters (Grathwohl et al. 2020). See README for the full
recipe; see the paper for the comparison results.
"""
from __future__ import annotations

import argparse
import json
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.utils as vutils


# Canonical Grathwohl 2020 hyperparameters.
LR = 1e-4
WEIGHT_DECAY = 5e-4
BATCH_SIZE = 64
DECAY_EPOCHS = [50, 100]
DECAY_RATE = 0.3
SAMPLER_STEP_SIZE = 1.0
SAMPLER_NOISE_STD = 0.01
SAMPLER_TOTAL_GRAD_EVALS = 40
PC_K_C = 1
assert SAMPLER_TOTAL_GRAD_EVALS % (1 + PC_K_C) == 0, \
    "PC budget must divide evenly: SAMPLER_TOTAL_GRAD_EVALS / (1 + PC_K_C) must be an integer"
PC_N_OUTER = SAMPLER_TOTAL_GRAD_EVALS // (1 + PC_K_C)
BUFFER_SIZE = 10000
REINIT_FREQ = 0.05
INPUT_NOISE_SIGMA = 0.03

# Abort the run if a single epoch contains more than 50% loss-panic batches:
# this is the structural divergence signature documented in Grathwohl App. H.3.
LOSS_PANIC_THRESHOLD = 1e4
MASS_PANIC_RATIO = 0.5

# Early-stop a clearly broken hyperparameter configuration.
PILOT_EPOCH = 25
PILOT_MIN_TEST_ACC = 0.70
PILOT_MIN_GAP = -0.3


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
    """WideResNet-28-10 with no normalization layers.

    Keep this in sync with evaluation/eval_ood.py:WideResNet.
    """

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
    """Energy = -logsumexp(classifier logits)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def classify(self, x):
        return self.model(x)

    def f(self, x):
        return self.classify(x).logsumexp(dim=1)


class ReplayBuffer:
    def __init__(self, size, device):
        self.size = size
        self.device = device
        self.data = torch.FloatTensor(size, 3, 32, 32).uniform_(-1, 1)

    def sample(self, n):
        idx = torch.randint(0, self.size, (n,))
        return self.data[idx].to(self.device), idx

    def add(self, x, idx):
        self.data[idx] = x.detach().cpu()


def sample_p_0(buffer, bs, device):
    buf, idx = buffer.sample(bs)
    reinit = (torch.rand(bs) < REINIT_FREQ).float().view(-1, 1, 1, 1).to(device)
    noise = torch.FloatTensor(bs, 3, 32, 32).uniform_(-1, 1).to(device)
    return reinit * noise + (1 - reinit) * buf, idx


def sgld_sample(net, buffer, bs, device):
    """K-step SGLD with constant noise (Grathwohl 2020)."""
    init, idx = sample_p_0(buffer, bs, device)
    x = init.detach().clone().requires_grad_(True)
    net.eval()
    for _ in range(SAMPLER_TOTAL_GRAD_EVALS):
        g = torch.autograd.grad(net.f(x).sum(), [x])[0]
        x.data = (x.data + SAMPLER_STEP_SIZE * g
                  + SAMPLER_NOISE_STD * torch.randn_like(x)).clamp_(-1, 1)
    net.train()
    return x.detach(), idx


def pc_sample(net, buffer, bs, device):
    """Predictor-Corrector sampler (Song et al. 2021) at fixed sigma.

    Each outer iteration: one deterministic predictor step + ``PC_K_C``
    stochastic corrector steps. Total grad evaluations match SGLD's K=40.
    """
    init, idx = sample_p_0(buffer, bs, device)
    x = init.detach().clone().requires_grad_(True)
    net.eval()
    for _ in range(PC_N_OUTER):
        g = torch.autograd.grad(net.f(x).sum(), [x])[0]
        x.data = (x.data + SAMPLER_STEP_SIZE * g).clamp_(-1, 1)
        for _ in range(PC_K_C):
            g = torch.autograd.grad(net.f(x).sum(), [x])[0]
            x.data = (x.data + SAMPLER_STEP_SIZE * g
                      + SAMPLER_NOISE_STD * torch.randn_like(x)).clamp_(-1, 1)
    net.train()
    return x.detach(), idx


def find_latest_checkpoint(ckpt_dir: Path):
    files = sorted(ckpt_dir.glob("ckpt_ep*.pth"))
    latest = ckpt_dir / "ckpt_latest.pth"
    best_epoch, best_path = -1, None
    for p in files:
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            if ck["epoch"] > best_epoch:
                best_epoch, best_path = ck["epoch"], p
        except Exception:
            pass
    if latest.exists():
        try:
            ck = torch.load(latest, map_location="cpu", weights_only=False)
            if ck["epoch"] > best_epoch:
                best_epoch, best_path = ck["epoch"], latest
        except Exception:
            pass
    return best_path, best_epoch


def train(sampler: str, seed: int, output_dir: Path, data_dir: Path,
          epochs: int, num_workers: int):
    preempt = {"flag": False}

    def handle_sigterm(_signum, _frame):
        preempt["flag"] = True
        print("[PREEMPT] SIGTERM received; will checkpoint after this batch.", flush=True)

    signal.signal(signal.SIGTERM, handle_sigterm)

    ckpt_dir = output_dir / "ckpts"
    sample_dir = output_dir / "samples"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / "train_log.jsonl"
    config_file = output_dir / "config.json"

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(config_file, "w") as f:
        json.dump({
            "sampler": sampler, "seed": seed,
            "epochs": epochs, "batch_size": BATCH_SIZE,
            "lr": LR, "weight_decay": WEIGHT_DECAY,
            "decay_epochs": DECAY_EPOCHS, "decay_rate": DECAY_RATE,
            "sampler_step_size": SAMPLER_STEP_SIZE,
            "sampler_noise_std": SAMPLER_NOISE_STD,
            "sampler_total_grad_evals": SAMPLER_TOTAL_GRAD_EVALS,
            "pc_n_outer": PC_N_OUTER if sampler == "pc" else None,
            "pc_k_c": PC_K_C if sampler == "pc" else None,
            "buffer_size": BUFFER_SIZE, "reinit_freq": REINIT_FREQ,
            "input_noise_sigma": INPUT_NOISE_SIGMA,
        }, f, indent=2)

    transform_train = transforms.Compose([
        transforms.Pad(4, padding_mode="reflect"),
        transforms.RandomCrop(32),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        transforms.Lambda(lambda x: x + INPUT_NOISE_SIGMA * torch.randn_like(x)),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    trainset = torchvision.datasets.CIFAR10(str(data_dir), train=True, download=True, transform=transform_train)
    testset = torchvision.datasets.CIFAR10(str(data_dir), train=False, download=True, transform=transform_test)
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=num_workers, drop_last=True,
    )
    testloader = torch.utils.data.DataLoader(testset, batch_size=200, shuffle=False, num_workers=num_workers)
    n_batches = len(trainloader)

    net = JEM(WideResNet(28, 10, 10)).to(device)
    optimizer = optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=DECAY_EPOCHS, gamma=DECAY_RATE)
    buffer = ReplayBuffer(BUFFER_SIZE, device)

    start_epoch = 0
    ckpt_path, ckpt_epoch = find_latest_checkpoint(ckpt_dir)
    if ckpt_path is not None:
        print(f"[RESUME] {ckpt_path} (epoch {ckpt_epoch})")
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        net.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if ck.get("buffer") is not None:
            buffer.data = ck["buffer"].cpu()
        start_epoch = ckpt_epoch + 1
        del ck

    sample_fn = sgld_sample if sampler == "sgld" else pc_sample

    def log_row(row):
        with open(log_file, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(" | ".join(f"{k}={v}" for k, v in row.items()), flush=True)

    @torch.no_grad()
    def eval_test_acc():
        net.eval()
        correct = total = 0
        for x, y in testloader:
            x, y = x.to(device), y.to(device)
            correct += (net.classify(x).argmax(1) == y).sum().item()
            total += y.size(0)
        net.train()
        return correct / total

    def save_checkpoint(epoch, filename):
        path = ckpt_dir / filename
        torch.save({
            "model": net.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "buffer": buffer.data,
            "epoch": epoch,
            "sampler": sampler,
            "seed": seed,
        }, path)

    t_start = time.time()
    for epoch in range(start_epoch, epochs):
        t_ep = time.time()
        net.train()
        running = {"loss": 0.0, "clf": 0.0, "gen": 0.0,
                   "f_real": 0.0, "f_fake": 0.0, "gap": 0.0,
                   "acc_tr": 0.0, "n": 0, "n_panics": 0, "max_grad_norm": 0.0}

        for it, (x_real, y_real) in enumerate(trainloader):
            if preempt["flag"]:
                save_checkpoint(epoch - 1 if epoch > start_epoch else start_epoch, "ckpt_latest.pth")
                log_row({"event": "preempted", "epoch": epoch, "iter": it})
                return "PREEMPTED"

            x_real, y_real = x_real.to(device), y_real.to(device)
            x_fake, buf_idx = sample_fn(net, buffer, BATCH_SIZE, device)
            buffer.add(x_fake, buf_idx)

            optimizer.zero_grad()
            logits_real = net.classify(x_real)
            f_real = logits_real.logsumexp(dim=1)
            f_fake = net.classify(x_fake).logsumexp(dim=1)
            loss_clf = F.cross_entropy(logits_real, y_real)
            loss_gen = -(f_real.mean() - f_fake.mean())
            loss = loss_clf + loss_gen

            if not torch.isfinite(loss):
                log_row({"event": "nan_abort", "epoch": epoch, "iter": it})
                return "ABORTED_NAN"

            if abs(loss.item()) > LOSS_PANIC_THRESHOLD:
                running["n_panics"] += 1
                optimizer.zero_grad()
                continue

            loss.backward()
            with torch.no_grad():
                grad_norm = sum(p.grad.data.norm(2).item() ** 2
                                for p in net.parameters() if p.grad is not None) ** 0.5
            running["max_grad_norm"] = max(running["max_grad_norm"], grad_norm)
            optimizer.step()

            with torch.no_grad():
                pred = logits_real.argmax(dim=1)
                running["acc_tr"] += (pred == y_real).sum().item()
                running["n"] += y_real.size(0)
                running["clf"] += loss_clf.item() * y_real.size(0)
                running["gen"] += loss_gen.item() * y_real.size(0)
                running["loss"] += loss.item() * y_real.size(0)
                running["f_real"] += f_real.mean().item() * y_real.size(0)
                running["f_fake"] += f_fake.mean().item() * y_real.size(0)
                running["gap"] += (f_real.mean() - f_fake.mean()).item() * y_real.size(0)

            if it % 100 == 0:
                print(f"  ep {epoch:3d} it {it:4d}  loss={loss.item():.3f}  "
                      f"gap={(f_real.mean() - f_fake.mean()).item():+.3f}  "
                      f"grad={grad_norm:.2f}", flush=True)

        if running["n_panics"] > MASS_PANIC_RATIO * n_batches:
            log_row({"event": "catastrophic_divergence", "epoch": epoch,
                     "n_panics": running["n_panics"], "n_batches": n_batches})
            return "ABORTED_DIVERGENCE"

        N = max(running["n"], 1)
        avg = {k: running[k] / N for k in ["clf", "gen", "loss", "f_real", "f_fake", "gap"]}
        acc_te = eval_test_acc()
        log_row({
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "loss": round(avg["loss"], 4),
            "clf": round(avg["clf"], 4),
            "gen": round(avg["gen"], 4),
            "f_real": round(avg["f_real"], 3),
            "f_fake": round(avg["f_fake"], 3),
            "gap": round(avg["gap"], 3),
            "acc_tr": round(running["acc_tr"] / N, 4),
            "acc_te": round(acc_te, 4),
            "n_panics": running["n_panics"],
            "max_grad_norm": round(running["max_grad_norm"], 2),
            "ep_sec": round(time.time() - t_ep, 1),
        })

        scheduler.step()

        with torch.no_grad():
            buf_vis, _ = buffer.sample(64)
            vutils.save_image((buf_vis + 1) / 2.0, sample_dir / f"ep_{epoch:03d}.png", nrow=8)

        save_checkpoint(epoch, "ckpt_latest.pth")
        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            save_checkpoint(epoch, f"ckpt_ep{epoch:03d}.pth")

        if epoch + 1 == PILOT_EPOCH and start_epoch < PILOT_EPOCH:
            if acc_te < PILOT_MIN_TEST_ACC or avg["gap"] < PILOT_MIN_GAP:
                log_row({"event": "pilot_fail", "epoch": epoch,
                         "acc_te": acc_te, "gap": avg["gap"]})
                return "ABORTED_PILOT"

    print(f"[DONE] {(time.time() - t_start) / 3600:.2f} hours")
    return "OK"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sampler", required=True, choices=["sgld", "pc"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--output-dir", type=Path, required=True,
                   help="Where to write checkpoints, samples, train_log.jsonl, config.json")
    p.add_argument("--data-dir", type=Path, default=Path("data/cifar10"),
                   help="Local CIFAR-10 cache (downloaded by torchvision on first run)")
    p.add_argument("--num-workers", type=int, default=2)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args.sampler, args.seed, args.output_dir, args.data_dir,
          args.epochs, args.num_workers)
