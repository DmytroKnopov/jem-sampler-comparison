"""Paired-bootstrap CI on delta-AUROC across the article's four canonical runs.

Reads per-image score dumps from data/ood_scores and writes
data/tables/paired_bootstrap.json.

    python evaluation/paired_bootstrap.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

SCORES_DIR = Path("data/ood_scores")
OUTPUT_PATH = Path("data/tables/paired_bootstrap.json")
OOD_DATASETS = ["svhn", "cifar100", "dtd", "lsun", "isun"]
N_BOOTSTRAP = 3000
RNG_SEED = 0

# (sampler, seed, margin-10 checkpoint). Margin-10 = approx. 10 epochs before
# the run's catastrophic divergence (within +/-2 epochs because of the 5-epoch
# save cadence).
RUNS = {
    "sgld42":  {"sampler": "sgld", "seed": 42,  "ckpt": "ckpt_ep104"},
    "sgld123": {"sampler": "sgld", "seed": 123, "ckpt": "ckpt_ep109"},
    "pc42":    {"sampler": "pc",   "seed": 42,  "ckpt": "ckpt_ep119"},
    "pc123":   {"sampler": "pc",   "seed": 123, "ckpt": "ckpt_ep104"},
}

COMPARISONS = [
    ("sgld42", "sgld123"),  # within-method (SGLD between seeds)
    ("pc42",   "pc123"),    # within-method (PC between seeds)
    ("sgld42", "pc42"),
    ("sgld42", "pc123"),
    ("sgld123", "pc42"),
    ("sgld123", "pc123"),
]


def score_path(run_id: str, dataset: str) -> Path:
    r = RUNS[run_id]
    return SCORES_DIR / f"{r['ckpt']}_{r['sampler']}_seed{r['seed']}__static__{dataset}.npz"


def load_scores(path: Path) -> np.ndarray:
    with np.load(path) as f:
        return f["scores"].astype(np.float64)


def fast_auroc(in_scores: np.ndarray, out_scores: np.ndarray) -> float:
    """Mann-Whitney U-based AUROC = P(out > in)."""
    n_in, n_out = len(in_scores), len(out_scores)
    ranks = rankdata(np.concatenate([in_scores, out_scores]), method="average")
    return float((ranks[n_in:].sum() - n_out * (n_out + 1) / 2) / (n_in * n_out))


def paired_bootstrap(in_a, out_a, in_b, out_b, n_boot=N_BOOTSTRAP, seed=RNG_SEED) -> dict:
    """Joint resample of in- and out-dist indices applied to both A and B.

    This preserves the paired correlation between AUROC_A and AUROC_B and
    yields a tighter CI on the difference than independent resampling.
    """
    assert len(in_a) == len(in_b) and len(out_a) == len(out_b)
    rng = np.random.default_rng(seed)
    n_in, n_out = len(in_a), len(out_a)
    auroc_a = fast_auroc(in_a, out_a)
    auroc_b = fast_auroc(in_b, out_b)
    delta = np.empty(n_boot)
    for i in range(n_boot):
        idx_in = rng.integers(0, n_in, size=n_in)
        idx_out = rng.integers(0, n_out, size=n_out)
        delta[i] = (fast_auroc(in_b[idx_in], out_b[idx_out])
                    - fast_auroc(in_a[idx_in], out_a[idx_out]))
    ci_low, ci_high = np.quantile(delta, [0.025, 0.975])
    return {
        "auroc_a": auroc_a, "auroc_b": auroc_b,
        "delta": float(auroc_b - auroc_a),
        "ci_low": float(ci_low), "ci_high": float(ci_high),
        "p_b_gt_a": float((delta > 0).mean()),
        "n_in": n_in, "n_out": n_out, "n_bootstrap": n_boot,
    }


def macro_bootstrap(in_a, in_b, out_a_by_ds, out_b_by_ds, n_boot=N_BOOTSTRAP, seed=RNG_SEED) -> dict:
    """Joint bootstrap on the macro-averaged AUROC delta across OOD datasets.

    At each iteration we draw one shared in-distribution index vector and an
    independent index vector per OOD dataset, compute Delta_d for each, then
    take the unweighted mean. This gives a proper CI for the macro statistic
    rather than the (invalid) average of per-dataset CI bounds.
    """
    datasets = list(out_a_by_ds.keys())
    n_in = len(in_a)
    n_out = {ds: len(out_a_by_ds[ds]) for ds in datasets}
    rng = np.random.default_rng(seed)
    macro = np.empty(n_boot)
    for i in range(n_boot):
        idx_in = rng.integers(0, n_in, size=n_in)
        in_a_b, in_b_b = in_a[idx_in], in_b[idx_in]
        deltas = []
        for ds in datasets:
            idx_out = rng.integers(0, n_out[ds], size=n_out[ds])
            d = (fast_auroc(in_b_b, out_b_by_ds[ds][idx_out])
                 - fast_auroc(in_a_b, out_a_by_ds[ds][idx_out]))
            deltas.append(d)
        macro[i] = float(np.mean(deltas))
    point = float(np.mean([fast_auroc(in_b, out_b_by_ds[ds]) - fast_auroc(in_a, out_a_by_ds[ds])
                           for ds in datasets]))
    ci_low, ci_high = np.quantile(macro, [0.025, 0.975])
    return {
        "delta": point,
        "ci_low": float(ci_low), "ci_high": float(ci_high),
        "p_b_gt_a": float((macro > 0).mean()),
        "n_datasets": len(datasets), "datasets": datasets, "n_bootstrap": n_boot,
    }


def verdict(r):
    if r["ci_low"] > 0:
        return "B > A"
    if r["ci_high"] < 0:
        return "A > B"
    return "tie"


def run_comparison(a_id: str, b_id: str) -> dict:
    print(f"\n{'=' * 78}\n{a_id}  vs  {b_id}\n{'=' * 78}")
    in_a = load_scores(score_path(a_id, "cifar10"))
    in_b = load_scores(score_path(b_id, "cifar10"))

    per_dataset, usable = {}, []
    for ds in OOD_DATASETS:
        try:
            out_a = load_scores(score_path(a_id, ds))
            out_b = load_scores(score_path(b_id, ds))
        except FileNotFoundError:
            per_dataset[ds] = {"skipped": True}
            continue
        if len(out_a) != len(out_b):
            per_dataset[ds] = {"skipped": True, "n_a": len(out_a), "n_b": len(out_b)}
            continue
        r = paired_bootstrap(in_a, out_a, in_b, out_b)
        per_dataset[ds] = r
        usable.append(ds)
        print(f"  {ds:9s}  d={r['delta']:+.4f}  "
              f"CI=[{r['ci_low']:+.4f},{r['ci_high']:+.4f}]  {verdict(r)}")

    if not usable:
        return {"a": a_id, "b": b_id, "per_dataset": per_dataset,
                "pooled": None, "macro": None}

    out_a_pool = np.concatenate([load_scores(score_path(a_id, ds)) for ds in usable])
    out_b_pool = np.concatenate([load_scores(score_path(b_id, ds)) for ds in usable])
    pooled = paired_bootstrap(in_a, out_a_pool, in_b, out_b_pool)

    out_a_by_ds = {ds: load_scores(score_path(a_id, ds)) for ds in usable}
    out_b_by_ds = {ds: load_scores(score_path(b_id, ds)) for ds in usable}
    macro = macro_bootstrap(in_a, in_b, out_a_by_ds, out_b_by_ds)

    print(f"  pooled    d={pooled['delta']:+.4f}  "
          f"CI=[{pooled['ci_low']:+.4f},{pooled['ci_high']:+.4f}]  {verdict(pooled)}")
    print(f"  macro     d={macro['delta']:+.4f}  "
          f"CI=[{macro['ci_low']:+.4f},{macro['ci_high']:+.4f}]  {verdict(macro)}")

    return {"a": a_id, "b": b_id,
            "per_dataset": per_dataset, "pooled": pooled, "macro": macro}


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results = {f"{a}__vs__{b}": run_comparison(a, b) for a, b in COMPARISONS}
    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[saved] {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
