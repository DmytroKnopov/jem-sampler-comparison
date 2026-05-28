"""Aggregate per-image OOD score dumps into a single CSV + JSON.

    python evaluation/aggregate_results.py

Outputs data/tables/ood_full.{csv,json} with one AUROC + AUPR row per
(checkpoint, sampler, seed, scoring, ood_dataset) tuple.
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc

SCORES_DIR = Path("data/ood_scores")
TABLES_DIR = Path("data/tables")

# File naming: ckpt_epNNN_{sampler}_seed{S}__{scoring}__{dataset}.npz
PATTERN = re.compile(
    r"^(?P<ckpt>ckpt_ep\d+)_(?P<sampler>sgld|pc)_seed(?P<seed>\d+)"
    r"__(?P<scoring>static|sgld|pc_kc\d+)"
    r"__(?P<dataset>cifar10|svhn|cifar100|dtd|lsun|isun)\.npz$"
)


def main():
    if not SCORES_DIR.is_dir():
        raise FileNotFoundError(SCORES_DIR)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    grouped = defaultdict(dict)
    for path in sorted(SCORES_DIR.glob("*.npz")):
        m = PATTERN.match(path.name)
        if m is None:
            continue
        key = (m["ckpt"], m["sampler"], int(m["seed"]), m["scoring"])
        with np.load(path) as f:
            grouped[key][m["dataset"]] = f["scores"].astype(np.float64)

    rows = []
    for (ckpt, sampler, seed, scoring), by_ds in sorted(grouped.items()):
        in_scores = by_ds.get("cifar10")
        if in_scores is None:
            continue
        for ds, out_scores in by_ds.items():
            if ds == "cifar10":
                continue
            labels = np.concatenate([np.zeros(len(in_scores)), np.ones(len(out_scores))])
            scores = np.concatenate([in_scores, out_scores])
            precision, recall, _ = precision_recall_curve(labels, scores)
            rows.append({
                "checkpoint": ckpt, "sampler": sampler, "seed": seed,
                "scoring": scoring, "ood_dataset": ds,
                "auroc": float(roc_auc_score(labels, scores)),
                "aupr": float(auc(recall, precision)),
                "energy_in_mean": float(in_scores.mean()),
                "energy_out_mean": float(out_scores.mean()),
                "inverted": bool(out_scores.mean() < in_scores.mean()),
                "n_in": int(len(in_scores)), "n_out": int(len(out_scores)),
            })

    if not rows:
        raise RuntimeError(f"No matching score files in {SCORES_DIR}")

    csv_path = TABLES_DIR / "ood_full.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_blob = defaultdict(dict)
    for r in rows:
        key = f"{r['sampler']}_seed{r['seed']}_{r['checkpoint']}_{r['scoring']}"
        json_blob[key][r["ood_dataset"]] = {k: r[k] for k in
            ["auroc", "aupr", "energy_in_mean", "energy_out_mean", "inverted"]}
    json_path = TABLES_DIR / "ood_full.json"
    with open(json_path, "w") as f:
        json.dump(json_blob, f, indent=2)

    print(f"Wrote {csv_path}  ({len(rows)} rows)")
    print(f"Wrote {json_path}  ({len(json_blob)} buckets)")

    print("\nStatic-scoring macro-5 AUROC per run:")
    macros = defaultdict(list)
    for r in rows:
        if r["scoring"] == "static" and r["ood_dataset"] in {"svhn", "cifar100", "dtd", "lsun", "isun"}:
            macros[(r["sampler"], r["seed"], r["checkpoint"])].append(r["auroc"])
    for (sampler, seed, ckpt), aurocs in sorted(macros.items()):
        if len(aurocs) == 5:
            print(f"  {sampler:>4} seed {seed:>3}  {ckpt}  macro-5 = {np.mean(aurocs):.4f}")


if __name__ == "__main__":
    main()
