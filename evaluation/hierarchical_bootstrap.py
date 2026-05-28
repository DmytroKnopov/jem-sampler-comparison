"""Hierarchical (seed x image) bootstrap + Welch TOST equivalence test.

The per-image paired bootstrap only resamples test images, so its CI reflects
within-checkpoint scoring noise. For method-level claims the relevant
uncertainty is between-seed dispersion; this script estimates it by
resampling seeds (outer) and image indices (inner) jointly.

    python evaluation/hierarchical_bootstrap.py

Output: data/tables/hierarchical_bootstrap.{json,md}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, t as student_t

SCORES_DIR = Path("data/ood_scores")
TABLES_DIR = Path("data/tables")
OOD_DATASETS = ["svhn", "cifar100", "dtd", "lsun", "isun"]
TOST_MARGIN = 0.01
N_BOOTSTRAP = 3000
RNG_SEED = 0

SGLD_RUNS = [
    {"label": "SGLD@42 (ep 105)",  "stem": "ckpt_ep104_sgld_seed42"},
    {"label": "SGLD@123 (ep 110)", "stem": "ckpt_ep109_sgld_seed123"},
]
PC_RUNS = [
    {"label": "PC@42 (ep 120)",  "stem": "ckpt_ep119_pc_seed42"},
    {"label": "PC@123 (ep 105)", "stem": "ckpt_ep104_pc_seed123"},
]


def load_scores(stem: str, dataset: str) -> np.ndarray:
    path = SCORES_DIR / f"{stem}__static__{dataset}.npz"
    with np.load(path) as f:
        return f["scores"].astype(np.float64)


def fast_auroc(in_scores: np.ndarray, out_scores: np.ndarray) -> float:
    n_in, n_out = len(in_scores), len(out_scores)
    ranks = rankdata(np.concatenate([in_scores, out_scores]), method="average")
    return float((ranks[n_in:].sum() - n_out * (n_out + 1) / 2) / (n_in * n_out))


def load_run(stem: str) -> dict:
    in_s = load_scores(stem, "cifar10")
    out_s = {ds: load_scores(stem, ds) for ds in OOD_DATASETS}
    auroc = {ds: fast_auroc(in_s, out_s[ds]) for ds in OOD_DATASETS}
    return {"in": in_s, "out": out_s, "auroc": auroc,
            "macro5": float(np.mean(list(auroc.values())))}


def hierarchical(sgld_runs, pc_runs, n_boot=N_BOOTSTRAP, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    n_in = len(sgld_runs[0]["in"])
    n_out = {ds: len(sgld_runs[0]["out"][ds]) for ds in OOD_DATASETS}
    macro = np.empty(n_boot)
    per_ds = {ds: np.empty(n_boot) for ds in OOD_DATASETS}

    for b in range(n_boot):
        # Outer: sample 2 seeds per method with replacement.
        sgld_idx = rng.integers(0, len(sgld_runs), size=2)
        pc_idx = rng.integers(0, len(pc_runs), size=2)
        # Inner: shared image indices for paired structure.
        idx_in = rng.integers(0, n_in, size=n_in)
        idx_out = {ds: rng.integers(0, n_out[ds], size=n_out[ds]) for ds in OOD_DATASETS}

        def macro_for(run_idx, runs):
            ms, per = [], {ds: [] for ds in OOD_DATASETS}
            for i in run_idx:
                r = runs[i]
                in_b = r["in"][idx_in]
                per_seed = []
                for ds in OOD_DATASETS:
                    a = fast_auroc(in_b, r["out"][ds][idx_out[ds]])
                    per_seed.append(a)
                    per[ds].append(a)
                ms.append(float(np.mean(per_seed)))
            return float(np.mean(ms)), {ds: float(np.mean(v)) for ds, v in per.items()}

        sgld_m, sgld_pd = macro_for(sgld_idx, sgld_runs)
        pc_m, pc_pd = macro_for(pc_idx, pc_runs)
        macro[b] = pc_m - sgld_m
        for ds in OOD_DATASETS:
            per_ds[ds][b] = pc_pd[ds] - sgld_pd[ds]

    def summary(boot):
        return {
            "mean": float(boot.mean()),
            "ci_low": float(np.quantile(boot, 0.025)),
            "ci_high": float(np.quantile(boot, 0.975)),
            "p_pc_gt_sgld": float((boot > 0).mean()),
        }

    return {"macro5": summary(macro),
            "per_ds": {ds: summary(per_ds[ds]) for ds in OOD_DATASETS},
            "n_bootstrap": n_boot}


def welch_tost(sgld_macro: list, pc_macro: list, margin=TOST_MARGIN):
    """Schuirmann's TOST: reject equivalence at alpha=0.05 if both p_low and
    p_high are below 0.05. With n=2 per group the test is underpowered at any
    practical margin and the result is reported alongside the small df flag.
    """
    a = np.asarray(sgld_macro)
    b = np.asarray(pc_macro)
    n_a, n_b = len(a), len(b)
    se = np.sqrt(a.var(ddof=1) / n_a + b.var(ddof=1) / n_b)
    if se == 0:
        return {"underpowered": True, "reason": "zero between-seed variance"}
    df_num = (a.var(ddof=1) / n_a + b.var(ddof=1) / n_b) ** 2
    df_den = (a.var(ddof=1) ** 2) / (n_a ** 2 * (n_a - 1)) + (b.var(ddof=1) ** 2) / (n_b ** 2 * (n_b - 1))
    df = df_num / df_den
    diff = b.mean() - a.mean()
    p_low = 1.0 - student_t.cdf((diff + margin) / se, df=df)
    p_high = student_t.cdf((diff - margin) / se, df=df)
    return {
        "diff": float(diff), "se": float(se), "df": float(df), "margin": margin,
        "p_low": float(p_low), "p_high": float(p_high),
        "p_tost": float(max(p_low, p_high)),
        "equivalent_at_alpha_0.05": bool(p_low < 0.05 and p_high < 0.05),
        "n_sgld": n_a, "n_pc": n_b,
    }


def main():
    sgld = [{**r, **load_run(r["stem"])} for r in SGLD_RUNS]
    pc = [{**r, **load_run(r["stem"])} for r in PC_RUNS]

    print("Per-run macro-5 AUROC:")
    for r in sgld + pc:
        print(f"  {r['label']:<24}  macro-5 = {r['macro5']:.4f}")

    sgld_macro = [r["macro5"] for r in sgld]
    pc_macro = [r["macro5"] for r in pc]
    print(f"\n  SGLD mean={np.mean(sgld_macro):.4f}  range={max(sgld_macro)-min(sgld_macro):.4f}")
    print(f"  PC   mean={np.mean(pc_macro):.4f}  range={max(pc_macro)-min(pc_macro):.4f}")
    print(f"  Method shift PC - SGLD = {np.mean(pc_macro) - np.mean(sgld_macro):+.4f}")

    print(f"\nHierarchical bootstrap, B={N_BOOTSTRAP}...")
    hier = hierarchical(sgld, pc)
    h = hier["macro5"]
    print(f"  macro-5: mean={h['mean']:+.4f}  "
          f"95% CI=[{h['ci_low']:+.4f},{h['ci_high']:+.4f}]  "
          f"P(PC>SGLD)={h['p_pc_gt_sgld']:.3f}")
    for ds in OOD_DATASETS:
        h = hier["per_ds"][ds]
        print(f"  {ds:>9}: mean={h['mean']:+.4f}  "
              f"CI=[{h['ci_low']:+.4f},{h['ci_high']:+.4f}]")

    tost = welch_tost(sgld_macro, pc_macro)
    print(f"\nWelch TOST at margin +/-{TOST_MARGIN}:")
    print(f"  p_tost={tost['p_tost']:.4f}  df={tost['df']:.2f}  "
          f"equivalent={tost['equivalent_at_alpha_0.05']}")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "config": {"tost_margin": TOST_MARGIN, "n_bootstrap": N_BOOTSTRAP,
                   "sgld_runs": [r["label"] for r in sgld],
                   "pc_runs": [r["label"] for r in pc]},
        "point_estimates": {
            "sgld_macro5": sgld_macro,
            "pc_macro5": pc_macro,
            "per_run_auroc": {r["label"]: r["auroc"] for r in sgld + pc},
        },
        "hierarchical_bootstrap": hier,
        "tost": tost,
    }
    json_path = TABLES_DIR / "hierarchical_bootstrap.json"
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)

    md = [
        "# Hierarchical bootstrap (seed x image) + Welch TOST\n\n",
        f"Margin-10 checkpoints. TOST margin: +/-{TOST_MARGIN}. "
        f"Bootstrap iterations: {N_BOOTSTRAP}.\n\n",
        "## Per-run macro-5 AUROC\n\n",
        "| Run | SVHN | CIFAR-100 | DTD | LSUN-R | iSUN | macro-5 |\n",
        "|---|---:|---:|---:|---:|---:|---:|\n",
    ]
    for r in sgld + pc:
        a = r["auroc"]
        md.append(f"| {r['label']} | {a['svhn']:.4f} | {a['cifar100']:.4f} | "
                  f"{a['dtd']:.4f} | {a['lsun']:.4f} | {a['isun']:.4f} | "
                  f"**{r['macro5']:.4f}** |\n")
    h = hier["macro5"]
    md.append(f"\nMethod shift PC - SGLD = **{h['mean']:+.4f}**, "
              f"hierarchical 95% CI **[{h['ci_low']:+.4f}, {h['ci_high']:+.4f}]**.\n\n")
    md.append("## Per-OOD-dataset hierarchical CI\n\n")
    md.append("| OOD | delta | 95% CI | P(PC>SGLD) | Verdict |\n")
    md.append("|---|---:|:---:|---:|---|\n")
    for ds in OOD_DATASETS:
        h = hier["per_ds"][ds]
        v = "**PC sig. better**" if h["ci_low"] > 0 else \
            "**SGLD sig. better**" if h["ci_high"] < 0 else "tie"
        md.append(f"| {ds} | {h['mean']:+.4f} | "
                  f"[{h['ci_low']:+.4f}, {h['ci_high']:+.4f}] | "
                  f"{h['p_pc_gt_sgld']:.3f} | {v} |\n")
    md.append(f"\n## Welch TOST (n=2 per method)\n\n")
    md.append(f"- diff = {tost['diff']:+.4f}, SE = {tost['se']:.4f}, df = {tost['df']:.2f}\n")
    md.append(f"- p_low = {tost['p_low']:.4f}, p_high = {tost['p_high']:.4f}, "
              f"p_tost = {tost['p_tost']:.4f}\n")
    md.append(f"- Equivalent at alpha=0.05: **{tost['equivalent_at_alpha_0.05']}**\n")
    md_path = TABLES_DIR / "hierarchical_bootstrap.md"
    with open(md_path, "w") as f:
        f.writelines(md)
    print(f"\nWrote {json_path}\nWrote {md_path}")


if __name__ == "__main__":
    main()
