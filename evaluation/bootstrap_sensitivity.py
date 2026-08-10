"""Sensitivity of the method-level CI to the seed-level resampling assumption.

With two runs per method the seed level of the hierarchical bootstrap carries
very little information, so this script brackets the headline interval with the
two limiting assumptions and sweeps the TOST margin:

  A. headline hierarchical CI  - read from data/tables/hierarchical_bootstrap.json
  B. image-only bootstrap      - seeds fixed, image indices resampled: scoring
                                 noise without between-run dispersion
  C. seed-only, exact          - per-run macro-5 AUROCs held fixed, the outer
                                 level enumerated exactly (3 x 3 combinations)
  D. cross-method pairings     - the four (PC_i - SGLD_j) point deltas
  E. TOST margin sweep         - p_TOST at widening margins, plus the minimal
                                 margin at which n = 2 would declare equivalence

    python evaluation/bootstrap_sensitivity.py

Output: data/tables/bootstrap_sensitivity.{json,md}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from hierarchical_bootstrap import (
    OOD_DATASETS,
    N_BOOTSTRAP,
    PC_RUNS,
    RNG_SEED,
    SGLD_RUNS,
    TABLES_DIR,
    fast_auroc,
    load_run,
    welch_tost,
)

MARGIN_SWEEP = [0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05]


def image_only(sgld_runs, pc_runs, n_boot=N_BOOTSTRAP, seed=RNG_SEED):
    """Inner (image) resample only; both runs of each method enter every
    iteration, so the CI excludes between-run dispersion by construction."""
    rng = np.random.default_rng(seed)
    n_in = len(sgld_runs[0]["in"])
    n_out = {ds: len(sgld_runs[0]["out"][ds]) for ds in OOD_DATASETS}
    delta = np.empty(n_boot)
    for b in range(n_boot):
        idx_in = rng.integers(0, n_in, size=n_in)
        idx_out = {ds: rng.integers(0, n_out[ds], size=n_out[ds]) for ds in OOD_DATASETS}
        means = {}
        for key, runs in (("sgld", sgld_runs), ("pc", pc_runs)):
            per_run = []
            for r in runs:
                in_b = r["in"][idx_in]
                per_run.append(np.mean([fast_auroc(in_b, r["out"][ds][idx_out[ds]])
                                        for ds in OOD_DATASETS]))
            means[key] = float(np.mean(per_run))
        delta[b] = means["pc"] - means["sgld"]
    return {
        "mean": float(delta.mean()),
        "ci_low": float(np.quantile(delta, 0.025)),
        "ci_high": float(np.quantile(delta, 0.975)),
        "p_pc_gt_sgld": float((delta > 0).mean()),
        "n_bootstrap": n_boot,
    }


def seed_only_exact(sgld_macro, pc_macro):
    """Exact distribution of the outer resample with per-run values fixed:
    drawing 2 of 2 with replacement gives 3 distinct method means with weights
    (1/4, 1/2, 1/4), hence 9 atoms for the difference."""
    combos, weights = [(0, 0), (0, 1), (1, 1)], [0.25, 0.5, 0.25]
    deltas, probs = [], []
    for (i, j), w_s in zip(combos, weights):
        m_s = (sgld_macro[i] + sgld_macro[j]) / 2.0
        for (k, l), w_p in zip(combos, weights):
            m_p = (pc_macro[k] + pc_macro[l]) / 2.0
            deltas.append(m_p - m_s)
            probs.append(w_s * w_p)
    order = np.argsort(deltas)
    deltas, probs = np.asarray(deltas)[order], np.asarray(probs)[order]
    cdf = np.cumsum(probs)
    quantile = lambda q: float(deltas[np.searchsorted(cdf, q)])
    return {
        "support_min": float(deltas.min()), "support_max": float(deltas.max()),
        "q025": quantile(0.025), "q975": quantile(0.975),
        "p_pc_gt_sgld": float(probs[deltas > 0].sum()), "n_atoms": len(deltas),
    }


def minimal_equivalence_margin(diff, se, df, alpha=0.05):
    """Smallest TOST margin at which both one-sided tests reject at alpha."""
    t_crit = student_t.ppf(1.0 - alpha, df=df)
    return float(max(diff + t_crit * se, -diff + t_crit * se))


def main():
    with open(TABLES_DIR / "hierarchical_bootstrap.json") as f:
        headline = json.load(f)
    hier = headline["hierarchical_bootstrap"]["macro5"]
    sgld_macro = headline["point_estimates"]["sgld_macro5"]
    pc_macro = headline["point_estimates"]["pc_macro5"]

    sgld = [{**r, **load_run(r["stem"])} for r in SGLD_RUNS]
    pc = [{**r, **load_run(r["stem"])} for r in PC_RUNS]

    print(f"Image-only bootstrap (seeds fixed), B={N_BOOTSTRAP}...")
    img = image_only(sgld, pc)
    seed_only = seed_only_exact(sgld_macro, pc_macro)

    pairings = {
        f"PC@{ps} - SGLD@{ss}": float(pc_macro[pi] - sgld_macro[si])
        for pi, ps in ((0, 42), (1, 123))
        for si, ss in ((0, 42), (1, 123))
    }

    sweep = {}
    for margin in MARGIN_SWEEP:
        t = welch_tost(sgld_macro, pc_macro, margin=margin)
        sweep[str(margin)] = {"p_tost": t["p_tost"],
                              "equivalent_at_alpha_0.05": t["equivalent_at_alpha_0.05"]}
    t01 = welch_tost(sgld_macro, pc_macro, margin=0.01)
    margin_star = minimal_equivalence_margin(t01["diff"], t01["se"], t01["df"])

    print(f"  A hierarchical : [{hier['ci_low']:+.4f}, {hier['ci_high']:+.4f}]")
    print(f"  B image-only   : [{img['ci_low']:+.4f}, {img['ci_high']:+.4f}]")
    print(f"  C seed-only    : [{seed_only['q025']:+.4f}, {seed_only['q975']:+.4f}]")
    print(f"  minimal equivalence margin at n=2: +/-{margin_star:.3f}")

    out = {
        "headline_hierarchical": hier,
        "image_only_seeds_fixed": img,
        "seed_only_exact": seed_only,
        "cross_method_pairings": pairings,
        "tost_margin_sweep": sweep,
        "minimal_equivalence_margin_at_n2": margin_star,
    }
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    json_path = TABLES_DIR / "bootstrap_sensitivity.json"
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {json_path}")

    md = ["# Sensitivity of the method-level CI to the seed-level assumption\n\n",
          "| Variant | delta (PC-SGLD) | 95% interval | P(PC>SGLD) |\n",
          "|---|---:|:---:|---:|\n",
          f"| A. hierarchical seed x image (headline) | {hier['mean']:+.4f} | "
          f"[{hier['ci_low']:+.4f}, {hier['ci_high']:+.4f}] | {hier['p_pc_gt_sgld']:.3f} |\n",
          f"| B. image-only, seeds fixed | {img['mean']:+.4f} | "
          f"[{img['ci_low']:+.4f}, {img['ci_high']:+.4f}] | {img['p_pc_gt_sgld']:.3f} |\n",
          f"| C. seed-only, exact enumeration | - | "
          f"[{seed_only['q025']:+.4f}, {seed_only['q975']:+.4f}] | "
          f"{seed_only['p_pc_gt_sgld']:.3f} |\n\n",
          "The image-only interval excludes zero while the hierarchical one does "
          "not: per-image intervals at fixed checkpoints are not method-level "
          "evidence. With two runs per method the seed-level percentile bounds "
          "coincide with the support of the nine cross-method pairings.\n\n",
          "## Cross-method pairing deltas (macro-5 point estimates)\n\n"]
    for k, v in pairings.items():
        md.append(f"- {k}: {v:+.4f}\n")
    md.append("\n## TOST margin sweep (Welch, seed level, n = 2 per method)\n\n")
    md.append("| margin | p_TOST | equivalent at alpha=0.05 |\n|---:|---:|---|\n")
    for margin in MARGIN_SWEEP:
        s = sweep[str(margin)]
        md.append(f"| +/-{margin} | {s['p_tost']:.4f} | {s['equivalent_at_alpha_0.05']} |\n")
    md.append(f"\nMinimal margin at which the n = 2 design declares equivalence "
              f"at alpha = 0.05: **+/-{margin_star:.3f}** AUROC.\n")
    md_path = TABLES_DIR / "bootstrap_sensitivity.md"
    with open(md_path, "w") as f:
        f.writelines(md)
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
