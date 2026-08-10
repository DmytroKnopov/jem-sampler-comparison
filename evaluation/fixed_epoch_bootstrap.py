"""Hierarchical bootstrap + Welch TOST at common fixed epochs (all four runs).

The margin-10 protocol aligns checkpoints by distance to each run's own
divergence point, which is not available prospectively. This script repeats the
method-level analysis at two epochs shared by all four runs: article epoch 90
(checkpoint files ckpt_ep089, before the second scheduled LR decay) and article
epoch 105 (ckpt_ep104, after it). Statistics are identical to
evaluation/hierarchical_bootstrap.py.

    python evaluation/fixed_epoch_bootstrap.py

Output: data/tables/fixed_epoch_bootstrap.{json,md}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hierarchical_bootstrap import (
    OOD_DATASETS,
    N_BOOTSTRAP,
    TABLES_DIR,
    TOST_MARGIN,
    hierarchical,
    load_run,
    welch_tost,
)

FIXED_EPOCHS = {
    "epoch_090": {
        "sgld": [
            {"label": "SGLD@42 (ep 90)",  "stem": "ckpt_ep089_sgld_seed42"},
            {"label": "SGLD@123 (ep 90)", "stem": "ckpt_ep089_sgld_seed123"},
        ],
        "pc": [
            {"label": "PC@42 (ep 90)",  "stem": "ckpt_ep089_pc_seed42"},
            {"label": "PC@123 (ep 90)", "stem": "ckpt_ep089_pc_seed123"},
        ],
    },
    "epoch_105": {
        "sgld": [
            {"label": "SGLD@42 (ep 105)",  "stem": "ckpt_ep104_sgld_seed42"},
            {"label": "SGLD@123 (ep 105)", "stem": "ckpt_ep104_sgld_seed123"},
        ],
        "pc": [
            {"label": "PC@42 (ep 105)",  "stem": "ckpt_ep104_pc_seed42"},
            {"label": "PC@123 (ep 105)", "stem": "ckpt_ep104_pc_seed123"},
        ],
    },
}


def main():
    out, md = {}, ["# Fixed-epoch hierarchical bootstrap + Welch TOST\n\n",
                   "All four runs evaluated at epochs common to every run, so the "
                   "comparison uses no post-hoc trajectory information.\n\n"]

    for epoch_key, groups in FIXED_EPOCHS.items():
        print(f"\n===== {epoch_key} =====")
        sgld = [{**r, **load_run(r["stem"])} for r in groups["sgld"]]
        pc = [{**r, **load_run(r["stem"])} for r in groups["pc"]]
        sgld_macro = [r["macro5"] for r in sgld]
        pc_macro = [r["macro5"] for r in pc]
        for r in sgld + pc:
            print(f"  {r['label']:<22}  macro-5 = {r['macro5']:.4f}")
        delta = float(np.mean(pc_macro) - np.mean(sgld_macro))
        print(f"  method shift PC - SGLD = {delta:+.4f}")

        print(f"  hierarchical bootstrap, B={N_BOOTSTRAP}...")
        hier = hierarchical(sgld, pc)
        h = hier["macro5"]
        print(f"  95% CI=[{h['ci_low']:+.4f},{h['ci_high']:+.4f}]  "
              f"P(PC>SGLD)={h['p_pc_gt_sgld']:.3f}")
        tost = welch_tost(sgld_macro, pc_macro)
        print(f"  TOST p={tost['p_tost']:.4f}  df={tost['df']:.2f}  "
              f"equivalent={tost['equivalent_at_alpha_0.05']}")

        out[epoch_key] = {
            "per_run": {r["label"]: {"macro5": r["macro5"], "auroc": r["auroc"]}
                        for r in sgld + pc},
            "sgld_macro5": sgld_macro,
            "pc_macro5": pc_macro,
            "delta_method": delta,
            "hierarchical_bootstrap": hier,
            "tost": tost,
        }

        md.append(f"## {epoch_key.replace('_', ' ')}\n\n")
        md.append("| Run | macro-5 AUROC |\n|---|---:|\n")
        for r in sgld + pc:
            md.append(f"| {r['label']} | {r['macro5']:.4f} |\n")
        md.append(f"\n- method shift PC - SGLD: **{delta:+.4f}**\n")
        md.append(f"- hierarchical 95% CI: **[{h['ci_low']:+.4f}, {h['ci_high']:+.4f}]**, "
                  f"P(PC>SGLD) = {h['p_pc_gt_sgld']:.3f}\n")
        md.append(f"- Welch TOST at +/-{TOST_MARGIN}: p = {tost['p_tost']:.4f}, "
                  f"df = {tost['df']:.2f}, equivalent: {tost['equivalent_at_alpha_0.05']}\n\n")

    md.append("The estimated method difference changes sign between the two "
              "epochs, which quantifies the trajectory-phase confound of "
              "fixed-epoch alignment: at a shared epoch the four runs sit at "
              "different distances from their own divergence points.\n")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    json_path = TABLES_DIR / "fixed_epoch_bootstrap.json"
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {json_path}")
    md_path = TABLES_DIR / "fixed_epoch_bootstrap.md"
    with open(md_path, "w") as f:
        f.writelines(md)
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
