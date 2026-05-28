"""Rebuild the cross-method forest plot (paper Figure 6) from paired bootstrap.

    python figures/build_figures.py

Writes figures/output/figure6_pc_vs_sgld.png. Paper Figures 1, 2, 4 are
shipped as static PNGs alongside this script; reproducing them from source
requires retraining and is outside the scope of this companion repo.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
PAIRED_BOOTSTRAP = ROOT / "data" / "tables" / "paired_bootstrap.json"


def figure6(out: Path):
    paired = json.loads(PAIRED_BOOTSTRAP.read_text())
    cross = [
        ("sgld42__vs__pc42",  r"$\mathrm{SGLD}_{42}$ vs $\mathrm{PC}_{42}$"),
        ("sgld42__vs__pc123", r"$\mathrm{SGLD}_{42}$ vs $\mathrm{PC}_{123}$"),
        ("sgld123__vs__pc42", r"$\mathrm{SGLD}_{123}$ vs $\mathrm{PC}_{42}$"),
        ("sgld123__vs__pc123", r"$\mathrm{SGLD}_{123}$ vs $\mathrm{PC}_{123}$"),
    ]

    def macro(key):
        m = paired[key]["macro"]
        return m["delta"], m["ci_low"], m["ci_high"]

    sgld_d = macro("sgld42__vs__sgld123")[0]
    pc_d = macro("pc42__vs__pc123")[0]
    sgld_band = (min(0, sgld_d), max(0, sgld_d))
    pc_band = (min(0, pc_d), max(0, pc_d))

    fig, ax = plt.subplots(figsize=(7.8, 4.4), dpi=150)
    sgld_patch = ax.axvspan(*sgld_band, color="#1f77b4", alpha=0.18,
                             label=f"SGLD between-seed range "
                                   f"[{sgld_band[0]:+.3f}; {sgld_band[1]:+.3f}]")
    pc_patch = ax.axvspan(*pc_band, color="#d62728", alpha=0.18,
                           label=f"PC between-seed range "
                                 f"[{pc_band[0]:+.3f}; {pc_band[1]:+.3f}]")
    ax.axvline(0, color="0.4", linewidth=0.8)

    y = np.arange(len(cross))
    deltas, lows, highs = [], [], []
    for key, _ in cross:
        d, lo, hi = macro(key)
        deltas.append(d)
        lows.append(d - lo)
        highs.append(hi - d)
    ax.errorbar(deltas, y, xerr=[lows, highs], fmt="D", color="black",
                markersize=7, capsize=4, linewidth=1.5, zorder=5)
    ax.set_yticks(y)
    ax.set_yticklabels([label for _, label in cross])
    ax.invert_yaxis()
    ax.set_xlabel(r"$\Delta$ macro-5 OOD AUROC (PC $-$ SGLD)")
    ax.set_title("Cross-method delta and within-method between-seed range\n"
                 "(margin-10 checkpoints, paired bootstrap 95% CI)", fontsize=10)
    ax.grid(True, axis="x", alpha=0.25, linestyle="--", linewidth=0.5)
    ax.legend(handles=[sgld_patch, pc_patch], loc="upper center",
              bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=8.5,
              frameon=True, framealpha=0.95)
    x_min = min(sgld_band[0], pc_band[0], min(deltas) - max(lows)) - 0.005
    x_max = max(sgld_band[1], pc_band[1], max(deltas) + max(highs)) + 0.005
    ax.set_xlim(x_min, x_max)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure6(OUTPUT_DIR / "figure6_pc_vs_sgld.png")


if __name__ == "__main__":
    main()
