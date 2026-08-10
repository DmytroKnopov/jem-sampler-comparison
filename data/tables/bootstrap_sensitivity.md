# Sensitivity of the method-level CI to the seed-level assumption

| Variant | delta (PC-SGLD) | 95% interval | P(PC>SGLD) |
|---|---:|:---:|---:|
| A. hierarchical seed x image (headline) | +0.0057 | [-0.0046, +0.0161] | 0.803 |
| B. image-only, seeds fixed | +0.0056 | [+0.0040, +0.0073] | 1.000 |
| C. seed-only, exact enumeration | - | [-0.0044, +0.0157] | 0.812 |

The image-only interval excludes zero while the hierarchical one does not: per-image intervals at fixed checkpoints are not method-level evidence. With two runs per method the seed-level percentile bounds coincide with the support of the nine cross-method pairings.

## Cross-method pairing deltas (macro-5 point estimates)

- PC@42 - SGLD@42: +0.0005
- PC@42 - SGLD@123: -0.0044
- PC@123 - SGLD@42: +0.0157
- PC@123 - SGLD@123: +0.0108

## TOST margin sweep (Welch, seed level, n = 2 per method)

| margin | p_TOST | equivalent at alpha=0.05 |
|---:|---:|---|
| +/-0.01 | 0.3342 | False |
| +/-0.015 | 0.2109 | False |
| +/-0.02 | 0.1442 | False |
| +/-0.025 | 0.1063 | False |
| +/-0.03 | 0.0827 | False |
| +/-0.04 | 0.0560 | False |
| +/-0.05 | 0.0415 | True |

Minimal margin at which the n = 2 design declares equivalence at alpha = 0.05: **+/-0.043** AUROC.
