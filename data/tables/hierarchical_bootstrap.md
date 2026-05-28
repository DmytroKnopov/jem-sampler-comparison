# Hierarchical bootstrap (seed x image) + Welch TOST

Margin-10 checkpoints. TOST margin: +/-0.01. Bootstrap iterations: 3000.

## Per-run macro-5 AUROC

| Run | SVHN | CIFAR-100 | DTD | LSUN-R | iSUN | macro-5 |
|---|---:|---:|---:|---:|---:|---:|
| SGLD@42 (ep 105) | 0.5676 | 0.6396 | 0.7250 | 0.7805 | 0.7863 | **0.6998** |
| SGLD@123 (ep 110) | 0.6056 | 0.6244 | 0.7349 | 0.7688 | 0.7899 | **0.7047** |
| PC@42 (ep 120) | 0.6045 | 0.6418 | 0.7374 | 0.7511 | 0.7668 | **0.7003** |
| PC@123 (ep 105) | 0.6237 | 0.6391 | 0.7549 | 0.7737 | 0.7859 | **0.7155** |

Method shift PC - SGLD = **+0.0057**, hierarchical 95% CI **[-0.0046, +0.0161]**.

## Per-OOD-dataset hierarchical CI

| OOD | delta | 95% CI | P(PC>SGLD) | Verdict |
|---|---:|:---:|---:|---|
| svhn | +0.0280 | [-0.0014, +0.0567] | 0.954 | tie |
| cifar100 | +0.0083 | [-0.0018, +0.0185] | 0.925 | tie |
| dtd | +0.0164 | [+0.0017, +0.0310] | 0.987 | **PC sig. better** |
| lsun | -0.0124 | [-0.0301, +0.0051] | 0.090 | tie |
| isun | -0.0117 | [-0.0239, +0.0003] | 0.032 | tie |

## Welch TOST (n=2 per method)

- diff = +0.0056, SE = 0.0080, df = 1.21
- p_low = 0.1324, p_high = 0.3342, p_tost = 0.3342
- Equivalent at alpha=0.05: **False**
