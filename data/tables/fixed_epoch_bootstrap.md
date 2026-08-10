# Fixed-epoch hierarchical bootstrap + Welch TOST

All four runs evaluated at epochs common to every run, so the comparison uses no post-hoc trajectory information.

## epoch 090

| Run | macro-5 AUROC |
|---|---:|
| SGLD@42 (ep 90) | 0.6871 |
| SGLD@123 (ep 90) | 0.6960 |
| PC@42 (ep 90) | 0.6801 |
| PC@123 (ep 90) | 0.6852 |

- method shift PC - SGLD: **-0.0089**
- hierarchical 95% CI: **[-0.0161, -0.0017]**, P(PC>SGLD) = 0.006
- Welch TOST at +/-0.01: p = 0.4265, df = 1.59, equivalent: False

## epoch 105

| Run | macro-5 AUROC |
|---|---:|
| SGLD@42 (ep 105) | 0.6998 |
| SGLD@123 (ep 105) | 0.6827 |
| PC@42 (ep 105) | 0.7033 |
| PC@123 (ep 105) | 0.7155 |

- method shift PC - SGLD: **+0.0182**
- hierarchical 95% CI: **[+0.0031, +0.0329]**, P(PC>SGLD) = 1.000
- Welch TOST at +/-0.01: p = 0.7374, df = 1.80, equivalent: False

The estimated method difference changes sign between the two epochs, which quantifies the trajectory-phase confound of fixed-epoch alignment: at a shared epoch the four runs sit at different distances from their own divergence points.
