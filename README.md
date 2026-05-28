# JEM Sampler Comparison

Reproduction code for the paper

> *Canonical Joint Energy-Based Model on CIFAR-10: Failure Modes and Practical
> Indistinguishability of Predictor-Corrector and SGLD Samplers* (Knopov, 2026,
> in preparation).

## What's inside

```
training/train.py              SGLD or PC training on CIFAR-10 (single GPU)
evaluation/eval_buffer_fid.py  Buffer-FID for a checkpoint
evaluation/eval_ood.py         OOD detection on five datasets, per-image score dumps
evaluation/paired_bootstrap.py        \  Local analyses that reproduce the
evaluation/hierarchical_bootstrap.py   ) headline article numbers from
evaluation/aggregate_results.py       /  data/ood_scores/ in under a minute.
figures/build_figures.py       Regenerate paper Figure 6 from paired_bootstrap.json
figures/output/figure*.png     Paper Figures 1, 2, 4, 6 as committed artifacts
data/ood_scores/               24 .npz per-image OOD score files (4 runs x 6 distributions)
data/tables/                   Pre-computed bootstrap outputs
```

## Quick verification (no GPU needed)

Requires Python 3.9 or newer.

```bash
git clone https://github.com/DmytroKnopov/jem-sampler-comparison
cd jem-sampler-comparison
pip install -r requirements.txt

python evaluation/paired_bootstrap.py
python evaluation/hierarchical_bootstrap.py
python evaluation/aggregate_results.py
python figures/build_figures.py
```

The scripts read the score dumps in `data/ood_scores/` and reproduce the
paper's headline statistics:

* method shift PC - SGLD on macro-5 AUROC: **+0.006**;
* hierarchical (seed x image) 95% CI: **[-0.005, +0.016]** (contains zero);
* Welch TOST at +/-0.01 margin: ***p* = 0.33** (df = 1.21, underpowered at *n* = 2);

and regenerate paper **Figure 6**. Figures 1, 2, and 4 are committed as
static PNGs (`figures/output/`) and are illustrative of the training run;
they require retraining to reproduce.

## Retraining from scratch

Each run takes about 13 h on a single A100 (40 GB).

```bash
python training/train.py --sampler sgld --seed 42  --output-dir runs/sgld_seed42
python training/train.py --sampler pc   --seed 42  --output-dir runs/pc_seed42
python training/train.py --sampler pc   --seed 123 --output-dir runs/pc_seed123
```

Each run writes `ckpts/`, `samples/`, `train_log.jsonl`, and `config.json`
under its `--output-dir`. Then evaluate one checkpoint per run and dump the
per-image scores back into this repository:

```bash
python evaluation/eval_buffer_fid.py \
    --ckpt-dir runs/sgld_seed42/ckpts \
    --checkpoints ckpt_ep104.pth \
    --output runs/sgld_seed42/fid_buffer.json

python evaluation/eval_ood.py \
    --ckpt runs/sgld_seed42/ckpts/ckpt_ep104.pth \
    --output-summary runs/sgld_seed42/ood_eval.json \
    --output-scores data/ood_scores \
    --run-tag sgld_seed42
```

Re-run the local analyses afterwards to refresh the bootstrap tables.

> **OOD datasets.** SVHN, CIFAR-100, and DTD come from torchvision and are
> fetched into `data/ood_cache/` on first use. LSUN-Resize and iSUN are pulled
> from the canonical ODIN/LogitNorm mirrors (hard-coded Dropbox URLs in
> `evaluation/eval_ood.py`). If those mirrors rot, download the archives
> manually into `data/ood_cache/` (`LSUN_resize.tar.gz`, `iSUN.tar.gz`) and
> the extractor will pick them up without hitting the network.

> **Running on Modal (or any other serverless GPU host).** Wrap `train.py` in
> a minimal `@app.function(gpu="A100")` and forward the CLI args; nothing in
> the codebase depends on Modal.

## Headline results

| Run | Accuracy | Buffer-FID | macro-5 OOD AUROC |
|---|---:|---:|---:|
| SGLD @ seed 42  (epoch 105) | 92.88% | 44.46 | 0.700 |
| SGLD @ seed 123 (epoch 110) | 92.45% | 45.02 | 0.705 |
| PC   @ seed 42  (epoch 120) | 92.80% | 45.08 | 0.700 |
| PC   @ seed 123 (epoch 105) | 92.85% | 45.61 | 0.716 |

All four runs diverge late via the Grathwohl Appendix H.3 outlier-buffer
mechanism (epochs 116, 122, 131, 115).

> The macro-5 column is reproducible from the shipped score dumps via the
> quick-verification commands above. Accuracy and Buffer-FID come from the
> training logs and replay buffers (not shipped); regenerating them requires
> the full retraining recipe below.

## Citation

```bibtex
@article{knopov2026jem-sampler-comparison,
  author = {Knopov, Dmytro},
  title  = {Canonical Joint Energy-Based Model on CIFAR-10:
            Failure Modes and Practical Indistinguishability
            of Predictor-Corrector and SGLD Samplers},
  year   = {2026},
  note   = {Submission in progress.}
}
```

A versioned Zenodo snapshot will be linked here on the first tagged release.

## License

MIT. See [LICENSE](LICENSE).
