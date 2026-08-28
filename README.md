# JEM Sampler Comparison

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21872468.svg)](https://doi.org/10.5281/zenodo.21872468)

Reproduction code and data for the paper

> *Comparing SGLD and a fixed-noise Predictor-Corrector adaptation in canonical
> Joint Energy-Based Models on CIFAR-10* (Knopov, 2026, under review).

The study reproduces canonical JEM (Grathwohl et al., 2020) on WideResNet-28-10
without normalisation layers and asks whether a Predictor-Corrector sampler
offers any advantage over SGLD in the canonical, fixed-noise setting. Because
canonical PC assumes an annealed noise schedule, under fixed noise its predictor
step degenerates and is replaced here by a deterministic gradient step; the
sampler under test is therefore a **fixed-noise PC adaptation**, referred to
throughout as "PC" for brevity.

## What's inside

```
training/train.py                    SGLD or PC training on CIFAR-10 (single GPU)
evaluation/eval_buffer_fid.py        Buffer-FID for a checkpoint
evaluation/eval_coldstart_fid.py     Seeded cold-start FID/KID, SGLD vs PC (paired)
evaluation/eval_ood.py               OOD detection on five datasets, per-image score dumps
evaluation/paired_bootstrap.py            \  Local analyses that reproduce the
evaluation/hierarchical_bootstrap.py       ) headline article numbers from
evaluation/fixed_epoch_bootstrap.py        ) data/ood_scores/ in a couple of
evaluation/bootstrap_sensitivity.py        ) minutes, without a GPU.
evaluation/aggregate_results.py           /
figures/build_figures.py             Regenerate the cross-method forest plot
figures/output/figure*.png           Paper figures as committed artifacts
data/ood_scores/                     60 .npz per-image OOD score files
data/tables/                         Pre-computed analysis outputs
```

`data/ood_scores/` covers four runs (SGLD seeds 42/123, PC seeds 42/123) at
three checkpoint selections: each run's margin-10 checkpoint (10 epochs before
its own divergence) and the two common fixed epochs 90 and 105, times six
distributions (CIFAR-10 in-distribution plus SVHN, CIFAR-100, DTD/Textures,
LSUN-R, iSUN).

## Quick verification (no GPU needed)

Requires Python 3.9 or newer.

```bash
git clone https://github.com/DmytroKnopov/jem-sampler-comparison
cd jem-sampler-comparison
pip install -r requirements.txt

python evaluation/paired_bootstrap.py
python evaluation/hierarchical_bootstrap.py
python evaluation/fixed_epoch_bootstrap.py
python evaluation/bootstrap_sensitivity.py
python evaluation/aggregate_results.py
python figures/build_figures.py
```

These read the score dumps in `data/ood_scores/` and reproduce the paper's
statistics:

* method shift PC - SGLD on macro-5 AUROC at the margin-10 checkpoints:
  **+0.0056**, hierarchical (seed x image) 95% CI **[-0.0046, +0.0161]**;
* Welch TOST at the +/-0.01 margin: ***p* = 0.33** (df = 1.21, underpowered at
  *n* = 2 runs per method);
* fixed-epoch comparison: **-0.0089** at epoch 90 and **+0.0182** at epoch 105 --
  the estimated difference changes sign between two common epochs, because at a
  shared epoch the four runs sit at different distances from their own
  divergence points;
* sensitivity: freezing the seeds and resampling images alone yields
  **[+0.0040, +0.0073]**, which would misleadingly exclude zero -- per-image
  intervals at fixed checkpoints are not method-level evidence.

Cold-start generation quality (`data/tables/fid_kid_seeded.json`) is the one
protocol with a consistent detectable difference, and it favours SGLD: over
three paired generation seeds at a matched budget of 1000 gradient evaluations,
FID **52.89 +/- 0.12** (SGLD) versus **57.76 +/- 0.26** (PC), paired difference
**+4.87 +/- 0.31**, with KID agreeing (0.0374 vs 0.0424). Reproducing these
numbers needs a checkpoint and a GPU (see below).

## Retraining from scratch

Each run takes roughly 27-31 h on a single A100 (40 GB) at 64 samples per batch
and 40 gradient evaluations per SGLD/PC step; mean epoch duration is about 855 s
for SGLD and 847 s for PC. All four runs diverge before the nominal 150-epoch
horizon, at epochs 116, 122, 132 and 115.

```bash
python training/train.py --sampler sgld --seed 42  --output-dir runs/sgld_seed42
python training/train.py --sampler sgld --seed 123 --output-dir runs/sgld_seed123
python training/train.py --sampler pc   --seed 42  --output-dir runs/pc_seed42
python training/train.py --sampler pc   --seed 123 --output-dir runs/pc_seed123
```

Each run writes `ckpts/`, `samples/`, `train_log.jsonl`, and `config.json`
under its `--output-dir`. Then evaluate the checkpoints and dump the per-image
scores back into this repository:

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

python evaluation/eval_coldstart_fid.py \
    --ckpt runs/sgld_seed42/ckpts/ckpt_ep104.pth \
    --gen-seeds 0 1 2 \
    --output data/tables/fid_kid_seeded.json
```

Re-run the local analyses afterwards to refresh the tables.

> **Checkpoint numbering.** Checkpoint files are 0-indexed while the paper
> numbers epochs from 1: `ckpt_ep104.pth` is the paper's epoch 105.

> **OOD datasets.** SVHN, CIFAR-100, and DTD come from torchvision and are
> fetched into `data/ood_cache/` on first use. LSUN-Resize and iSUN are pulled
> from the canonical ODIN/LogitNorm mirrors (hard-coded Dropbox URLs in
> `evaluation/eval_ood.py`). If those mirrors rot, download the archives
> manually into `data/ood_cache/` (`LSUN_resize.tar.gz`, `iSUN.tar.gz`) and
> the extractor will pick them up without hitting the network.

> **SciPy version.** `pytorch-fid` calls `scipy.linalg.sqrtm(..., disp=False)`,
> an argument SciPy removed in 1.16, so the FID scripts require `scipy<1.16`
> (pinned in `requirements.txt`). KID additionally requires `clean-fid`.

> **Running on Modal (or any other serverless GPU host).** Wrap `train.py` in
> a minimal `@app.function(gpu="A100")` and forward the CLI args; nothing in
> the codebase depends on Modal.

## Headline results

| Run | margin-10 checkpoint | macro-5 OOD AUROC |
|---|---|---:|
| SGLD @ seed 42  | epoch 105 | 0.6998 |
| SGLD @ seed 123 | epoch 110 | 0.7047 |
| PC   @ seed 42  | epoch 120 | 0.7003 |
| PC   @ seed 123 | epoch 105 | 0.7155 |

Canonical reconstruction quality is measured at a different checkpoint -- each
run's *last-stable* one, the last saved checkpoint before divergence -- so it is
reported separately rather than in the table above: 92.88% test accuracy with
buffer-FID 44.46 at epoch 105 (seed 42) and 92.45% with 45.02 at epoch 120
(seed 123), against the canonical 92.90% and 38.40. The two PC runs reach
comparable peak accuracies, 92.81% and 92.85%.

All four runs diverge late with the signature of the Grathwohl Appendix H.3
outlier-buffer mechanism (epochs 116, 122, 132, 115).

> The macro-5 column is reproducible from the shipped score dumps via the
> quick-verification commands above. Accuracy and buffer-FID come from the
> training logs and replay buffers (not shipped); regenerating them requires
> the full retraining recipe.

## Citation

```bibtex
@article{knopov2026jem-sampler-comparison,
  author = {Knopov, Dmytro},
  title  = {Comparing {SGLD} and a Fixed-Noise {P}redictor-{C}orrector
            Adaptation in Canonical Joint Energy-Based Models on {CIFAR}-10},
  year   = {2026},
  note   = {Under review; preprint arXiv:2608.05025}
}
```

This repository is archived on Zenodo. The concept DOI
[10.5281/zenodo.21872468](https://doi.org/10.5281/zenodo.21872468) always
resolves to the latest version; the snapshot accompanying the manuscript is
[10.5281/zenodo.21872469](https://doi.org/10.5281/zenodo.21872469) (v0.1.0).

## License

MIT. See [LICENSE](LICENSE).
