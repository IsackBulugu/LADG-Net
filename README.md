# LADG-Net

**Lesion-protected feature stylization for domain-generalized arecanut leaf disease recognition**

Research code for binary healthy / visibly diseased arecanut leaf image classification using multi-level lesion representation (MLR), lesion-protected feature stylization (LPFS), and prediction consistency regularization.

This release candidate integrates the original PyTorch implementation and the two experimental upgrades (training-only inverse-frequency class weighting and annotation-eligible paired batching). The data partition and training settings match the recorded five-seed study. No new training or claims of statistical superiority were produced for this release.

## Method

- ResNet50 backbone with ImageNet-1K V2 initialization.
- Three projected feature scales (layers 2–4), learned lesion attention, attention-weighted and global descriptors, learned scale fusion.
- Context-restricted feature statistics and lesion-protected reconstruction during training on verified complete-positive and verified-negative samples.
- Cross-group donor pairing; every training sample appears exactly once per epoch.
- Clean and perturbed classification losses, lesion-box supervision, and clean-to-perturbed KL consistency.
- Clean classification inference does not require annotated boxes or target-domain fitting.

See [method and variants](docs/METHOD.md) for the implementation mapping.

## Repository

```text
LADG-Net/
├── ladg/                 # model, LPFS, losses, dataset, sampler, metrics
├── configs/paper.json    # recorded five-seed settings
├── train.py
├── evaluate.py
├── infer.py              # optional single-image inference
├── scripts/              # dataset preparation, runs, analysis, visualization
├── results/              # verified aggregate and per-seed metrics
├── tests/                # synthetic tests
├── docs/
├── .github/workflows/    # CPU test workflow
├── CITATION.cff
└── requirements.txt
```

## Installation

Python 3.11 was used in the original Windows GPU experiments. PyTorch 2.9.1 and torchvision 0.24.1 are pinned; the historical GPU run used CUDA 12.8 wheels and an NVIDIA GeForce RTX 4050 Laptop GPU. Install a wheel appropriate for your OS, hardware and driver. The historical Windows setup was:

```powershell
python -m venv .venv-gpu
$Py = ".\.venv-gpu\Scripts\python.exe"
& $Py -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
& $Py -m pip install -r requirements.txt
& $Py -c "import torch; print(torch.__version__, torch.cuda.is_available())"
& $Py -m unittest discover -s tests -v
```

Linux or macOS: use the appropriate Python and PyTorch installation from [pytorch.org](https://pytorch.org/get-started/locally/). In commands below, replace `python` with your environment's interpreter when needed. CPU inference and synthetic tests are supported; full CPU training is not recommended for reproducing the original timing.

## Data access and preparation

**Data and trained weights are not included.** Do not publish original image archives, CATAS data, annotations, filenames or weights unless the research team and data owners authorize redistribution. Use the following frozen manifests from the original research folder, if available:

| Manifest | Purpose |
|---|---|
| `data/public_lpfs_pilot.csv` | Grouped public train/validation/test |
| `data/catas_grouped.csv` and `.audit.json` | Audited exploratory CATAS evaluation |
| `data/catas_grouped.members.csv` | Retained original filename stems and conservative groups |
| `data/loso/holdout_github_arecanut.csv` | Purged held-out public domain |
| `data/loso/holdout_leaf_spot_v2.csv` | Purged held-out public domain |

Copy them locally, preserving exact bytes if you intend to use original checkpoints. A manifest identifies source ZIP members and their SHA-256 hashes. Absolute paths in older manifests may be specific to the machine that generated them. For new training on another machine, create a relocated manifest using the provided script, then regenerate the external/LOSO audits. Never bypass the checkpoint manifest guard.

See [data preparation and release conditions](docs/DATA.md) for preparation commands, required CSV fields, annotation statuses, known manifest hashes, group limitations, and review procedure.

## Train and evaluate

Individual matched runs on the original grouped public split:

```bash
python train.py --manifest data/public_lpfs_pilot.csv --model resnet50 --seed 42 --epochs 100 --warmup 5 --patience 15 --batch-size 4 --amp --batching paired --class-weighting balanced --out runs/main_resnet50_seed42
python train.py --manifest data/public_lpfs_pilot.csv --model ladg --seed 42 --epochs 100 --warmup 5 --patience 15 --batch-size 4 --amp --batching paired --class-weighting balanced --out runs/main_ladg_seed42
```

The best checkpoint is selected by source validation macro-F1 only. Training never evaluates the held-out set. Existing output directories are not overwritten.

```bash
python evaluate.py --manifest data/public_lpfs_pilot.csv --checkpoint runs/main_ladg_seed42/best.pt --split test --batch-size 4 --out runs/eval_main_ladg_seed42
python evaluate.py --manifest data/catas_grouped.csv --source-manifest data/public_lpfs_pilot.csv --checkpoint runs/main_ladg_seed42/best.pt --split external --batch-size 4 --out runs/eval_catas_ladg_seed42
```

Original historical evaluation batch size was not recorded in the metric JSON; 4 is used in these examples for laptop memory. The inference threshold is fixed at 0.5. Use trusted checkpoints only (loading checkpoints uses Python pickle).

### Repeat the paper's five-seed experiments

The experiment driver defaults to **printing a plan only**. Review it before adding `--execute`. The recorded protocol uses seeds 42–46, 384×384 letterboxing, batch 4, AdamW, maximum 100 epochs, warmup 5, patience 15, training-only class weights, paired batches and AMP.

```bash
python scripts/run_paper.py --experiment main ablation loso --phase train
python scripts/run_paper.py --experiment main ablation loso --phase train --execute
python scripts/run_paper.py --experiment main ablation loso --phase evaluate --catas data/catas_grouped.csv --execute
```

To run only the ablations use `--experiment ablation`; to run only one seed add `--seeds 42`. The full plan trains 60 configurations and evaluates 100 test/external model-seed combinations when CATAS is supplied. Extra baselines are implemented but were not evaluated in the archived study.

## Recorded results

The following table is recalculated directly from the archived experiments (mean ± sample SD in percent; five seeds). **No numbers are simulated or manually adjusted.**

| Configuration | Public macro-F1 | Public AUROC | CATAS macro-F1 | CATAS AUROC | CATAS group macro-F1 |
|---|---:|---:|---:|---:|---:|
| ResNet50 | 48.57 ± 6.57 | 56.84 ± 11.85 | 82.63 ± 5.44 | 94.52 ± 6.21 | 81.68 ± 6.92 |
| LADG-Net | 52.86 ± 8.74 | 63.61 ± 8.57 | 85.32 ± 5.67 | 98.09 ± 1.83 | 92.38 ± 6.96 |

LADG-Net improved mean AUROC on both pooled public and CATAS evaluation, and group-level CATAS macro-F1 relative to ResNet50. It does not dominate every ablation or held-out source. The CATAS evaluation is exploratory (106 retained augmented images, 15 filename stems, 8 provisional groups; plant-level independence unverified). Group-level F1 averages probabilities over variants within each stem, then averages stem means within each conservative group before applying threshold 0.5. This is different from image-level group-weighted F1.

[All per-seed metrics](results/per_seed_metrics.csv) · [Mean and SD](results/summary_metrics.csv) · [Full ablation table](results/table_ablation_percent.csv) · [Provenance](results/provenance.json)

## Reproduce tables and visualizations

With the original result ZIPs available locally:

```bash
python scripts/summarize_results.py LADG-Net_Results_42_46.zip LADG-Net_Ablation_Results.zip --out outputs/verified_tables
```

For a fresh evaluation, the two-model exploratory CATAS group comparison and bootstrap use the retained membership file:

```bash
python scripts/prepare_catas_grouped.py compare --members data/catas_grouped.members.csv --baseline runs/eval_catas_resnet50_seed42/predictions.csv --proposed runs/eval_catas_ladg_seed42/predictions.csv --out outputs/catas_group_seed42.json
```

Generate image-level ROC curves from saved predictions:

```bash
python scripts/plot_roc.py --runs runs --prefix eval_catas --out outputs/catas_roc.png
```

Reproduce the recorded Grad-CAM comparison with the original manifests and model checkpoints:

```bash
python scripts/generate_ladg_gradcam.py --seed 42
```

The Grad-CAM reproduction script deliberately verifies the original checkpoint metadata and probabilities of six preselected cases before writing figures. It is not designed for unrelated retrained checkpoints. The maps illustrate disease-logit sensitivity; they are not validated segmentation masks.

Single local image (using your own trusted trained checkpoint):

```bash
python infer.py --checkpoint runs/main_ladg_seed42/best.pt --image path/to/leaf.jpg
```

## Verification and limitations

- This release reconstructs the training implementation from the original v0.1 source and the exact balance/pairing patch scripts. The archived run configs corroborate the settings, but the final source files from the experiment computer were not independently supplied.
- No source photos, private CATAS images, trained weights, or exact frozen public manifests are shipped. Reproducing training requires the authorized original files and review decisions. Rebuilt splits must be reported as new splits; changing paths changes manifest SHA-256.
- CPU-side synthetic tests and aggregation checks were run during packaging. The PyTorch tests require installing the pinned dependencies; see [verification](docs/VERIFICATION.md).
- These experiments concern visible disease labels, not a universally validated pathogen diagnosis or production-ready diagnostic tool.

## Citation and license

Citation metadata is supplied as a **draft** in `CITATION.cff`. Confirm the manuscript title, all authors, affiliations and final DOI before release. Do not claim the manuscript has been published or accepted. No open-source license has been selected on behalf of the authors; see [release checklist](docs/RELEASE.md). Choose the license after confirming co-author and institutional permissions.
