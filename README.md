# Chest X-ray ViT with Adaptive Token Suppression

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Multi-label classification of **14 thoracic diseases** on the **NIH ChestX-ray14** dataset with a Vision Transformer that learns to **drop uninformative image patches** (Adaptive Token Suppression), pretrained with **self-supervised contrastive learning** before fine-tuning.

## Idea

A chest X-ray contains large regions (background, borders, bone) that say little about the disease. A standard ViT still spends the same compute on every patch.

1. **Adaptive Token Suppression (ATS):** a small learnable scorer rates every patch token. Before transformer blocks 2, 5 and 8, only the top 60% of tokens are kept.
2. **Contrastive self-supervised pretraining (CDSP):** before using any labels, the ViT+ATS backbone is pretrained on unlabelled X-rays. Two augmented views of the same image are pulled together with an NT-Xent loss (SimCLR-style, Barlow Twins also supported).
3. **Fine-tuning:** the pretrained backbone is fine-tuned on the 14 disease labels with class-balanced BCE loss, discriminative learning rates, CutMix/MixUp, RandAugment, EMA weights and per-class optimal decision thresholds.

```
X-ray ─► patch embedding ─► [blocks 0–1] ─► ATS ─► [blocks 2–4] ─► ATS ─► [blocks 5–7] ─► ATS ─► [blocks 8–11] ─► CLS ─► 14 sigmoid outputs
                              (keep 60% of tokens at each ATS stage)
```

## Experiments in this codebase

| Experiment | What it tests | Entry point |
|---|---|---|
| Self-supervised pretraining | ViT+ATS backbone with CDSP, 150 epochs | `src/training/cdsp_pretrain.py` |
| Main model | ViT-B/16 + ATS + CDSP, fine-tuned | `src/training/train_finetune.py` |
| Baselines | ResNet-50, DenseNet-121, ViT-B/16 (no ATS, no CDSP) | `src/baselines/run_baselines.py` |
| Ablations | no ATS (CDSP only), ATS + SimCLR instead of CDSP, neither ATS nor CDSP, ATS on a ResNet-50 | `src/ablations/run_ablation.py` |
| Evaluation | AUROC per class, macro AUROC, F1, bootstrap confidence intervals | `src/evaluation/evaluate_model.py` |
| Cross-dataset test | Train on NIH, test on CheXpert | `src/evaluation/cross_dataset_eval.py` |
| Interpretability | Attention maps, Grad-CAM, t-SNE of embeddings | `src/visualizations/`, `scripts/run_all_visualizations.py` |

## Results

Test set: official NIH ChestX-ray14 test split (14,162 images in this run), 14 labels, per-class optimal thresholds. Full logs are in [`notebooks/colab_experiment_log.ipynb`](notebooks/colab_experiment_log.ipynb).

**Main model (ViT-B/16 + ATS + CDSP pretraining):**

| Metric | Value |
|---|---|
| Macro AUROC | **0.628** (95% CI 0.595 to 0.662) |
| Micro AUROC | 0.775 |
| Best per-class AUROC | 0.763 (Edema) |
| Macro F1 | 0.128 |

**Honest status.** This model is below published results on this dataset: standard DenseNet-121 baselines such as CheXNet report around 0.80 to 0.84 macro AUROC. My own baselines (ResNet-50, DenseNet-121, ViT-B/16) and the ablations ended at about 0.51 macro AUROC, which is chance level. That points to a bug in the baseline and ablation training pipeline (most likely label or path alignment, or the short 3 to 7 epoch runs), not to a real advantage of ATS or CDSP. So these runs **do not** show that ATS or CDSP helps.

Next steps:
1. Debug the baseline pipeline until an ImageNet-pretrained DenseNet-121 reaches the expected ~0.80 macro AUROC.
2. Rerun the ablations with the same training budget as the main model.
3. Only then compare ATS and CDSP against the baselines.

## Project structure

```
chestxray-vit-ats/
├── configs/                  # YAML configs for every experiment
├── src/
│   ├── models/               # ViT + ATS, ResNet + ATS, ATS module, classification heads
│   ├── self_supervision/     # CDSP module and contrastive losses (NT-Xent, Barlow Twins)
│   ├── data_processing/      # NIH ChestX-ray14 / CheXpert datasets, augmentations, loaders
│   ├── training/             # CDSP pretraining and fine-tuning loops
│   ├── baselines/            # ResNet-50, DenseNet-121, ViT-B/16 baselines
│   ├── ablations/            # ablation runner
│   ├── evaluation/           # metrics, statistical tests, test-set and cross-dataset evaluation
│   ├── visualizations/       # attention maps, Grad-CAM, ROC curves, t-SNE, training curves
│   └── utils.py
├── notebooks/
│   └── colab_experiment_log.ipynb   # the Colab runs with all training/evaluation logs
├── scripts/
│   ├── run_all_visualizations.py
│   └── summarize_results.py
├── requirements.txt
└── LICENSE
```

## Setup

```bash
git clone https://github.com/AbirDas-5151/chestxray-vit-ats.git
cd chestxray-vit-ats
pip install -r requirements.txt
```

**Data:** download [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC) and place it under `data/NIH/` (CSV split files plus `images/`). The paths each experiment expects are listed in the matching file in `configs/`. Optional: [CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/) for the cross-dataset test.

## Usage

Run everything from the repository root:

```bash
# 1. Self-supervised pretraining (ViT + ATS + CDSP)
python -m src.training.cdsp_pretrain --config_path configs/cdsp_pretrain_config.yaml

# 2. Fine-tune on the 14 disease labels
python -m src.training.train_finetune --config_path configs/finetune_config.yaml

# 3. Baselines and ablations
python -m src.baselines.run_baselines --config_path configs/baselines_config.yaml
python -m src.ablations.run_ablation --config_path configs/ablation_config.yaml

# 4. Evaluate on the test set
python -m src.evaluation.evaluate_model --eval_config_path configs/evaluation_config.yaml
```

Checkpoints go to `checkpoints/` and `results/` (both git-ignored). Training was done on a single Colab GPU with mixed precision.

## Author

**Abir Das** · MSc Autonomous Systems, Hochschule Bonn-Rhein-Sieg · [LinkedIn](https://www.linkedin.com/in/abirdas-ai) · [Google Scholar](https://scholar.google.com/citations?user=MlEmmggAAAAJ)
