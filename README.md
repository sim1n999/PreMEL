# PReMEL

<p align="center">
  <img src="image/introduction/P8_formal_figure1_rl_motivation.png" alt="Motivation of PReMEL" width="900">
</p>

<p align="center">
  <b>This repository is the official implementation for the paper titled<br>
  "PReMEL: Policy-Guided Reweighting for Multimodal Entity Linking".</b>
</p>

PReMEL is a policy-guided reranking framework for multimodal entity linking. It first trains a backbone multimodal matcher, then learns an Actor-Critic controller that assigns sample-specific weights to textual, visual, and cross-modal matching scores.

## Main Experiments

This public release keeps only the main reproducibility path:

| Experiment | Dataset | Entry point | Config |
| --- | --- | --- | --- |
| Backbone training | WikiMEL | `codes_backbone/main.py` | `config_backbone/backbone_wikimel.yaml` |
| Backbone training | RichpediaMEL | `codes_backbone/main.py` | `config_backbone/backbone_richpediamel.yaml` |
| Backbone training | WikiDiverse | `codes_backbone/main.py` | `config_backbone/backbone_wikidiverse.yaml` |
| PReMEL policy training | WikiMEL | `codes_rl/main_premel.py` | `config_rl/premel_wikimel.yaml` |
| PReMEL policy training | RichpediaMEL | `codes_rl/main_premel.py` | `config_rl/premel_richpediamel.yaml` |
| PReMEL policy training | WikiDiverse | `codes_rl/main_premel.py` | `config_rl/premel_wikidiverse.yaml` |
| End-to-end pipeline | All three datasets | `codes_rl/run_full_pipeline.py` | dataset-specific configs above |

Auxiliary ablations, sensitivity sweeps, validation-only controls, case studies, local logs, checkpoints, and baseline spreadsheets are not required for the main public release.

## Data

You may download the processed datasets from [pengfei-luo/MIMIC](https://github.com/pengfei-luo/MIMIC).

After downloading, place the processed files under `data/` or update the YAML paths. The default layout expected by the main configs is:

```text
data/
├── WikiMEL/
│   ├── WIKIMEL_train.json
│   ├── WIKIMEL_dev.json
│   ├── WIKIMEL_test.json
│   ├── qid2id.json
│   ├── kb_entity.json
│   ├── kb_image/
│   └── mention_image/
├── RichpediaMEL/
│   ├── RichpediaMEL_train.json
│   ├── RichpediaMEL_dev.json
│   ├── RichpediaMEL_test.json
│   ├── qid2id.json
│   ├── kb_entity.json
│   ├── kb_image/
│   └── mention_images/
└── WikiDiverse/
    ├── WikiDiverse_train.json
    ├── WikiDiverse_dev.json
    ├── WikiDiverse_test.json
    ├── qid2id.json
    ├── kb_entity.json
    ├── kb_image/
    └── mention_image/
```

The CLIP checkpoint is expected at:

```text
model/clip-vit-base-patch32
```

You can either place a local CLIP ViT-B/32 checkpoint there or modify `pretrained_model` in the YAML configs.

## Usage

1. Create and activate a conda environment:

```bash
conda create -n premel python=3.10 -y
conda activate premel
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

For CUDA runs, install the PyTorch build that matches your driver and CUDA runtime if the default wheel is not suitable for your machine.

3. Prepare the data and CLIP checkpoint.

Download the processed datasets from [pengfei-luo/MIMIC](https://github.com/pengfei-luo/MIMIC), then place them under `data/` using the layout shown above, or update the YAML paths. Place a local CLIP ViT-B/32 checkpoint at:

```text
model/clip-vit-base-patch32
```

4. Set the repository root on `PYTHONPATH` before running experiments:

```bash
export PYTHONPATH=$(pwd)
```

On Windows PowerShell:

```powershell
$env:PYTHONPATH = (Get-Location).Path
```

5. Run the full two-stage pipeline.

The recommended path is to train the backbone first and then train the PReMEL policy using the best backbone checkpoint.

```bash
python codes_rl/run_full_pipeline.py wikimel --gpu 0
python codes_rl/run_full_pipeline.py richpediamel --gpu 0
python codes_rl/run_full_pipeline.py wikidiverse --gpu 0
```

6. Optionally reuse an existing backbone checkpoint.

```bash
python codes_rl/run_full_pipeline.py wikimel --gpu 0 --reuse-backbone
```

You can also provide a specific backbone checkpoint:

```bash
python codes_rl/run_full_pipeline.py wikimel --gpu 0 --backbone-ckpt runs/backbone_WikiMEL/version_0/checkpoints/epoch=XX-step=XXXX.ckpt
```

7. Optionally run stages manually.

Train a backbone:

```bash
python codes_backbone/main.py --config config_backbone/backbone_wikimel.yaml
```

Train the PReMEL policy from a pretrained backbone:

```bash
python codes_rl/main_premel.py \
  --config config_rl/premel_wikimel.yaml \
  --pretrained_backbone runs/backbone_WikiMEL/version_0/checkpoints/epoch=XX-step=XXXX.ckpt
```

Replace `wikimel` and the config path with `richpediamel` or `wikidiverse` for the other datasets.

### Outputs

Backbone logs and checkpoints are written to `runs/`. PReMEL logs and checkpoints are written to `runs_rl/`. The training scripts automatically run validation and test evaluation with Hits@1, Hits@3, Hits@5, Hits@10, Hits@20, MR, and MRR.

## Code Structure

```text
PReMEL/
├── codes/                         # Shared modules reused by PReMEL policy training
│   ├── model/
│   │   └── modeling_backbone.py    # Backbone encoder and matcher definitions
│   └── utils/
│       ├── dataset.py              # LightningDataModule, data preprocessing, and collators
│       └── functions.py            # Config parser and common utility functions
├── codes_backbone/                # Standalone backbone training code
│   ├── main.py                    # Backbone training entry point
│   ├── model/
│   │   ├── modeling_backbone.py    # Backbone encoder and matcher used during backbone training
│   │   └── lightning_backbone.py   # Supervised losses, validation/test metrics, optimizer setup
│   └── utils/
│       ├── dataset.py              # Backbone dataloaders and image/text preprocessing
│       └── functions.py            # Backbone config parser and helper functions
├── codes_rl/                      # PReMEL policy training and pipeline code
│   ├── main_premel.py              # Actor-Critic policy training entry point
│   ├── run_full_pipeline.py        # Two-stage runner: train/reuse backbone, then train policy
│   └── model/
│       ├── actor_critic.py         # Policy network, critic, fusion weights, modality dropout
│       └── lightning_premel.py     # RL Lightning module, checkpoint loading, evaluation logic
├── config_backbone/       # Main backbone configs for WikiMEL, RichpediaMEL, and WikiDiverse
├── config_rl/             # Main PReMEL policy configs for the three datasets
├── data/                  # Local dataset directory, intentionally not tracked
├── image/introduction/    # Introduction figure used in this README
├── model/                 # Local CLIP checkpoint directory, intentionally not tracked
├── README.md
└── requirements.txt
```

## Main Results

The table reports only our method, using percentage values from the main-result baseline sheet.

| Method | Dataset | MRR | Hits@1 | Hits@3 | Hits@5 |
| --- | --- | ---: | ---: | ---: | ---: |
| PReMEL | WikiMEL | 92.35 | 88.78 | 95.18 | 96.85 |
| PReMEL | RichpediaMEL | 84.95 | 78.78 | 89.61 | 92.84 |
| PReMEL | WikiDiverse | 75.56 | 66.03 | 83.45 | 88.26 |
