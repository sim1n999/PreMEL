# Proposed Public Release File List

This checklist is for review before any GitHub upload. No files or directories were deleted while preparing it.

## Main Experiments To Publish

1. Backbone training on WikiMEL, RichpediaMEL, and WikiDiverse.
2. PReMEL policy training on WikiMEL, RichpediaMEL, and WikiDiverse.
3. End-to-end two-stage runs through `codes_rl/run_full_pipeline.py`.

The public release should not include ablations, sensitivity sweeps, validation-only controls, case-study scripts, local result spreadsheets, checkpoints, logs, or paper submission artifacts.

## Files Proposed For Upload

```text
.gitignore
README.md
requirements.txt

data/.gitkeep
model/.gitkeep

image/introduction/P8_formal_figure1_rl_motivation.png

codes/__init__.py
codes/model/__init__.py
codes/model/modeling_backbone.py
codes/utils/__init__.py
codes/utils/dataset.py
codes/utils/functions.py

codes_backbone/__init__.py
codes_backbone/main.py
codes_backbone/model/__init__.py
codes_backbone/model/lightning_backbone.py
codes_backbone/model/modeling_backbone.py
codes_backbone/utils/__init__.py
codes_backbone/utils/dataset.py
codes_backbone/utils/functions.py

codes_rl/__init__.py
codes_rl/main_premel.py
codes_rl/run_full_pipeline.py
codes_rl/model/__init__.py
codes_rl/model/actor_critic.py
codes_rl/model/lightning_premel.py
codes_rl/utils/__init__.py

config_backbone/backbone_wikimel.yaml
config_backbone/backbone_richpediamel.yaml
config_backbone/backbone_wikidiverse.yaml

config_rl/premel_wikimel.yaml
config_rl/premel_richpediamel.yaml
config_rl/premel_wikidiverse.yaml
```

## Review Helper File

```text
PUBLIC_RELEASE_FILES.md
```

This checklist can stay local if you prefer a cleaner public repository.

## Files And Directories Not Proposed For Upload

```text
.codex/
.idea/
.venv/
baseline/
cese_study/
experiment_rl/
experiments/
mmoe/
paper/
paper_submit2JKSUCIS/
runs/
runs_rl/
tmp/
valid_experiments/

data/* except data/.gitkeep
model/* except model/.gitkeep
__pycache__/
*.ckpt
*.pt
*.pth
*.bin
*.safetensors
*.log
```
