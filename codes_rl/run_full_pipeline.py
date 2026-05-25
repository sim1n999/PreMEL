#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "wikimel": {
        "backbone_config": ROOT / "config_backbone" / "backbone_wikimel.yaml",
        "rl_config": ROOT / "config_rl" / "premel_wikimel.yaml",
    },
    "wikidiverse": {
        "backbone_config": ROOT / "config_backbone" / "backbone_wikidiverse.yaml",
        "rl_config": ROOT / "config_rl" / "premel_wikidiverse.yaml",
    },
    "richpediamel": {
        "backbone_config": ROOT / "config_backbone" / "backbone_richpediamel.yaml",
        "rl_config": ROOT / "config_rl" / "premel_richpediamel.yaml",
    },
}

ALIASES = {
    "wiki": "wikimel",
    "wiki_mel": "wikimel",
    "wiki-diverse": "wikidiverse",
    "wiki_diverse": "wikidiverse",
    "richpedia": "richpediamel",
    "richpedia_mel": "richpediamel",
}


def normalize_dataset(raw: str) -> str:
    key = raw.strip().lower()
    key = ALIASES.get(key, key)
    if key not in DATASETS:
        valid = ", ".join(sorted(DATASETS))
        raise SystemExit(f"Unknown dataset: {raw}. Valid values: {valid}")
    return key


def read_run_name(config_path: Path) -> str:
    for line in config_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("run_name:"):
            _, value = stripped.split(":", 1)
            run_name = value.strip().strip("'\"")
            if run_name:
                return run_name
    raise SystemExit(f"Config has no run_name: {config_path}")


def newest_checkpoint(backbone_run_name: str) -> Path | None:
    run_root = ROOT / "runs" / f"backbone_{backbone_run_name}"
    if not run_root.exists():
        return None

    checkpoints = list(run_root.glob("version_*/checkpoints/*.ckpt"))
    if not checkpoints:
        return None
    return max(checkpoints, key=lambda path: path.stat().st_mtime)


def run_command(command: list[str], log_path: Path, env: dict[str, str]) -> None:
    print("Command:", " ".join(command), flush=True)
    print("Log:", log_path, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("w", encoding="utf-8", errors="replace") as log_file:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log_file.write(line)
        exit_code = process.wait()

    if exit_code != 0:
        raise SystemExit(
            f"Command failed with exit code {exit_code}: {' '.join(command)}"
        )


def build_env(gpu: str | None) -> dict[str, str]:
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def resolve_project_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", help="Dataset: wikimel, wikidiverse, or richpediamel"
    )
    parser.add_argument("--gpu", default="0", help="GPU id for CUDA_VISIBLE_DEVICES")
    parser.add_argument("--python", default=sys.executable, help="Python executable")
    parser.add_argument(
        "--backbone-config", type=Path, default=None, help="Override backbone config"
    )
    parser.add_argument(
        "--rl-config", type=Path, default=None, help="Override PReMEL policy config"
    )
    parser.add_argument(
        "--backbone-ckpt",
        type=Path,
        default=None,
        help="Use this backbone checkpoint and skip backbone training",
    )
    parser.add_argument(
        "--reuse-backbone",
        action="store_true",
        help="Reuse the newest existing backbone checkpoint if present",
    )
    args = parser.parse_args()

    dataset = normalize_dataset(args.dataset)
    defaults = DATASETS[dataset]
    backbone_config = resolve_project_path(
        args.backbone_config or defaults["backbone_config"]
    )
    rl_config = resolve_project_path(args.rl_config or defaults["rl_config"])

    if not backbone_config.exists():
        raise SystemExit(f"Missing backbone config: {backbone_config}")
    if not rl_config.exists():
        raise SystemExit(f"Missing RL config: {rl_config}")

    env = build_env(args.gpu)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = ROOT / "experiments" / "logs" / "full_pipeline" / dataset

    backbone_run_name = read_run_name(backbone_config)
    backbone_ckpt = (
        resolve_project_path(args.backbone_ckpt) if args.backbone_ckpt else None
    )

    if backbone_ckpt is None and args.reuse_backbone:
        backbone_ckpt = newest_checkpoint(backbone_run_name)
        if backbone_ckpt:
            print(f"Reusing backbone checkpoint: {backbone_ckpt}")

    if backbone_ckpt is None:
        print("== Phase 1/2: train backbone ==")
        run_command(
            [
                args.python,
                "-u",
                "codes_backbone/main.py",
                "--config",
                str(backbone_config),
            ],
            log_dir / f"backbone_{timestamp}.log",
            env,
        )
        backbone_ckpt = newest_checkpoint(backbone_run_name)

    if backbone_ckpt is None or not backbone_ckpt.exists():
        raise SystemExit(
            f"No backbone checkpoint found for run_name={backbone_run_name}"
        )

    print(f"Backbone checkpoint: {backbone_ckpt}")
    print("== Phase 2/2: train PReMEL policy ==")
    run_command(
        [
            args.python,
            "-u",
            "codes_rl/main_premel.py",
            "--config",
            str(rl_config),
            "--pretrained_backbone",
            str(backbone_ckpt),
        ],
        log_dir / f"rl_{timestamp}.log",
        env,
    )
    print("Full pipeline complete.")


if __name__ == "__main__":
    main()
