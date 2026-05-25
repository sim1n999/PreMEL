import argparse

from omegaconf import OmegaConf


def setup_parser():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=str)
    parser.add_argument(
        "--ablation",
        type=str,
        default=None,
        choices=[
            "USE_TEXT_LOSS",
            "USE_IMAGE_LOSS",
            "USE_CROSS_LOSS",
            "USE_COTEXT_LOSS",
            "USE_TGLU_MODULE",
            "USE_VDLU_MODULE",
            "USE_CMFU_MODULE",
            "USE_JEIU_MODULE",
            "USE_OVERALL",
        ],
        help="Which component to disable for ablation study",
    )
    parser.add_argument(
        "--pretrained_backbone",
        type=str,
        default=None,
        help="Override the pretrained backbone checkpoint path from the config",
    )
    cli_args = parser.parse_args()
    args = OmegaConf.load(cli_args.config)

    if cli_args.ablation:
        args.ablation = OmegaConf.create(
            {
                "disabled_component": cli_args.ablation,
            }
        )

    if cli_args.pretrained_backbone:
        args.pretrained_backbone = cli_args.pretrained_backbone

    return args
