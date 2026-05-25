import os
import sys
import time
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from codes_backbone.utils.functions import setup_parser
from codes_backbone.utils.dataset import DataModuleForBackbone
from codes_backbone.model.lightning_backbone import LightningForBackbone


class LightningForBackboneFull(LightningForBackbone):

    def __init__(self, args):
        super().__init__(args)

        self.ablation_switches = {
            "USE_TEXT_LOSS": True,
            "USE_IMAGE_LOSS": True,
            "USE_CROSS_LOSS": True,
            "USE_COTEXT_LOSS": True,
            "USE_TGLU_MODULE": True,
            "USE_VDLU_MODULE": True,
            "USE_CMFU_MODULE": True,
            "USE_JEIU_MODULE": True,
            "USE_OVERALL": True,
        }
        print("[Backbone] All losses and modules enabled.")
        print(
            f"[Backbone] label_smoothing={self.label_smoothing}, batch_size={args.data.batch_size}"
        )

    def configure_optimizers(self):
        no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
        optimizer_grouped_params = [
            {
                "params": [
                    p
                    for n, p in self.named_parameters()
                    if not any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0001,
            },
            {
                "params": [
                    p
                    for n, p in self.named_parameters()
                    if any(nd in n for nd in no_decay)
                ],
                "weight_decay": 0.0,
            },
        ]
        optimizer = torch.optim.AdamW(optimizer_grouped_params, lr=self.args.lr)

        return optimizer


if __name__ == "__main__":
    start_time = time.time()
    args = setup_parser()
    pl.seed_everything(args.seed, workers=True)
    torch.set_num_threads(1)

    data_module = DataModuleForBackbone(args)
    model = LightningForBackboneFull(args)

    logger = pl.loggers.CSVLogger(
        "./runs", name=f"backbone_{args.run_name}", flush_logs_every_n_steps=30
    )
    ckpt_cb = ModelCheckpoint(monitor="Val/hits1", save_weights_only=True, mode="max")
    early_cb = EarlyStopping(
        monitor="Val/hits1", min_delta=0.00, patience=8, verbose=True, mode="max"
    )

    trainer = pl.Trainer(
        **args.trainer,
        deterministic=True,
        logger=logger,
        default_root_dir="./runs",
        callbacks=[ckpt_cb, early_cb],
    )

    trainer.fit(model, datamodule=data_module)
    trainer.test(model, datamodule=data_module, ckpt_path="best")

    print(f"Total time: {time.time() - start_time:.1f}s")
