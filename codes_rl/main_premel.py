import os
import sys
import time
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from codes.utils.functions import setup_parser
from codes.utils.dataset import DataModuleForBackbone
from codes_rl.model.lightning_premel import LightningForPReMEL


if __name__ == "__main__":
    start_time = time.time()
    args = setup_parser()
    pl.seed_everything(args.seed, workers=True)
    torch.set_num_threads(1)

    data_module = DataModuleForBackbone(args)
    model = LightningForPReMEL(args)

    logger = pl.loggers.CSVLogger(
        "./runs_rl", name=f"premel_{args.run_name}", flush_logs_every_n_steps=30
    )
    ckpt_cb = ModelCheckpoint(monitor="Val/hits1", save_weights_only=True, mode="max")
    early_patience = getattr(args, "early_stopping_patience", 8)
    early_cb = EarlyStopping(
        monitor="Val/hits1",
        min_delta=0.00,
        patience=early_patience,
        verbose=True,
        mode="max",
    )

    trainer = pl.Trainer(
        **args.trainer,
        deterministic=True,
        logger=logger,
        default_root_dir="./runs_rl",
        callbacks=[ckpt_cb, early_cb],
    )

    trainer.fit(model, datamodule=data_module)
    if bool(getattr(args, "run_test_after_fit", True)):
        trainer.test(
            model,
            datamodule=data_module,
            ckpt_path=getattr(args, "test_ckpt_path", "best"),
        )
    else:
        print("[PReMEL] Skipping test after fit because run_test_after_fit=false")

    print(f"Total time: {time.time() - start_time:.1f}s")
