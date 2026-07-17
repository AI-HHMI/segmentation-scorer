"""Training entry point for the segmentation scorer.

Usage:
    pixi run python scripts/train.py --config configs/train.yaml
"""

import argparse
from pathlib import Path

import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.loggers import WandbLogger, CSVLogger

from segscorer.config import load_config
from segscorer.data import SegScorerDataModule
from segscorer.lightning_module import SegScorer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--devices", type=str, default="1",
                    help="number of GPUs (int) or comma-separated device ids")
    args = ap.parse_args()

    cfg = load_config(args.config)
    pl.seed_everything(cfg.get("seed", 42), workers=True)
    torch.set_float32_matmul_precision("medium")

    training = cfg.get("training", {})
    data_cfg = cfg["data"]

    dm = SegScorerDataModule(
        data_config=data_cfg["train_config"],
        val_config=data_cfg.get("val_config"),
        corruption_cfg=cfg.get("corruption", {}),
        batch_size=data_cfg.get("batch_size", 1),
        num_workers=data_cfg.get("num_workers", 4),
        augment_flip=data_cfg.get("augment_flip", True),
        augment_contrast=data_cfg.get("augment_contrast", True),
    )

    model = SegScorer(
        model_cfg=cfg.get("model", {}),
        loss_cfg=cfg.get("loss", {}),
        learning_rate=training.get("learning_rate", 1e-4),
        weight_decay=training.get("weight_decay", 0.05),
        warmup_epochs=training.get("warmup_epochs", 5),
        max_epochs=training.get("max_epochs", 100),
    )

    # devices: int count or explicit id list
    devices = args.devices
    if "," in devices:
        devices = [int(d) for d in devices.split(",")]
    else:
        devices = int(devices)

    out_dir = Path(training.get("output_dir", "./output"))
    out_dir.mkdir(parents=True, exist_ok=True)

    wandb_cfg = cfg.get("wandb")
    if wandb_cfg and wandb_cfg.get("enabled", True):
        logger = WandbLogger(project=wandb_cfg.get("project", "segmentation-scorer"),
                             save_dir=wandb_cfg.get("dir", "./wandb"),
                             mode=wandb_cfg.get("mode", "online"))
    else:
        # CSV fallback so metrics are inspectable without wandb
        logger = CSVLogger(save_dir=str(out_dir), name="csv_logs")

    callbacks = [
        ModelCheckpoint(dirpath=out_dir, monitor="train_loss", mode="min",
                        save_top_k=3, filename="{epoch}-{step}-{train_loss:.3f}",
                        save_on_train_epoch_end=True),
        LearningRateMonitor(logging_interval="step"),
    ]

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=devices,
        strategy="ddp_find_unused_parameters_false" if (isinstance(devices, list) and len(devices) > 1) else "auto",
        max_epochs=training.get("max_epochs", 100),
        precision=training.get("precision", "16-mixed"),
        limit_train_batches=training.get("limit_train_batches", 1.0),
        limit_val_batches=training.get("limit_val_batches", 1.0),
        log_every_n_steps=training.get("log_every_n_steps", 10),
        num_sanity_val_steps=0,
        logger=logger,
        callbacks=callbacks,
    )

    trainer.fit(model, datamodule=dm)


if __name__ == "__main__":
    main()
