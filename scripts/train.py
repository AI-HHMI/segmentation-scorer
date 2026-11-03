"""Training entry point for the segmentation scorer.

Usage:
    pixi run python scripts/train.py --config configs/train.yaml
"""

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import scipy.signal  # noqa: F401  -- load conda libstdc++ (CXXABI_1.3.15) before torch
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.loggers import WandbLogger, CSVLogger

from segscorer.config import load_config
from segscorer.data import SegScorerDataModule
from segscorer.lightning_module import SegScorer
from segscorer.gt_eval import GTBoxEval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--devices", type=str, default="0",
                    help="GPU device id (e.g. 0), comma-separated ids (e.g. 0,1,2,3), "
                         "or -1 for all available GPUs")
    ap.add_argument("--resume", type=str, default=None,
                    help="checkpoint to resume from, e.g. <run_dir>/checkpoints/last.ckpt")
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
        instance_cfg=data_cfg.get("instance"),
        slice_drop_cfg=data_cfg.get("slice_drop"),
    )

    model = SegScorer(
        model_cfg=cfg.get("model", {}),
        loss_cfg=cfg.get("loss", {}),
        learning_rate=training.get("learning_rate", 1e-4),
        weight_decay=training.get("weight_decay", 0.05),
        warmup_epochs=training.get("warmup_epochs", 5),
        max_epochs=training.get("max_epochs", 100),
        encoder_lr=training.get("encoder_lr"),
        unfreeze_encoder_epoch=training.get("unfreeze_encoder_epoch"),
    )

    # devices: a single GPU id, comma-separated ids, or -1 for all visible GPUs.
    devices = args.devices.strip()
    if devices == "-1":
        devices = -1
        multi_gpu = torch.cuda.device_count() > 1
    elif "," in devices:
        devices = [int(d) for d in devices.split(",") if d.strip() != ""]
        multi_gpu = len(devices) > 1
    else:
        devices = [int(devices)]  # pin to a single specific GPU id
        multi_gpu = False

    # Per-run output folders (posetail-style): each run gets its own self-contained
    # directory under <output_dir> holding its wandb files + checkpoints + config.
    base_dir = Path(training.get("output_dir", "./output"))
    wandb_cfg = cfg.get("wandb")
    use_wandb = bool(wandb_cfg and wandb_cfg.get("enabled", True))

    if use_wandb:
        # config=cfg -> the full run config appears in wandb's Config panel.
        logger = WandbLogger(project=wandb_cfg.get("project", "segmentation-scorer"),
                             save_dir=str(base_dir), config=cfg,
                             mode=wandb_cfg.get("mode", "online"))
        # Materialize the run (rank 0) to get <base>/wandb/run-<ts>-<id>/.
        run_dir = Path(logger.experiment.dir).parent
    else:
        run_dir = base_dir / datetime.now().strftime("run-%Y%m%d-%H%M%S")
        logger = CSVLogger(save_dir=str(run_dir), name="csv_logs")

    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save the source config into the run folder (and upload it to wandb).
    saved_config = run_dir / "config.yaml"
    shutil.copy(args.config, saved_config)

    # Record where this run lives: full path + just the dirname.
    run_info = {"run_dir": str(run_dir), "run_name": run_dir.name}
    if use_wandb:
        logger.experiment.config.update(run_info, allow_val_change=True)
        logger.experiment.save(str(saved_config))
    logger.log_hyperparams(run_info)
    print(f"run_dir  = {run_dir}")
    print(f"run_name = {run_dir.name}")

    # An "epoch" here is samples_per_epoch/batch_size steps -- ~64 steps, ~10s -- and a
    # checkpoint is ~350MB, so saving every epoch would hammer the filesystem.
    # every_n_epochs gates BOTH the top-k save and last.ckpt, so it bounds the write rate
    # and how much work a resume loses. save_last is a real copy, not "link": a link only
    # points at the last top-k file, which goes stale once train/loss stops setting records.
    callbacks = [
        ModelCheckpoint(dirpath=ckpt_dir, monitor="train/loss", mode="min",
                        save_top_k=3, auto_insert_metric_name=False,
                        filename="epoch{epoch}-step{step}-loss{train/loss:.3f}",
                        save_on_train_epoch_end=True, save_last=True,
                        every_n_epochs=training.get("checkpoint_every_n_epochs", 25)),
        LearningRateMonitor(logging_interval="step"),
    ]
    gt_eval = cfg.get("gt_eval") or {}
    if gt_eval.get("enabled", False):
        # one GT box (gt_config / pr_config at top level, logged as gtbox/*) or several under
        # `boxes: [{name, gt_config, pr_config, canary_ids}]`, logged as gtbox_<name>/*
        boxes = gt_eval.get("boxes") or [dict(gt_config=gt_eval["gt_config"],
                                              pr_config=gt_eval["pr_config"])]
        for box in boxes:
            callbacks.append(GTBoxEval(box["gt_config"], box["pr_config"],
                                       every_n_epochs=gt_eval.get("every_n_epochs", 50),
                                       canary_ids=box.get("canary_ids", gt_eval.get("canary_ids", ())),
                                       flag_thresh=gt_eval.get("flag_thresh", -0.1),
                                       min_patch_vox=gt_eval.get("min_patch_vox", 2000),
                                       prefix=f"gtbox_{box['name']}" if "name" in box else "gtbox"))

    trainer = pl.Trainer(
        accelerator="gpu",
        devices=devices,
        strategy="ddp_find_unused_parameters_true" if multi_gpu else "auto",
        max_epochs=training.get("max_epochs", 100),
        precision=training.get("precision", "32-true"),
        # generous: only catches genuine spikes. train/grad_norm logs the pre-clip value,
        # so the series tells you whether this wants tightening.
        gradient_clip_val=training.get("gradient_clip_val", 20.0),
        limit_train_batches=training.get("limit_train_batches", 1.0),
        limit_val_batches=training.get("limit_val_batches", 1.0),
        log_every_n_steps=training.get("log_every_n_steps", 10),
        num_sanity_val_steps=0,
        logger=logger,
        callbacks=callbacks,
    )

    trainer.fit(model, datamodule=dm, ckpt_path=args.resume)


if __name__ == "__main__":
    main()
