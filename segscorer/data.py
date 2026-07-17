"""Triplet dataset + Lightning DataModule built on the miao VolumeDataset.

Each ``__getitem__`` turns one miao sample S (volume + level-0 segmentation) into a
(good, worse, anchor) triplet:
  * good  = clean level-0 label under augmentation A (spatial flips + contrast).
  * worse = ``corrupt``(clean label) under the SAME spatial flips as good (shares good's
            augmented volume -> the model encodes it once and reuses the features).
  * anchor= the clean OR corrupted label (50/50), under an INDEPENDENT augmentation B.
            ``anchor_label`` is +1 if the anchor came from the clean mask, else -1.

Samples have uniform shapes, so the default collate stacks the nested dicts directly.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import lightning.pytorch as pl

from miao import VolumeDataset, load_config

from .corruption import corrupt
from .augmentation import augment, flip_label


class TripletDataset(Dataset):
    def __init__(self, base: Dataset, corruption_cfg: dict | None = None,
                 augment_flip: bool = True, augment_contrast: bool = True):
        self.base = base
        self.corruption_cfg = corruption_cfg or {}
        self.augment_flip = augment_flip
        self.augment_contrast = augment_contrast

    def __len__(self):
        return len(self.base)

    def _aug(self, img, label, bbox, rng):
        return augment(img, label, bbox, rng, flip=self.augment_flip,
                       contrast=self.augment_contrast)

    def __getitem__(self, idx):
        s = self.base[idx]
        img = s["img"].float()                       # (L, C, X, Y, Z)
        label_ml = s["label"].long()                 # (L, X, Y, Z)
        bbox = s.get("bbox")
        if isinstance(bbox, torch.Tensor) and bbox.numel() == 0:
            bbox = None
        elif bbox is not None:
            bbox = bbox.float()

        label0 = label_ml[0]                          # (X, Y, Z) clean level-0 seg
        rng = np.random.default_rng()

        worse0 = torch.from_numpy(
            np.ascontiguousarray(corrupt(label0.numpy(), self.corruption_cfg, rng))
        ).long()

        # --- augmentation A (good + worse share it) ---
        img_a, good_label, bbox_a, flips_a = self._aug(img, label0, bbox, rng)
        worse_label = flip_label(worse0, flips_a)     # same spatial transform as good

        # --- anchor: pick source, independent augmentation B ---
        from_good = bool(rng.random() < 0.5)
        src = label0 if from_good else worse0
        img_b, anchor_label_map, bbox_b, _ = self._aug(img, src, bbox, rng)
        anchor_label = 1.0 if from_good else -1.0

        good = {"img": img_a, "label": good_label}
        anchor = {"img": img_b, "label": anchor_label_map}
        if bbox_a is not None:
            good["bbox"] = bbox_a
            anchor["bbox"] = bbox_b
        return {
            "good": good,
            "worse": {"label": worse_label},
            "anchor": anchor,
            "anchor_label": anchor_label,
        }


class SegScorerDataModule(pl.LightningDataModule):
    def __init__(self, data_config: str, corruption_cfg: dict | None = None,
                 val_config: str | None = None, batch_size: int = 1,
                 num_workers: int = 4, augment_flip: bool = True,
                 augment_contrast: bool = True):
        super().__init__()
        self.data_config = data_config
        self.val_config = val_config
        self.corruption_cfg = corruption_cfg or {}
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.augment_flip = augment_flip
        self.augment_contrast = augment_contrast

    def _build(self, cfg_path):
        base = VolumeDataset(load_config(cfg_path))
        return TripletDataset(base, self.corruption_cfg,
                              augment_flip=self.augment_flip,
                              augment_contrast=self.augment_contrast)

    def setup(self, stage=None):
        self.train_ds = self._build(self.data_config)
        self.val_ds = self._build(self.val_config) if self.val_config else None

    def _loader(self, ds, shuffle):
        # miao reads via tensorstore, which is NOT fork-safe -> use "spawn" workers
        # (matches mia-muvit's dataloader setup).
        return DataLoader(
            ds, batch_size=self.batch_size, shuffle=shuffle,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            multiprocessing_context="spawn" if self.num_workers > 0 else None,
            prefetch_factor=2 if self.num_workers > 0 else None,
            pin_memory=True, drop_last=True)

    def train_dataloader(self):
        return self._loader(self.train_ds, shuffle=True)

    def val_dataloader(self):
        if self.val_ds is None:
            return None
        return self._loader(self.val_ds, shuffle=False)
