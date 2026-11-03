"""Triplet dataset + Lightning DataModule built on the miao VolumeDataset.

Each ``__getitem__`` picks ONE instance from the level-0 segmentation and propagates its
single-instance binary mask through the volume, then builds a (good, worse, anchor) triplet:
  * good  = the clean instance mask under augmentation A (spatial flips + contrast).
  * worse = ``corrupt``(mask) under the SAME flips as good (shares good's augmented volume).
  * anchor= the clean OR corrupted mask (50/50), under an INDEPENDENT augmentation B.
            ``anchor_label`` is +1 if the anchor came from the clean mask, else -1.

Random slice drop (analogous to posetail dropping points in random frames): a subset of
Z-slices is blanked and flagged absent via ``present``; good & worse share the drop pattern
(so missingness is not a good-vs-worse signal), the anchor draws its own. The model masks
dropped slices out of pooling, teaching that missing masks are orthogonal to quality.

Samples have uniform shapes, so the default collate stacks the nested dicts directly.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import lightning.pytorch as pl

from miao import VolumeDataset, load_config

from .corruption import corrupt
from .augmentation import augment, flip_label

# masks are propagated along Z = the last spatial axis (matches the model's slice_axis=2)
SLICE_AXIS = 2


def _select_instance(label0, rng, min_voxels, min_slices, size_balanced=False,
                     return_id=False, bin_width=0.5):
    """Pick a random instance from a level-0 label map ``(X, Y, Z)`` whose mask has >=
    ``min_voxels`` voxels and spans >= ``min_slices`` Z-slices. Falls back to the largest
    instance if none qualify; returns a bool mask ``(X, Y, Z)`` or None if no foreground
    (``(mask, id)`` / ``(None, None)`` with ``return_id``).

    ``size_balanced``: instead of uniform over qualifying instances, bin them by
    log10(voxels in the patch) (``bin_width`` decades), pick a non-empty bin uniformly and then
    an instance in it -- so small complete objects (boutons, spine heads, compact bodies) are
    seen as "good" about as often as large processes, rather than only in proportion to their
    count.
    """
    # compact the ids first: raw segmentations (e.g. LSD) carry ids up to ~1e10, so a bincount
    # over the raw values would allocate a multi-GB array per sample
    uid, inv = np.unique(label0, return_inverse=True)
    inv = inv.reshape(label0.shape)
    counts = np.bincount(inv.ravel(), minlength=uid.size)
    if uid.size == 0 or counts[uid > 0].sum() == 0:
        return (None, None) if return_id else None      # only background
    # Z-slices each compact id appears on, in one pass: unique (id, z) pairs
    nz = label0.shape[SLICE_AXIS]
    zidx = np.broadcast_to(np.arange(nz).reshape([-1 if a == SLICE_AXIS else 1
                                                  for a in range(label0.ndim)]), label0.shape)
    pairs = np.unique(inv.ravel().astype(np.int64) * nz + zidx.ravel())
    n_slices = np.bincount(pairs // nz, minlength=uid.size)
    ok = (uid > 0) & (counts >= min_voxels)
    qual = np.nonzero(ok & (n_slices >= min_slices))[0]
    ids = np.nonzero(ok)[0]
    if qual.size:
        if size_balanced:
            bins = np.floor(np.log10(counts[qual]) / bin_width).astype(int)
            b = rng.choice(np.unique(bins))
            k = int(rng.choice(qual[bins == b]))
        else:
            k = int(rng.choice(qual))
    elif ids.size:
        k = int(ids[np.argmax(counts[ids])])          # largest of the min_voxels ones
    else:
        fg = np.where(uid > 0, counts, 0)
        k = int(fg.argmax())                          # largest instance overall
    chosen = int(uid[k])
    if return_id:
        return inv == k, chosen
    return inv == k


class TripletDataset(Dataset):
    def __init__(self, base: Dataset, corruption_cfg: dict | None = None,
                 augment_flip: bool = True, augment_contrast: bool = True,
                 min_voxels: int = 64, min_slices: int = 3, max_retries: int = 8,
                 drop_prob: float = 0.5, drop_frac=(0.1, 0.5), min_kept: int = 2,
                 size_balanced: bool = False):
        self.base = base
        self.size_balanced = size_balanced
        self.corruption_cfg = corruption_cfg or {}
        self.augment_flip = augment_flip
        self.augment_contrast = augment_contrast
        self.min_voxels = min_voxels
        self.min_slices = min_slices
        self.max_retries = max_retries
        self.drop_prob = drop_prob
        self.drop_frac = tuple(drop_frac)
        self.min_kept = min_kept

    def __len__(self):
        return len(self.base)

    def _aug(self, img, mask, bbox, rng):
        return augment(img, mask, bbox, rng, flip=self.augment_flip,
                       contrast=self.augment_contrast)

    def _sample_present(self, n_slices, rng):
        """Boolean ``(n_slices,)`` of which Z-slices carry a mask (False = dropped)."""
        present = torch.ones(n_slices, dtype=torch.bool)
        if rng.random() < self.drop_prob:
            frac = rng.uniform(*self.drop_frac)
            n_drop = min(int(frac * n_slices), max(n_slices - self.min_kept, 0))
            if n_drop > 0:
                drop_idx = rng.choice(n_slices, size=n_drop, replace=False)
                present[torch.from_numpy(drop_idx)] = False
        return present

    @staticmethod
    def _apply_drop(mask, present):
        """Zero the mask on dropped Z-slices. mask ``(X, Y, Z)``, present ``(Z,)``."""
        mask = mask.clone()
        mask[:, :, ~present] = 0
        return mask

    def __getitem__(self, idx):
        rng = np.random.default_rng()

        # select a sample that has a usable instance (retry across the dataset if needed)
        inst = None
        for attempt in range(self.max_retries):
            j = idx if attempt == 0 else int(rng.integers(0, len(self.base)))
            s = self.base[j]
            label0 = s["label"].long()[0].numpy()     # (X, Y, Z) level-0 seg
            inst, inst_id = _select_instance(label0, rng, self.min_voxels, self.min_slices,
                                             size_balanced=self.size_balanced, return_id=True)
            if inst is not None:
                break
        if inst is None:                              # degenerate crop -> empty mask
            inst = np.zeros_like(label0, dtype=bool)

        img = s["img"].float()                        # (L, C, X, Y, Z)
        bbox = s.get("bbox")
        if isinstance(bbox, torch.Tensor) and bbox.numel() == 0:
            bbox = None
        elif bbox is not None:
            bbox = bbox.float()
        # (L, 3) in output spatial order; scale-aware encoders need it. Augmentation only
        # flips axes (never permutes them), so it survives augmentation unchanged.
        pixel_size = s.get("pixel_size")

        good0 = torch.from_numpy(inst.astype(np.uint8))               # (X, Y, Z) 0/1
        worse0 = torch.from_numpy(
            np.ascontiguousarray(corrupt(good0.numpy(), self.corruption_cfg, rng,
                                         label=label0, inst=inst_id))
        ).to(torch.uint8)

        # --- augmentation A (good + worse share flips + volume) ---
        img_a, good_mask, bbox_a, flips_a = self._aug(img, good0, bbox, rng)
        worse_mask = flip_label(worse0, flips_a)      # same spatial transform as good

        # shared slice drop for good & worse (in the augmented Z-frame)
        present_gw = self._sample_present(good_mask.shape[SLICE_AXIS], rng)
        good_mask = self._apply_drop(good_mask, present_gw)
        worse_mask = self._apply_drop(worse_mask, present_gw)

        # --- anchor: pick source, independent augmentation B + its own slice drop ---
        from_good = bool(rng.random() < 0.5)
        src = good0 if from_good else worse0
        img_b, anc_mask, bbox_b, _ = self._aug(img, src, bbox, rng)
        present_a = self._sample_present(anc_mask.shape[SLICE_AXIS], rng)
        anc_mask = self._apply_drop(anc_mask, present_a)
        anchor_label = 1.0 if from_good else -1.0

        good = {"img": img_a, "mask": good_mask, "present": present_gw}
        anchor = {"img": img_b, "mask": anc_mask, "present": present_a}
        if bbox_a is not None:
            good["bbox"] = bbox_a
            anchor["bbox"] = bbox_b
        if pixel_size is not None:
            good["pixel_size"] = pixel_size
            anchor["pixel_size"] = pixel_size
        return {
            "good": good,
            "worse": {"mask": worse_mask, "present": present_gw},
            "anchor": anchor,
            "anchor_label": anchor_label,
        }


class SegScorerDataModule(pl.LightningDataModule):
    def __init__(self, data_config: str, corruption_cfg: dict | None = None,
                 val_config: str | None = None, batch_size: int = 1,
                 num_workers: int = 4, augment_flip: bool = True,
                 augment_contrast: bool = True, instance_cfg: dict | None = None,
                 slice_drop_cfg: dict | None = None):
        super().__init__()
        self.data_config = data_config
        self.val_config = val_config
        self.corruption_cfg = corruption_cfg or {}
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.augment_flip = augment_flip
        self.augment_contrast = augment_contrast
        self.instance_cfg = instance_cfg or {}
        self.slice_drop_cfg = slice_drop_cfg or {}

    def _build(self, cfg_path):
        base = VolumeDataset(load_config(cfg_path))
        return TripletDataset(
            base, self.corruption_cfg,
            augment_flip=self.augment_flip, augment_contrast=self.augment_contrast,
            min_voxels=self.instance_cfg.get("min_voxels", 64),
            min_slices=self.instance_cfg.get("min_slices", 3),
            drop_prob=self.slice_drop_cfg.get("drop_prob", 0.5),
            drop_frac=self.slice_drop_cfg.get("drop_frac", (0.1, 0.5)),
            min_kept=self.slice_drop_cfg.get("min_kept", 2),
            size_balanced=self.instance_cfg.get("size_balanced", False))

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
