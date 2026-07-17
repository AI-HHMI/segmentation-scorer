"""Augmentation for the scorer triplet.

The *same* augmentation is applied to the good and worse members (only their masks differ,
so the score must reflect mask quality, not appearance); a *different*, independent draw is
applied to the anchor (so the score is invariant to appearance/pose).

Spatial flips are applied consistently to the volume, the level-0 label, AND the bbox (by
swapping the per-axis top/bottom extents), so the muvit encoder's rotary coords still match
the flipped content. Appearance jitter (contrast) is applied to the volume only.

Helpers are torch-based and operate on a single (unbatched) sample:
  img:   (L, C, X, Y, Z)      float
  label: (X, Y, Z)            int   (level-0 segmentation)
  bbox:  (L, 2, 3)            float (top/bottom physical extent per spatial axis) or None
"""

import torch


def sample_flips(rng, ndim: int = 3):
    """Return a tuple of ``ndim`` booleans, one per spatial axis."""
    return tuple(bool(rng.integers(0, 2)) for _ in range(ndim))


def _flip_dims(flips, first_axis):
    return [first_axis + i for i, f in enumerate(flips) if f]


def flip_img(img: torch.Tensor, flips) -> torch.Tensor:
    """img: (L, C, X, Y, Z) -> flip the trailing spatial axes."""
    dims = _flip_dims(flips, first_axis=img.ndim - len(flips))
    return torch.flip(img, dims) if dims else img


def flip_label(label: torch.Tensor, flips) -> torch.Tensor:
    """label: (X, Y, Z) -> flip its spatial axes."""
    dims = _flip_dims(flips, first_axis=label.ndim - len(flips))
    return torch.flip(label, dims) if dims else label


def flip_bbox(bbox: torch.Tensor, flips) -> torch.Tensor:
    """bbox: (L, 2, 3). Flipping spatial axis ``a`` reverses that axis's coordinate
    ordering, i.e. swap ``top[..., a]`` and ``bottom[..., a]``."""
    if bbox is None:
        return None
    out = bbox.clone()
    for a, f in enumerate(flips):
        if f:
            top = out[..., 0, a].clone()
            out[..., 0, a] = out[..., 1, a]
            out[..., 1, a] = top
    return out


def random_contrast(img: torch.Tensor, rng, std_jitter=0.1, mean_jitter=0.1) -> torch.Tensor:
    """Slightly rescale the volume's mean/std (appearance only)."""
    std_change = 1.0 + float(rng.normal(0, std_jitter))
    mean_change = float(rng.normal(0, mean_jitter))
    return img * std_change + mean_change


def augment(img, label, bbox, rng, flip=True, contrast=True):
    """Apply one spatial+appearance draw to a (img, label, bbox) sample. Returns the
    transformed copies. The RNG draw here defines the augmentation; pass the same RNG
    state to reproduce it (good/worse) or a fresh draw to differ (anchor)."""
    flips = sample_flips(rng, ndim=label.ndim) if flip else (False,) * label.ndim
    img_a = flip_img(img, flips)
    label_a = flip_label(label, flips)
    bbox_a = flip_bbox(bbox, flips)
    if contrast:
        img_a = random_contrast(img_a, rng)
    return img_a, label_a, bbox_a, flips
