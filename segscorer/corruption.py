"""Mask corruption ops -- generate the "worse" segmentation from a clean label map.

Each op takes and returns an integer instance-label ``numpy`` array (any nd, but tuned for
3D ``(D, H, W)``). ``corrupt`` applies a gated random subset, forcing at least one op so the
"worse" member is always degraded relative to "good". Mirrors posetail's ``PointCorruptor``
(per-item random, >=1 forced).
"""

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import expand_labels


def _rng(rng):
    return rng if rng is not None else np.random.default_rng()


def morphological(label, rng=None, max_iter=3):
    """Random dilation (grow labels into background) or erosion (shrink foreground)."""
    rng = _rng(rng)
    out = label.copy()
    iters = int(rng.integers(1, max_iter + 1))
    if rng.random() < 0.5:
        out = expand_labels(out, distance=iters)
    else:
        fg = out > 0
        eroded = ndi.binary_erosion(fg, iterations=iters)
        out = out * eroded
    return out


def drop_add_regions(label, rng=None, n_regions=(1, 3), size_frac=(0.05, 0.2)):
    """Remove chunks of foreground (false negatives) and/or add spurious blobs (FPs)."""
    rng = _rng(rng)
    out = label.copy()
    shape = np.array(out.shape)
    ids = np.unique(out[out > 0])
    n = int(rng.integers(n_regions[0], n_regions[1] + 1))
    for _ in range(n):
        frac = rng.uniform(*size_frac)
        box = np.maximum((shape * frac).astype(int), 1)
        start = np.array([int(rng.integers(0, max(shape[d] - box[d], 1)))
                          for d in range(out.ndim)])
        sl = tuple(slice(start[d], start[d] + box[d]) for d in range(out.ndim))
        if rng.random() < 0.5:                       # drop
            out[sl] = 0
        else:                                        # add spurious blob
            new_id = (int(ids.max()) + 1) if ids.size else 1
            fill = new_id if rng.random() < 0.5 or ids.size == 0 \
                else int(rng.choice(ids))
            out[sl] = fill
    return out


def merge_split(label, rng=None):
    """Merge two adjacent instances into one, or split one instance by a random plane."""
    rng = _rng(rng)
    out = label.copy()
    ids = np.unique(out[out > 0])
    if ids.size == 0:
        return out
    if rng.random() < 0.5 and ids.size >= 2:         # merge
        a, b = rng.choice(ids, size=2, replace=False)
        out[out == b] = a
    else:                                            # split one id by a random plane
        target = int(rng.choice(ids))
        coords = np.argwhere(out == target)
        if coords.shape[0] < 2:
            return out
        axis = int(rng.integers(0, out.ndim))
        thresh = float(np.median(coords[:, axis]))
        new_id = int(ids.max()) + 1
        mask = (out == target)
        idx = np.indices(out.shape)[axis]
        out[mask & (idx > thresh)] = new_id
    return out


def affine_shift(label, rng=None, max_shift_frac=0.1, max_angle=15.0):
    """Translate + rotate the label relative to the volume (nearest-neighbour, order=0)."""
    rng = _rng(rng)
    out = label
    shape = np.array(out.shape)
    shift = [rng.uniform(-max_shift_frac, max_shift_frac) * shape[d]
             for d in range(out.ndim)]
    out = ndi.shift(out, shift, order=0, mode="constant", cval=0)
    if out.ndim >= 2 and rng.random() < 0.5:
        angle = rng.uniform(-max_angle, max_angle)
        axes = tuple(rng.choice(out.ndim, size=2, replace=False).tolist())
        out = ndi.rotate(out, angle, axes=axes, reshape=False, order=0,
                         mode="constant", cval=0)
    return out


# name -> (fn, default probability)
OPS = {
    "morphological": (morphological, 0.6),
    "drop_add_regions": (drop_add_regions, 0.5),
    "merge_split": (merge_split, 0.4),
    "affine_shift": (affine_shift, 0.4),
}


def corrupt(label, cfg=None, rng=None):
    """Apply a gated random subset of corruption ops (>=1 forced) to an integer label map.

    ``cfg`` maps op-name -> probability (missing keys use the op's default). Returns a new
    corrupted integer array.
    """
    rng = _rng(rng)
    cfg = cfg or {}
    out = label.copy()
    applied = []
    for name, (fn, default_p) in OPS.items():
        p = float(cfg.get(name, default_p))
        if rng.random() < p:
            out = fn(out, rng=rng)
            applied.append(name)
    if not applied:  # force at least one op
        name = rng.choice(list(OPS.keys()))
        out = OPS[name][0](out, rng=rng)
    return out
