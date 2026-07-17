"""Mask corruption ops -- generate the "worse" mask from a clean single-instance mask.

Each op takes and returns a **binary** ``numpy`` mask (values in {0, 1}, tuned for 3D
``(D, H, W)``). ``corrupt`` applies a gated random subset, forcing at least one op so the
"worse" member is always degraded relative to "good". Mirrors posetail's ``PointCorruptor``
(per-item random, >=1 forced).
"""

import numpy as np
from scipy import ndimage as ndi


def _rng(rng):
    return rng if rng is not None else np.random.default_rng()


def _bin(mask):
    return (np.asarray(mask) > 0).astype(np.uint8)


def morphological(mask, rng=None, max_iter=3):
    """Random dilation (grow the mask) or erosion (shrink it)."""
    rng = _rng(rng)
    m = _bin(mask)
    iters = int(rng.integers(1, max_iter + 1))
    if rng.random() < 0.5:
        m = ndi.binary_dilation(m, iterations=iters)
    else:
        m = ndi.binary_erosion(m, iterations=iters)
    return m.astype(np.uint8)


def drop_add_regions(mask, rng=None, n_regions=(1, 3), size_frac=(0.05, 0.2)):
    """Remove chunks of the mask (false negatives) and/or add spurious blobs (false positives)."""
    rng = _rng(rng)
    out = _bin(mask)
    shape = np.array(out.shape)
    n = int(rng.integers(n_regions[0], n_regions[1] + 1))
    for _ in range(n):
        frac = rng.uniform(*size_frac)
        box = np.maximum((shape * frac).astype(int), 1)
        start = np.array([int(rng.integers(0, max(shape[d] - box[d], 1)))
                          for d in range(out.ndim)])
        sl = tuple(slice(start[d], start[d] + box[d]) for d in range(out.ndim))
        out[sl] = 0 if rng.random() < 0.5 else 1   # drop / add (stays binary)
    return out


def fragment(mask, rng=None, n_cuts=(1, 2), slab_frac=(0.03, 0.08)):
    """Break the mask into pieces by erasing a thin slab through it (topological error).

    Mimics an over-segmentation / propagation drop where a mask splits into disconnected
    parts. Cuts a thin axis-aligned slab (set to 0) at a random position inside the mask's
    bounding box.
    """
    rng = _rng(rng)
    out = _bin(mask)
    coords = np.argwhere(out > 0)
    if coords.shape[0] < 2:
        return out
    lo, hi = coords.min(0), coords.max(0)
    n = int(rng.integers(n_cuts[0], n_cuts[1] + 1))
    for _ in range(n):
        axis = int(rng.integers(0, out.ndim))
        extent = max(int(hi[axis] - lo[axis]), 1)
        thick = max(int(rng.uniform(*slab_frac) * out.shape[axis]), 1)
        # place the slab somewhere across the mask's extent on this axis
        center = int(rng.integers(lo[axis], hi[axis] + 1))
        a = max(center - thick // 2, 0)
        b = min(a + thick, out.shape[axis])
        sl = [slice(None)] * out.ndim
        sl[axis] = slice(a, b)
        out[tuple(sl)] = 0
    return out


def affine_shift(mask, rng=None, max_shift_frac=0.1, max_angle=15.0):
    """Translate + rotate the mask relative to the volume (nearest-neighbour, order=0)."""
    rng = _rng(rng)
    out = _bin(mask)
    shape = np.array(out.shape)
    shift = [rng.uniform(-max_shift_frac, max_shift_frac) * shape[d]
             for d in range(out.ndim)]
    out = ndi.shift(out, shift, order=0, mode="constant", cval=0)
    if out.ndim >= 2 and rng.random() < 0.5:
        angle = rng.uniform(-max_angle, max_angle)
        axes = tuple(rng.choice(out.ndim, size=2, replace=False).tolist())
        out = ndi.rotate(out, angle, axes=axes, reshape=False, order=0,
                         mode="constant", cval=0)
    return _bin(out)


# name -> (fn, default probability)
OPS = {
    "morphological": (morphological, 0.6),
    "drop_add_regions": (drop_add_regions, 0.5),
    "fragment": (fragment, 0.4),
    "affine_shift": (affine_shift, 0.4),
}


def corrupt(mask, cfg=None, rng=None):
    """Apply a gated random subset of corruption ops (>=1 forced) to a binary mask.

    ``cfg`` maps op-name -> probability (missing keys use the op's default). Returns a new
    corrupted binary (0/1) array.
    """
    rng = _rng(rng)
    cfg = cfg or {}
    out = _bin(mask)
    applied = []
    for name, (fn, default_p) in OPS.items():
        p = float(cfg.get(name, default_p))
        if rng.random() < p:
            out = fn(out, rng=rng)
            applied.append(name)
    if not applied:  # force at least one op
        name = rng.choice(list(OPS.keys()))
        out = OPS[name][0](out, rng=rng)
    return _bin(out)
