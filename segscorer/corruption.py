"""Mask corruption ops -- generate the "worse" mask from a clean single-instance mask.

Each op takes and returns a **binary** ``numpy`` mask (values in {0, 1}, tuned for 3D
``(D, H, W)``). ``corrupt`` applies a gated random subset, forcing at least one op so the
"worse" member is always degraded relative to "good". Mirrors posetail's ``PointCorruptor``
(per-item random, >=1 forced).

Two ops are *label-aware* and simulate the errors a real segmentation makes, so the cue has to
come from the image rather than from the mask's shape: ``merge_neighbor`` unions the mask with
real adjacent instances from the label map (a true merge -- the joint runs along a real
membrane), and ``split_instance`` cuts the instance through its own body and keeps one side (a
true split -- the cut runs through cytoplasm, which is what tells it apart from a real object
end). They need the label map + the instance id (``corrupt(..., label=, inst=)``) and are
skipped when those are not given.
"""

import numpy as np
from scipy import ndimage as ndi


def _rng(rng):
    return rng if rng is not None else np.random.default_rng()


def _bin(mask):
    return (np.asarray(mask) > 0).astype(np.uint8)


def morphological(mask, rng=None, max_iter=3, erode_prob=0.5, local_frac=None, n_patches=(1, 2)):
    """Random dilation (grow the mask) or erosion (shrink it, with probability ``erode_prob``).
    Real proofread-vs-GT errors on ExPID82 are under-filled, never over-filled (erode_prob=1).

    ``local_frac=(lo, hi)``: erode only *part* of the surface -- of the eroded shell keep removed
    just the voxels nearest ``n_patches`` random surface seeds, ``lo..hi`` of the shell in total,
    so the loss is a few compact patches of rim (the real under-fill) instead of a uniform peel.
    """
    rng = _rng(rng)
    m = _bin(mask)
    iters = int(rng.integers(1, max_iter + 1))
    if local_frac is not None and rng.random() < erode_prob:
        er = ndi.binary_erosion(m, iterations=iters)
        shell = m.astype(bool) & ~er
        pts = np.argwhere(shell)
        if pts.shape[0] == 0:
            return m.astype(np.uint8)
        k = int(rng.integers(n_patches[0], n_patches[1] + 1))
        seeds = pts[rng.integers(0, pts.shape[0], size=k)]
        d = np.min(np.stack([np.linalg.norm(pts - s_, axis=1) for s_ in seeds]), axis=0)
        n_rm = max(int(rng.uniform(*local_frac) * pts.shape[0]), 1)
        rm = pts[np.argsort(d)[:n_rm]]
        out = m.copy(); out[tuple(rm.T)] = 0
        return out.astype(np.uint8)
    if rng.random() >= erode_prob:
        m = ndi.binary_dilation(m, iterations=iters)
    else:
        m = ndi.binary_erosion(m, iterations=iters)
    return m.astype(np.uint8)


def drop_add_regions(mask, rng=None, n_regions=(1, 4), size_frac=(0.08, 0.25), add_prob=0.5):
    """Remove chunks of the mask (false negatives) and/or add spurious blobs (false positives).

    Each region is a cube of side ``size_frac`` x the mask's largest bounding-box extent,
    centred on a random *surface* voxel of the current mask, so a drop always bites into the
    object and an add always grows a blob attached to it. (Anchoring anywhere in the bbox
    missed thin / non-convex objects, whose bbox is mostly empty space, and sizing by the
    volume made 3D boxes vanishingly small -- most draws changed almost nothing.)
    ``add_prob`` is the chance each region is an add rather than a drop.
    """
    rng = _rng(rng)
    out = _bin(mask)
    shape = np.array(out.shape)
    n = int(rng.integers(n_regions[0], n_regions[1] + 1))
    for _ in range(n):
        fg = out.astype(bool)
        surf = np.argwhere(fg & ~ndi.binary_erosion(fg))
        if surf.shape[0] == 0:
            break
        coords = np.argwhere(fg)
        extent = int((coords.max(0) - coords.min(0) + 1).max())
        side = max(int(round(rng.uniform(*size_frac) * extent)), 2)
        center = surf[int(rng.integers(0, surf.shape[0]))]
        start = np.clip(center - side // 2, 0, np.maximum(shape - side, 0))
        sl = tuple(slice(start[d], start[d] + side) for d in range(out.ndim))
        out[sl] = 1 if rng.random() < add_prob else 0   # add / drop (stays binary)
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


def rough_edges(mask, rng=None, density=(0.3, 0.66), shell_depth=3):
    """Jagged boundary erosion: strip a *random* subset of the outermost ``shell_depth``-voxel
    surface shell (never deeper), so the edge looks serrated/rough instead of uniformly shrunk
    (as ``morphological`` erosion would give) and never eats further into the mask's interior.
    Mimics dropped edge pixels from a segmentation model's low-confidence boundary.
    """
    rng = _rng(rng)
    m = _bin(mask)
    if m.sum() == 0:
        return m
    shell = m.astype(bool) & ~ndi.binary_erosion(m, iterations=max(int(shell_depth), 1))
    if not shell.any():
        return m
    keep_frac = 1.0 - rng.uniform(*density)   # fraction of the shell to strip
    noise = rng.random(m.shape)
    strip = shell & (noise >= keep_frac)
    out = m.copy()
    out[strip] = 0
    return _bin(out)


def edge_columns(mask, rng=None, n_notches=(3, 8), width=(1, 4), depth=(5, 15), slice_axis=2):
    """Drop thin rectangular notches into the mask's boundary, per Z-slice (2D).

    Mimics a common manual-annotation artifact: a short, straight strip a couple of pixels
    wide is cut in from the object's edge (as opposed to ``rough_edges``' random single-voxel
    speckling of the whole shell). Per slice along ``slice_axis``: finds the in-plane 1-voxel
    boundary shell, picks a handful of boundary points as notch seeds, and erases a small
    ``width``-by-``depth`` box centred on each seed (clipped to the slice).
    """
    rng = _rng(rng)
    m = _bin(mask).astype(bool)
    if m.sum() == 0:
        return m.astype(np.uint8)
    out = m.copy()
    n_slices = m.shape[slice_axis]
    for z in range(n_slices):
        sl2d = tuple(slice(None) if a != slice_axis else z for a in range(m.ndim))
        plane = out[sl2d]
        if not plane.any() or rng.random() < 0.5:   # only touch a random subset of slices
            continue
        shell = plane & ~ndi.binary_erosion(plane, iterations=1)
        seeds = np.argwhere(shell)
        if seeds.shape[0] == 0:
            continue
        n = int(rng.integers(n_notches[0], n_notches[1] + 1))
        h, w = plane.shape
        for _ in range(n):
            y, x = seeds[int(rng.integers(0, seeds.shape[0]))]
            notch_w = int(rng.integers(width[0], width[1] + 1))
            notch_d = int(rng.integers(depth[0], depth[1] + 1))
            # orient the notch along a random axis of the 2D plane, centred on the seed
            if rng.random() < 0.5:
                dy, dx = notch_d, notch_w
            else:
                dy, dx = notch_w, notch_d
            y0, y1 = max(y - dy // 2, 0), min(y - dy // 2 + dy, h)
            x0, x1 = max(x - dx // 2, 0), min(x - dx // 2 + dx, w)
            plane[y0:y1, x0:x1] = False
        out[sl2d] = plane
    return _bin(out)


def structured_holes(mask, rng=None, n_holes=(1, 3), size_frac=(0.2, 0.5), smoothness=(1.5, 4.0),
                     min_removed_frac=0.3, max_tries=6):
    """Carve random organic-shaped holes out of the mask (not axis-aligned boxes).

    Each hole is a low-frequency random field, Gaussian-smoothed then thresholded to an
    ellipsoidal-ish blob. The carving box is centred on a randomly chosen foreground voxel
    (not just anywhere in the bounding box, which can be empty space for non-convex
    instances) so the blob is guaranteed to overlap real foreground; the threshold is chosen
    (via a small retry loop) so the blob actually removes at least ``min_removed_frac`` of
    the box's own foreground, so holes reliably show up instead of vanishing into a corner.
    """
    rng = _rng(rng)
    out = _bin(mask)
    coords = np.argwhere(out > 0)
    if coords.shape[0] < 2:
        return out
    lo, hi = coords.min(0), coords.max(0)
    extent = np.maximum(hi - lo + 1, 1)
    shape = np.array(out.shape)
    n = int(rng.integers(n_holes[0], n_holes[1] + 1))
    for _ in range(n):
        frac = rng.uniform(*size_frac)
        box = np.clip((extent * frac).astype(int), 3, shape)

        center = coords[int(rng.integers(0, coords.shape[0]))]
        start = np.clip(center - box // 2, 0, shape - box)
        sl = tuple(slice(start[d], start[d] + box[d]) for d in range(out.ndim))

        region_fg = out[sl].astype(bool)
        if not region_fg.any():
            continue

        field = rng.standard_normal(box)
        sigma = rng.uniform(*smoothness)
        field = ndi.gaussian_filter(field, sigma=sigma)
        # pick the mildest threshold (largest blob) tried so far, and stop early once it
        # removes enough of this box's own foreground -- guarantees a visible hole.
        best_blob = None
        for q in np.linspace(0.75, 0.35, max_tries):
            blob = (field > np.quantile(field, q)) & region_fg
            if best_blob is None or blob.sum() > best_blob.sum():
                best_blob = blob
            if blob.sum() >= min_removed_frac * region_fg.sum():
                best_blob = blob
                break

        out[sl] = out[sl] & ~best_blob
    return _bin(out)


def bite(mask, rng=None, n_bites=(1, 2), radius_frac=(0.15, 0.51), offset_frac=(0.0, 0.6),
         roughness=(0.0, 0.3), smoothness=3.0, keep_largest_prob=0.63):
    """Take a big rounded bite out of the object *from the outside* (missing chunk).

    Mimics a prediction that drops a whole region of the object -- e.g. a neurite whose end
    or one side belongs to another segment -- like biting into a donut: unlike
    ``structured_holes`` (carved from the interior) the bite is centred on the surface,
    pushed ``offset_frac`` x radius *outward* along the local normal, so it removes the
    outside of the object first and only reaches the core when the radius is large. The bite
    is a randomly stretched ellipsoid of radius ``radius_frac`` x the mask's largest extent,
    its edge wobbled by smoothed noise of relative amplitude ``roughness``. With probability
    ``keep_largest_prob`` only the largest connected piece survives, so a bite that severs a
    thin neurite truncates it (the cut-off end belongs to "another segment") instead of
    leaving it fragmented.
    """
    rng = _rng(rng)
    out = _bin(mask).astype(bool)
    if out.sum() < 2:
        return out.astype(np.uint8)
    shape = np.array(out.shape)
    # outward normal field from a smoothed copy of the (original) mask
    grads = np.gradient(ndi.gaussian_filter(out.astype(np.float32), 2.0))
    n = int(rng.integers(n_bites[0], n_bites[1] + 1))
    for _ in range(n):
        surf = np.argwhere(out & ~ndi.binary_erosion(out))
        if surf.shape[0] == 0:
            break
        coords = np.argwhere(out)
        extent = float((coords.max(0) - coords.min(0) + 1).max())
        r = max(rng.uniform(*radius_frac) * extent, 2.0)
        p = surf[int(rng.integers(0, surf.shape[0]))]
        nrm = -np.array([g[tuple(p)] for g in grads])
        nrm = nrm / (np.linalg.norm(nrm) + 1e-8)
        center = p + nrm * rng.uniform(*offset_frac) * r
        axes = r * rng.uniform(0.7, 1.3, size=out.ndim)          # random stretch per axis
        amp = rng.uniform(*roughness)
        half = int(np.ceil(axes.max() * (1 + amp) + 1))
        lo = np.clip(np.floor(center).astype(int) - half, 0, shape)
        hi = np.clip(np.floor(center).astype(int) + half + 1, 0, shape)
        if np.any(hi <= lo):
            continue
        sl = tuple(slice(lo[d], hi[d]) for d in range(out.ndim))
        grid = np.meshgrid(*[np.arange(lo[d], hi[d]) for d in range(out.ndim)], indexing="ij")
        dist = np.sqrt(sum(((grid[d] - center[d]) / axes[d]) ** 2 for d in range(out.ndim)))
        if amp > 0:
            noise = ndi.gaussian_filter(rng.standard_normal(dist.shape), smoothness)
            noise /= noise.std() + 1e-8
            dist = dist - amp * noise
        out[sl] &= ~(dist < 1.0)
    if out.any() and rng.random() < keep_largest_prob:
        lab, nl = ndi.label(out)
        if nl > 1:
            out = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return out.astype(np.uint8)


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


def merge_neighbor(mask, rng=None, label=None, inst=None, n_neighbors=(1, 2), gap=10,
                   bridge_radius=(3.0, 8.0), max_size_ratio=10.0, whole_prob=1.0, part_frac=(0.05, 0.4)):
    """Merge the mask with 1-2 real neighbouring instances from the label map (merge error).

    Candidates are labels within ``gap`` voxels of the mask (the dense labels leave the
    membrane / extracellular space unlabelled, typically 1-6 voxels wide at 9 nm, so "touching"
    rarely means adjacent voxels). They are drawn with probability proportional to their
    contact area (voxels within ~2 of their closest approach), preferring neighbours at most
    ``max_size_ratio`` x the mask's size so the merged mask is not almost entirely someone
    else. With probability ``whole_prob`` a chosen neighbour is added whole (its part inside the
    patch); otherwise only its part nearest the contact, ``part_frac`` x the mask's size -- the
    real merges in the ExPID82 GT box are slivers of another object (5-36% of the merged
    segment). Either way a **bridge** fills the unlabelled gap where they come closest: the
    background voxels on near-shortest paths between the two (``d_mask + d_nbr <= sep + 2``)
    within ``bridge_radius`` of the closest-approach point -- so the merged mask is one
    connected object, as a real merge through a hole in the membrane would be. Returns the mask
    unchanged without a label map or a neighbour.
    """
    rng = _rng(rng)
    out = _bin(mask).astype(bool)
    if label is None or not out.any():
        return out.astype(np.uint8)
    label = np.asarray(label)
    d_mask = ndi.distance_transform_edt(~out)
    near = (d_mask <= gap) & (label > 0) & ~out
    if inst is not None:
        near &= label != inst
    ids = np.unique(label[near])
    if ids.size == 0:
        return out.astype(np.uint8)
    dmin = np.asarray(ndi.minimum(d_mask, label, ids))
    contact = np.array([((label == i) & (d_mask <= m + 2)).sum() for i, m in zip(ids, dmin)], float)
    size = np.asarray(ndi.sum(np.ones_like(label), label, ids))
    ok = size <= max_size_ratio * out.sum()
    if ok.any():
        ids, dmin, contact = ids[ok], dmin[ok], contact[ok]
    k = min(int(rng.integers(n_neighbors[0], n_neighbors[1] + 1)), ids.size)
    pick = rng.choice(ids.size, size=k, replace=False, p=contact / contact.sum())
    merged = out.copy()
    grid = np.ogrid[tuple(slice(0, n) for n in label.shape)]
    for j in pick:
        nbr = label == ids[j]
        d_nbr = ndi.distance_transform_edt(~nbr)
        path = d_mask + d_nbr
        sep = float(dmin[j])
        ctr = np.unravel_index(np.argmin(np.where(label == 0, path, np.inf)), label.shape)
        dist_ctr = np.sqrt(sum((g - c) ** 2 for g, c in zip(grid, ctr)))
        if rng.random() >= whole_prob:        # only the sliver of the neighbour nearest the contact
            n_take = max(int(rng.uniform(*part_frac) * out.sum()), 1)
            dn = np.where(nbr, dist_ctr, np.inf)
            if n_take < nbr.sum():
                thr = np.partition(dn[nbr], n_take - 1)[n_take - 1]
                nbr = nbr & (dn <= thr)
        r = rng.uniform(*bridge_radius)
        bridge = (label == 0) & (path <= sep + 2.0) & (dist_ctr <= r)
        merged |= nbr | bridge
    return merged.astype(np.uint8)


def split_instance(mask, rng=None, label=None, inst=None, keep_frac=(0.25, 0.75), wobble=(0.0, 0.25),
                   smoothness=4.0, keep_largest_prob=0.5, max_tries=6, random_axis_prob=0.0):
    """Cut the instance through its own body and keep one side (split error).

    The cut is a plane perpendicular to the instance's principal axis (a random direction with
    ``random_axis_prob``), placed at a random quantile ``keep_frac`` of the voxels along that
    axis -- one ``(lo, hi)`` range, or a list of ranges picked uniformly, e.g.
    ``[[0.05, 0.3], [0.7, 0.95]]`` to keep either a small chip or the big body, as the real
    ExPID82 splits do (median smaller piece 9% of the object) -- and made wavy by smoothed noise of
    relative amplitude ``wobble`` (agglomeration splits follow supervoxel faces, not flat
    planes). One side is kept; with ``keep_largest_prob`` only its largest connected piece.
    The cut always runs through the mask's interior, so the kept piece ends where the image
    shows the object continuing -- unlike a genuine small object, whose end is a membrane.
    Instances that cannot be cut into a 3%..97% split are returned unchanged.
    """
    rng = _rng(rng)
    out = _bin(mask).astype(bool)
    coords = np.argwhere(out)
    if coords.shape[0] < 8:
        return out.astype(np.uint8)
    ctr = coords.mean(0)
    _, _, vt = np.linalg.svd(coords - ctr, full_matrices=False)
    axis = vt[0]
    ranges = np.asarray(keep_frac, float).reshape(-1, 2)
    for _ in range(max_tries):
        if rng.random() < random_axis_prob:
            axis = rng.normal(size=axis.shape)
        a = axis + rng.normal(0, 0.15, size=axis.shape)           # jitter the cut orientation
        a /= np.linalg.norm(a) + 1e-8
        proj = (coords - ctr) @ a
        span = proj.max() - proj.min() + 1e-6
        noise = ndi.gaussian_filter(rng.standard_normal(out.shape), smoothness)
        noise = noise / (noise.std() + 1e-8) * rng.uniform(*wobble) * span
        val = proj + noise[tuple(coords.T)]
        q = rng.uniform(*ranges[rng.integers(len(ranges))])
        side = val < np.quantile(val, q)                          # keep fraction q (one side)
        kept = np.zeros_like(out)
        kept[tuple(coords[side].T)] = True
        if kept.any() and rng.random() < keep_largest_prob:
            lab, nl = ndi.label(kept)
            if nl > 1:
                kept = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
        frac = kept.sum() / coords.shape[0]
        if 0.03 <= frac <= 0.97:
            return kept.astype(np.uint8)
    return out.astype(np.uint8)


# ops that need the label map + instance id (skipped without them)
LABEL_OPS = {"merge_neighbor", "split_instance"}

# name -> (fn, default probability). The label-aware ops default to 0 so configs written
# before they existed keep training exactly as before.
OPS = {
    "morphological": (morphological, 0.2),
    "drop_add_regions": (drop_add_regions, 0.2),
    "fragment": (fragment, 0.1),
    "rough_edges": (rough_edges, 0.2),
    "edge_columns": (edge_columns, 0.2),
    "structured_holes": (structured_holes, 0.2),
    "bite": (bite, 0.2),
    "affine_shift": (affine_shift, 0.2),
    "merge_neighbor": (merge_neighbor, 0.0),
    "split_instance": (split_instance, 0.0),
}


def corrupt(mask, cfg=None, rng=None, label=None, inst=None):
    """Apply a gated random subset of corruption ops (>=1 forced) to a binary mask.

    ``cfg`` maps op-name -> probability, or -> ``{"p": prob, **op_kwargs}`` to also set the op's
    parameters (e.g. ``morphological: {p: 0.3, erode_prob: 1.0}``); missing keys use the op's
    default probability and parameters. ``label`` (the
    patch's instance label map, same shape as ``mask``) and ``inst`` (the mask's id in it)
    enable the label-aware ops; without them those ops are skipped. If no op changed the mask
    (none drawn, or the drawn ones were no-ops, e.g. a merge with no neighbour), one op with a
    non-zero probability is forced, so "worse" always differs from "good". Returns a new
    corrupted binary (0/1) array.
    """
    rng = _rng(rng)
    cfg = cfg or {}
    src = _bin(mask)
    have_label = label is not None

    def entry(name):
        v = cfg.get(name, OPS[name][1])
        if isinstance(v, dict):
            kw = {k: (tuple(x) if isinstance(x, list) and k != "keep_frac" else x) for k, x in v.items() if k != "p"}
            return float(v.get("p", OPS[name][1])), kw
        return float(v), {}

    def run(name, m):
        fn = OPS[name][0]; kw = entry(name)[1]
        return fn(m, rng=rng, label=label, inst=inst, **kw) if name in LABEL_OPS else fn(m, rng=rng, **kw)

    probs = {n: entry(n)[0] for n in OPS if have_label or n not in LABEL_OPS}
    out = src
    for name, p in probs.items():
        if rng.random() < p:
            out = run(name, out)
    pool = [n for n, p in probs.items() if p > 0] or [n for n in OPS if n not in LABEL_OPS]
    for _ in range(8):                      # force a change (>=1 effective op)
        if not np.array_equal(_bin(out), src):
            break
        out = run(str(rng.choice(pool)), src)
    return _bin(out)
