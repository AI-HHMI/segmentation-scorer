import numpy as np
from scipy import ndimage as ndi

from segscorer.corruption import corrupt, merge_neighbor, split_instance, OPS, LABEL_OPS


def _two_rods(gap=0):
    """label map with two parallel rods (ids 1, 2), touching (gap=0) or `gap` voxels apart,
    plus a far-away blob (id 3) that must never be merged."""
    lab = np.zeros((32, 32, 32), np.int64)
    lab[10:14, 10:14, 2:30] = 1
    lab[14 + gap:18 + gap, 10:14, 2:30] = 2
    lab[26:30, 26:30, 2:6] = 3
    return lab


def test_merge_neighbor_adds_whole_touching_neighbour_only():
    lab = _two_rods()
    out = merge_neighbor(lab == 1, rng=np.random.default_rng(0), label=lab, inst=1)
    assert out[lab == 1].all() and out[lab == 2].all()     # union with the touching rod
    assert not out[lab == 3].any()                          # never the far blob
    assert (out.astype(bool) & (lab == 0)).sum() < 40          # at most a small bridge


def test_merge_neighbor_bridges_gap_into_one_object_and_noop_without_neighbour():
    lab = _two_rods(gap=4)
    for seed in range(5):
        out = merge_neighbor(lab == 1, rng=np.random.default_rng(seed), label=lab, inst=1).astype(bool)
        assert out[lab == 2].all() and not out[lab == 3].any()
        assert ndi.label(out)[1] == 1                            # bridged: one connected object
        bridge = out & (lab == 0)
        assert bridge.any()
        zs = np.where(bridge.any(axis=(0, 1)))[0]
        assert zs.max() - zs.min() + 1 <= 17                     # local (<= ball of r 8), not the whole 28-long gap
    alone = np.zeros_like(lab); alone[5:9, 5:9, 5:9] = 7
    same = merge_neighbor(alone == 7, rng=np.random.default_rng(0), label=alone, inst=7)
    assert np.array_equal(same, (alone == 7).astype(np.uint8))
    assert np.array_equal(merge_neighbor(lab == 1, label=None), (lab == 1).astype(np.uint8))


def test_split_instance_keeps_one_side_through_the_body():
    lab = _two_rods()
    m = lab == 1
    ext = []
    for seed in range(10):
        out = split_instance(m, rng=np.random.default_rng(seed)).astype(bool)
        assert out.sum() < m.sum() and (out & ~m).sum() == 0          # strict subset
        assert 0.03 <= out.sum() / m.sum() <= 0.97
        zs = np.where(out.any(axis=(0, 1)))[0]
        ext.append(zs.max() - zs.min() + 1)
    assert np.median(ext) < 28                                        # mostly cut across the long (z) axis
    # bimodal keep: either a chip or the big body, never the middle
    fr = [split_instance(m, rng=np.random.default_rng(s_), keep_frac=[[0.05, 0.3], [0.7, 0.95]],
                         wobble=(0, 0), keep_largest_prob=0).sum() / m.sum() for s_ in range(20)]
    assert all(f <= 0.35 or f >= 0.65 for f in fr) and min(fr) < 0.35 < 0.65 < max(fr)


def test_corrupt_always_changes_mask_and_label_ops_need_label():
    lab = _two_rods()
    m = (lab == 1).astype(np.uint8)
    only_label = {n: (0.5 if n in LABEL_OPS else 0.0) for n in OPS}
    for seed in range(20):
        rng = np.random.default_rng(seed)
        out = corrupt(m, only_label, rng, label=lab, inst=1)
        assert not np.array_equal(out, m)
    # without a label map the label ops are skipped and a shape op is forced instead
    out = corrupt(m, only_label, np.random.default_rng(0))
    assert not np.array_equal(out, m) and not out[lab == 2].any()


def test_merge_neighbor_partial_adds_sliver_and_corrupt_passes_op_kwargs():
    lab = _two_rods()
    m = lab == 1
    out = merge_neighbor(m, rng=np.random.default_rng(0), label=lab, inst=1, whole_prob=0.0,
                         part_frac=(0.2, 0.2)).astype(bool)
    got = (out & (lab == 2)).sum()
    assert 0 < got <= 0.2 * m.sum() + 1 and ndi.label(out)[1] == 1
    cfg = {n: 0.0 for n in OPS}
    cfg["morphological"] = {"p": 1.0, "erode_prob": 1.0, "max_iter": 1}
    out = corrupt(m.astype(np.uint8), cfg, np.random.default_rng(0))
    assert out.sum() < m.sum() and not (out.astype(bool) & ~m).any()     # erosion only


def test_corrupt_old_configs_unchanged_signature():
    lab = _two_rods()
    out = corrupt((lab == 1).astype(np.uint8), {"morphological": 1.0}, np.random.default_rng(0))
    assert out.dtype == np.uint8 and out.shape == lab.shape


def test_select_instance_size_balanced_and_returns_id():
    from segscorer.data import _select_instance
    lab = np.zeros((48, 48, 48), np.int64)
    lab[:, :, :24] = 1                                  # one big instance
    for i in range(20):                                 # 20 small ones
        x, y = 4 + (i % 5) * 9, 4 + (i // 5) * 9
        lab[x:x + 4, y:y + 4, 30:36] = 10 + i
    rng = np.random.default_rng(0)
    big_uniform = np.mean([_select_instance(lab, rng, 64, 3, return_id=True)[1] == 1 for _ in range(400)])
    big_balanced = np.mean([_select_instance(lab, rng, 64, 3, size_balanced=True, return_id=True)[1] == 1
                            for _ in range(400)])
    assert big_uniform < 0.15 and 0.35 < big_balanced < 0.65
    m, i = _select_instance(lab, rng, 64, 3, return_id=True)
    assert np.array_equal(m, lab == i)
    assert _select_instance(lab, rng, 64, 3).dtype == bool   # old call signature unchanged


def test_morphological_local_erosion_removes_compact_rim_patch_only():
    from segscorer.corruption import morphological
    m = np.zeros((40, 40, 40), np.uint8); m[8:32, 8:32, 8:32] = 1
    out = morphological(m, rng=np.random.default_rng(0), max_iter=1, erode_prob=1.0,
                        local_frac=(0.2, 0.2), n_patches=(1, 1)).astype(bool)
    rem = m.astype(bool) & ~out
    shell = m.astype(bool) & ~ndi.binary_erosion(m)
    assert not (out & ~m.astype(bool)).any() and rem.any() and (rem <= shell).all()
    assert abs(rem.sum() / shell.sum() - 0.2) < 0.02           # the requested share of the shell
    assert ndi.label(rem)[1] == 1                               # one compact patch, not a peel
