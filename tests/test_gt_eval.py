import numpy as np

from segscorer.gt_eval import patch_instances, segment_metrics, _auc


def test_segment_metrics_split_vs_exact():
    gt = np.zeros((20, 20, 20), np.uint64)
    gt[2:18, 2:8, 2:8] = 1          # object 1 (proofread splits it in two)
    gt[2:18, 12:18, 2:8] = 2        # object 2 (proofread gets it exactly)
    seg = np.zeros_like(gt)
    seg[2:10, 2:8, 2:8] = 11
    seg[10:18, 2:8, 2:8] = 12
    seg[gt == 2] = 20
    m = segment_metrics(gt, seg)
    assert set(m) == {11, 12, 20}
    voi20, iou20 = m[20]
    assert iou20 == 1.0 and abs(voi20) < 1e-9
    for j in (11, 12):
        voi, iou = m[j]
        assert abs(iou - 0.5) < 1e-9 and voi > 0.9     # one bit of split


def test_patch_instances_filter_and_auc():
    lab = np.zeros((16, 16, 16), np.int64)
    lab[2:8, 2:8, 2:8] = 1                  # 216 voxels, 6 slices -> kept
    lab[10:14, 10:14, 10:11] = 2            # 16 voxels -> dropped (min_voxels)
    ids = [i for i, *_ in patch_instances(lab)]
    assert ids == [1]
    x = np.array([0.1, 0.2, 0.9, 1.0]); pos = np.array([True, True, False, False])
    assert _auc(x, pos) == 1.0
