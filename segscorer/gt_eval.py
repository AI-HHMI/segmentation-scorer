"""Held-out check of the scorer against a manually proofread ground-truth box, during training.

``GTBoxEval`` is a Lightning callback. On fit start it caches a fixed grid of patches lying
inside the GT box (two miao configs over the same box: one with the manual GT labels, one with
the segmentation being scored -- here the proofread labels), and computes, for every segment of
the scored labels, its VOI (lsd_neuron_segmentation's ``sweep_mws_vs_gt.score()``: funlib
``rand_voi`` on GT-labelled voxels, applied to the GT objects the segment touches) and its IoU
with the best-matching GT object. Every ``every_n_epochs`` (and at the last epoch) it scores
both label sets on the cached patches and logs, under ``gtbox/``:

  rho_iou, rho_neg_voi   Spearman of the scored labels' segment score vs IoU / -VOI (higher =
                         the score tracks real errors)
  auc_iou_lt_0.5         AUC of the score for picking out segments with IoU < 0.5 (fragments)
  gt_flag_frac           fraction of GT segments scoring < ``flag_thresh`` (default -0.1, the
                         raw clean/corrupt threshold; false alarms on
                         correct objects); pr_flag_frac the same for the scored labels
  gt_minus_pr_median     median GT score - median scored-label score (should be > 0)
  canary_<id>            score of chosen GT segments (e.g. a correct object the scorer used to flag)

Segment score = voxel-weighted mean of its RAW patch scores over the patches where it has at
least ``min_patch_vox`` voxels (default 2000; patches where a segment only clips a corner carry
little information) -- the raw aggregation that tracked VOI / IoU best on this box.
"""

import json
from pathlib import Path

import numpy as np
import torch
import zarr
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.utilities import rank_zero_info
from scipy.stats import rankdata, spearmanr

SLICE_AXIS = 2


def patch_instances(label, min_voxels=64, min_slices=3):
    """Scored instances of a patch label map ``(X, Y, Z)`` -- the training instance filter.
    Returns a list of ``(id, mask, n_vox, n_slices)``."""
    ids, inv, cnt = np.unique(label, return_inverse=True, return_counts=True)
    inv = inv.reshape(label.shape)
    out = []
    for k, (i, c) in enumerate(zip(ids, cnt)):
        if i == 0 or c < min_voxels:
            continue
        m = inv == k
        ns = int(m.any(axis=tuple(a for a in range(label.ndim) if a != SLICE_AXIS)).sum())
        if ns >= min_slices:
            out.append((int(i), m, int(c), ns))
    return out


def _voi_score(gt_m, seg_m):
    """sweep_mws_vs_gt.score(): rand_voi on GT-labelled voxels; VOI = split + merge."""
    from funlib.evaluate import rand_voi
    r = rand_voi(gt_m, seg_m, return_cluster_scores=False)
    return float(r["voi_split"] + r["voi_merge"])


def segment_metrics(gt, seg):
    """Per segment of ``seg`` (both ZYX arrays on the same grid): local VOI on the GT objects it
    touches (GT-labelled voxels only, as ``_voi_score``) and IoU with its best-matching GT object.

    Computed from the (seg, gt) contingency table instead of re-running ``rand_voi`` on the
    whole box per segment -- identical numbers, but O(table) per segment rather than O(voxels),
    which matters for raw segmentations with thousands of segments in the box."""
    m = (gt > 0) | (seg > 0)
    sid, p = np.unique(seg[m], return_inverse=True)          # compact seg ids
    g = gt[m].astype(np.int64)
    key, cnt = np.unique(p.astype(np.int64) * (int(g.max()) + 1) + g, return_counts=True)
    P, G = key // (int(g.max()) + 1), key % (int(g.max()) + 1)
    ns = np.bincount(P, cnt)                                   # seg sizes (any voxel)
    ng = np.bincount(G, cnt)                                   # GT sizes
    lab = G > 0                                                # GT-labelled cells
    Pl, Gl, Cl = P[lab], G[lab], cnt[lab].astype(np.float64)
    og = np.argsort(Gl, kind="stable")
    g_lo = np.searchsorted(Gl[og], np.arange(ng.size)); g_hi = np.searchsorted(Gl[og], np.arange(ng.size), "right")
    op = np.argsort(Pl, kind="stable")
    p_lo = np.searchsorted(Pl[op], np.arange(sid.size)); p_hi = np.searchsorted(Pl[op], np.arange(sid.size), "right")

    def ent(w):
        w = w[w > 0] / w.sum()
        return -(w * np.log2(w)).sum()

    out = {}
    for j in range(sid.size):
        if sid[j] == 0 or p_hi[j] == p_lo[j]:
            continue                                           # background / no GT overlap
        mine = op[p_lo[j]:p_hi[j]]                             # this segment's GT cells
        k = mine[np.argmax(Cl[mine])]
        iou = Cl[k] / (ns[j] + ng[Gl[k]] - Cl[k])
        idx = og[np.concatenate([np.arange(g_lo[o], g_hi[o]) for o in Gl[mine]])]
        cc = Cl[idx]                                           # all cells of the touched GT objects
        _, gi = np.unique(Gl[idx], return_inverse=True); _, si = np.unique(Pl[idx], return_inverse=True)
        hj = ent(cc)
        voi = (hj - ent(np.bincount(gi, cc))) + (hj - ent(np.bincount(si, cc)))
        out[int(sid[j])] = (float(voi), float(iou))
    return out


def _level0(group_path):
    """(shape, scale, translation) of an OME multiscale's first dataset, ZYX, in the group's
    dataset units (group-level scales cancel in offsets between layers of one container)."""
    g = zarr.open_group(group_path, mode="r")
    ds = g.attrs.asdict()["ome"]["multiscales"][0]["datasets"][0]
    scale, trans = None, [0.0, 0.0, 0.0]
    for t in ds["coordinateTransformations"]:
        if t["type"] == "scale":
            scale = t["scale"]
        elif t["type"] == "translation":
            trans = t["translation"]
    return g[ds["path"]], np.asarray(scale, float), np.asarray(trans, float)


def box_arrays(gt_group, seg_group):
    """Read the GT array and the matching crop of the segmentation's level 0 (same grid)."""
    gt_arr, gs, gtr = _level0(gt_group)
    seg_arr, ss, str_ = _level0(seg_group)
    if not np.allclose(gs, ss):
        raise ValueError(f"GT scale {gs} != segmentation scale {ss}")
    off = np.round((gtr - str_) / ss).astype(int)
    sl = tuple(slice(o, o + n) for o, n in zip(off, gt_arr.shape))
    return np.asarray(gt_arr[:]), np.asarray(seg_arr[sl])


def _auc(x, pos):
    r = rankdata(x); n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float(1 - (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


class GTBoxEval(Callback):
    def __init__(self, gt_config, pr_config, every_n_epochs=50, canary_ids=(), flag_thresh=-0.1,
                 min_voxels=64, min_slices=3, chunk=32, min_patch_vox=2000, prefix="gtbox"):
        self.gt_config, self.pr_config = gt_config, pr_config
        self.prefix = prefix                    # metric namespace, one per GT box
        self.every = int(every_n_epochs)
        self.canary = [int(c) for c in canary_ids]
        self.flag_thresh = float(flag_thresh)
        self.min_voxels, self.min_slices, self.chunk = min_voxels, min_slices, chunk
        self.min_patch_vox = min_patch_vox
        self.patches = None

    # ------------------------------------------------------------------ setup
    def _load(self):
        from miao import VolumeDataset, load_config
        cg, cp = load_config(self.gt_config), load_config(self.pr_config)
        dg, dp = VolumeDataset(cg), VolumeDataset(cp)
        if len(dg) != len(dp):
            raise ValueError(f"GT / scored grids differ: {len(dg)} vs {len(dp)} patches")
        self.patches = []
        for i in range(len(dg)):
            a, b = dg[i], dp[i]
            if list(a["meta"]["coordinate"]) != list(b["meta"]["coordinate"]):
                raise ValueError(f"patch {i}: GT / scored grids are not aligned")
            self.patches.append(dict(img=b["img"].half(), bbox=b["bbox"].float(),
                                     pixel_size=b["pixel_size"].float(),
                                     gt=a["label"][0].numpy().astype(np.uint32),
                                     pr=b["label"][0].numpy().astype(np.uint32)))
        vg, vp = cg.volumes[0], cp.volumes[0]
        gt, seg = box_arrays(f"{vg.path}/{vg.label_key}", f"{vp.path}/{vp.label_key}")
        self.metrics = segment_metrics(gt, seg)
        rank_zero_info(f"GTBoxEval[{self.prefix}]: {len(self.patches)} patches, {len(self.metrics)} scored-label "
                       f"segments with VOI/IoU vs GT ({len(np.unique(gt)) - 1} GT objects)")

    def on_fit_start(self, trainer, pl_module):
        if trainer.is_global_zero and self.patches is None:
            self._load()

    # ------------------------------------------------------------------ eval
    @torch.no_grad()
    def segment_scores(self, model, device):
        """Score both label sets on the cached patches; returns ``{"gt": {id: score}, "pr": ...}``
        (raw, voxel-weighted mean over each segment's patches with >= min_patch_vox voxels)."""
        if self.patches is None:
            self._load()
        rows = {"gt": [], "pr": []}                       # (label, n_vox, score)
        was_training = model.training
        model.eval()
        for p in self.patches:
            vt, vc = model.encode_volume(p["img"].float()[None].to(device), p["bbox"][None].to(device),
                                         p["pixel_size"][None].to(device))
            for tag in ("gt", "pr"):
                insts = patch_instances(p[tag], self.min_voxels, self.min_slices)
                for c0 in range(0, len(insts), self.chunk):
                    part = insts[c0:c0 + self.chunk]; B = len(part)
                    mask = torch.from_numpy(np.stack([q[1] for q in part])).to(device, torch.uint8)
                    present = torch.ones(B, mask.shape[-1], dtype=torch.bool, device=device)
                    sc, _ = model.score(vt.expand(B, -1, -1), vc.expand(B, -1, -1), mask, present)
                    rows[tag] += [(q[0], q[2], float(s)) for q, s in zip(part, sc.float().cpu())]
        if was_training:
            model.train()
        seg = {}
        for tag, rr in rows.items():
            r = np.array(rr, float)
            r = r[r[:, 1] >= self.min_patch_vox]
            lab, inv = np.unique(r[:, 0].astype(np.int64), return_inverse=True)
            seg[tag] = dict(zip(lab.tolist(), (np.bincount(inv, r[:, 1] * r[:, 2]) / np.bincount(inv, r[:, 1])).tolist()))
        return seg

    def evaluate(self, model, device):
        """Score both label sets on the cached patches; returns the gtbox metric dict."""
        seg = self.segment_scores(model, device)
        common = [j for j in seg["pr"] if j in self.metrics]
        x = np.array([seg["pr"][j] for j in common])
        voi = np.array([self.metrics[j][0] for j in common]); iou = np.array([self.metrics[j][1] for j in common])
        ok = np.isfinite(voi)
        gts, prs = np.array(list(seg["gt"].values())), np.array(list(seg["pr"].values()))
        P = self.prefix
        out = {f"{P}/rho_iou": float(spearmanr(x, iou)[0]),
               f"{P}/rho_neg_voi": float(spearmanr(x[ok], -voi[ok])[0]),
               f"{P}/auc_iou_lt_0.5": _auc(x, iou < 0.5),
               f"{P}/gt_flag_frac": float((gts < self.flag_thresh).mean()),
               f"{P}/pr_flag_frac": float((prs < self.flag_thresh).mean()),
               f"{P}/gt_minus_pr_median": float(np.median(gts) - np.median(prs))}
        for c in self.canary:
            out[f"{P}/canary_{c}"] = float(seg["gt"].get(c, float("nan")))
        return out

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking or not trainer.is_global_zero:
            return
        ep = trainer.current_epoch
        if (ep + 1) % self.every != 0 and ep != trainer.max_epochs - 1:
            return
        if self.patches is None:
            self._load()
        m = self.evaluate(pl_module.model, pl_module.device)
        for k, v in m.items():
            pl_module.log(k, v, rank_zero_only=True)
        rank_zero_info(f"GTBoxEval[{self.prefix}] epoch {ep}: " + json.dumps({k.split('/')[-1]: round(v, 3) for k, v in m.items()}))
