#!/usr/bin/env python
"""Merge score_volume.py shards into per-segment scores and a per-voxel score zarr.

    python scripts/score_to_zarr.py <score_dir> --labels <OME label group> [--workers 32]

Reads <score_dir>/shard_*.npz and writes into <score_dir>:
  rows.npz        all (patch, segment) rows concatenated
  segments.csv    one row per label id: n_patches, n_vox (summed over patches), score
                  (wmean_n2000, below), score_wmean (all patches), score_min
  voxel_score.zarr  zarr3 OME-NGFF 0.5 multiscale float32 on the label grid (s0 = the label's level 0,
                  s1..s3 = the per-segment lookup applied to the label strided by 2/4/8 -- nearest, no
                  averaging), same scale / translation as the labels so it overlays raw + labels.
                  Each voxel holds its segment's score; NaN = background or never scored.

Segment score (wmean_n2000, as GTBoxEval): voxel-weighted mean of its raw patch scores over the patches
where it has >= 2000 voxels, falling back to all its patches when none has that many.
"""
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import zarr
from zarr.codecs import ZstdCodec

SHARD, INNER, NLEVELS = 512, 128, 4
G = {}


def _level0(group):
    g = zarr.open_group(group, mode="r")
    ms = g.attrs.asdict()["ome"]["multiscales"][0]
    ds = ms["datasets"][0]
    scale, trans = None, [0.0] * 3
    for t in ds["coordinateTransformations"]:
        if t["type"] == "scale":
            scale = t["scale"]
        elif t["type"] == "translation":
            trans = t["translation"]
    return ds["path"], ms["axes"], [float(s) for s in scale], [float(t) for t in trans]


def init(labels, lpath, out, ids, vals):
    G.update(lab=zarr.open_group(labels, mode="r")[lpath], dst=zarr.open_group(out, mode="r+"), ids=ids, vals=vals)


def work(args):
    lvl, z, y, x = args
    f = 2 ** lvl
    dst = G["dst"][f"s{lvl}"]
    sl = tuple(slice(a, min(a + SHARD, n)) for a, n in zip((z, y, x), dst.shape))
    src = tuple(slice(s.start * f, s.stop * f, f) for s in sl)
    l = np.asarray(G["lab"][src])
    ids, vals = G["ids"], G["vals"]
    i = np.clip(np.searchsorted(ids, l), 0, len(ids) - 1)
    v = np.where(ids[i] == l, vals[i], np.float32(np.nan)).astype(np.float32)
    dst[sl] = v
    return int(np.isfinite(v).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("score_dir")
    ap.add_argument("--labels", required=True, help="OME multiscale label group that was scored")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    sd = Path(a.score_dir)

    shards = sorted(sd.glob("shard_*.npz"))
    keys = ("grid_idx", "coord", "label", "n_vox", "n_slices", "score", "precision")
    parts = [np.load(f) for f in shards]
    R = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    np.savez(sd / "rows.npz", **R)

    lab, inv = np.unique(R["label"], return_inverse=True)
    w = R["n_vox"].astype(np.float64); s = R["score"].astype(np.float64)
    n_p = np.bincount(inv); n_v = np.bincount(inv, w)
    wmean = np.bincount(inv, w * s) / n_v
    big = w >= 2000
    nb = np.bincount(inv, w * big, minlength=len(lab)); vb = np.bincount(inv, w * s * big, minlength=len(lab))
    score = np.where(nb > 0, vb / np.maximum(nb, 1), wmean)
    smin = np.full(len(lab), np.inf); np.minimum.at(smin, inv, s)
    with open(sd / "segments.csv", "w") as f:
        f.write("label,n_patches,n_vox,score,score_wmean,score_min\n")
        for r in zip(lab, n_p, n_v.astype(np.int64), score, wmean, smin):
            f.write("%d,%d,%d,%.4f,%.4f,%.4f\n" % r)
    q = np.percentile(score, [1, 5, 25, 50, 75, 95, 99])
    print(f"{len(shards)} shards, {len(R['label'])} rows, {len(lab)} segments; "
          f"segment score percentiles [1 5 25 50 75 95 99]: {np.round(q, 2).tolist()}; "
          f"flagged (< -0.1): {(score < -0.1).mean():.3f}", flush=True)

    lpath, axes, scale, trans = _level0(a.labels)
    shp0 = zarr.open_group(a.labels, mode="r")[lpath].shape
    out = sd / "voxel_score.zarr"
    dst = zarr.open_group(str(out), mode="w", zarr_format=3)
    datasets, tasks = [], []
    for k in range(NLEVELS):
        f = 2 ** k
        shp = tuple(-(-n // f) for n in shp0)
        dst.create_array(f"s{k}", shape=shp, dtype="float32", fill_value=float("nan"),
                         shards=(SHARD,) * 3, chunks=(INNER,) * 3, compressors=ZstdCodec(level=5))
        # strided sampling: s_k index i is s0 voxel f*i, so the translation is unchanged
        datasets.append({"path": f"s{k}", "coordinateTransformations": [
            {"type": "scale", "scale": [c * f for c in scale]}, {"type": "translation", "translation": trans}]})
        tasks += [(k, z, y, x) for z, y, x in product(*(range(0, n, SHARD) for n in shp))]
    dst.attrs.update({"ome": {"version": "0.5", "multiscales": [
                          {"name": "segment score (wmean_n2000 over 96^3 patches)", "axes": axes, "datasets": datasets}]},
                      "segscorer": {"aggregation": "wmean_n2000", "source_labels": a.labels,
                                    "ckpt": str(parts[0]["ckpt"]), "rows": str(sd / "rows.npz"),
                                    "n_segments": int(len(lab)), "flag_thresh": -0.1,
                                    "description": "per-voxel score of the segment containing the voxel; "
                                                   "NaN = background or segment never scored"}})
    print(f"levels s0..s{NLEVELS-1}, {len(tasks)} shard tasks -> {out}", flush=True)
    with ProcessPoolExecutor(a.workers, initializer=init,
                             initargs=(a.labels, lpath, str(out), lab.astype(np.uint64), score.astype(np.float32))) as ex:
        for k, _ in enumerate(ex.map(work, tasks, chunksize=1)):
            if k % 50 == 0:
                print(f"{k+1}/{len(tasks)}", flush=True)
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
