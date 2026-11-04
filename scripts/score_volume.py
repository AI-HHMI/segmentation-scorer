#!/usr/bin/env python
"""Score every segment of a labelled volume with a trained SegScorer checkpoint.

The volume (a miao config with sequential sampling, e.g. configs/data/lsd9nm_<tissue>_full.yaml) is tiled into a non-overlapping 96^3 grid (9 nm, miao sequential sampling). In each
patch every label id with >= MIN_VOXELS voxels spanning >= MIN_SLICES z-slices (the training
instance filter) is scored as a single-instance mask, all slices present, no augmentation.
The frozen encoder runs once per patch; the mask heads are batched over the patch's instances.

Shard i of n takes a contiguous block of the grid. Output: <out>/shard_{i:03d}.npz with one row
per (patch, instance): grid_idx, coord (patch centre, raw-s0 voxels xyz), label id, n_vox,
n_slices, score, precision.

    python scripts/score_volume.py --ckpt last.ckpt --config configs/data/lsd9nm_cortex_full.yaml \
        --shard 0 --nshards 8 --out results/
"""
import argparse, time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from miao import VolumeDataset, load_config

from segscorer.lightning_module import SegScorer

MIN_VOXELS, MIN_SLICES = 64, 3


def collate(batch):
    (s,) = batch
    return s


def instances(label):
    """label (X,Y,Z) int64 -> (ids, masks bool (K,X,Y,Z), n_vox, n_slices)."""
    ids, inv, cnt = np.unique(label, return_inverse=True, return_counts=True)
    inv = inv.reshape(label.shape)
    keep = []
    for k, (i, c) in enumerate(zip(ids, cnt)):
        if i == 0 or c < MIN_VOXELS:
            continue
        m = inv == k
        ns = int(m.any(axis=(0, 1)).sum())
        if ns >= MIN_SLICES:
            keep.append((int(i), m, int(c), ns))
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", required=True, help="miao config, sequential sampling")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="max patches (testing)")
    ap.add_argument("--chunk", type=int, default=32, help="instances per head batch")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module = SegScorer.load_from_checkpoint(a.ckpt, map_location="cpu")
    model = module.model.to(dev).eval()

    ds = VolumeDataset(load_config(a.config))
    n = len(ds)
    lo, hi = a.shard * n // a.nshards, (a.shard + 1) * n // a.nshards
    idx = list(range(lo, hi))[: a.limit]
    print(f"grid {n} patches; shard {a.shard}/{a.nshards}: [{lo}, {hi}) -> {len(idx)}", flush=True)
    dl = DataLoader(Subset(ds, idx), batch_size=1, collate_fn=collate, num_workers=a.workers,
                    multiprocessing_context="spawn" if a.workers else None,
                    prefetch_factor=4 if a.workers else None)

    rows = {k: [] for k in ("grid_idx", "coord", "label", "n_vox", "n_slices", "score", "precision")}
    t0 = time.time()
    with torch.inference_mode():
        for j, s in enumerate(dl):
            g = idx[j]
            insts = instances(s["label"][0].numpy())
            if not insts:
                continue
            img = s["img"].float()[None].to(dev)                    # (1,L,C,X,Y,Z)
            bbox = s["bbox"].float()[None].to(dev) if s.get("bbox") is not None else None
            px = s["pixel_size"].float()[None].to(dev) if s.get("pixel_size") is not None else None
            vt, vc = model.encode_volume(img, bbox, px)
            for c0 in range(0, len(insts), a.chunk):
                part = insts[c0:c0 + a.chunk]
                B = len(part)
                mask = torch.from_numpy(np.stack([p[1] for p in part])).to(dev, torch.uint8)
                present = torch.ones(B, mask.shape[-1], dtype=torch.bool, device=dev)
                sc, pr = model.score(vt.expand(B, -1, -1), vc.expand(B, -1, -1), mask, present)
                for p, si, pi in zip(part, sc.float().cpu().numpy(), pr.float().cpu().numpy()):
                    rows["grid_idx"].append(g); rows["coord"].append(s["meta"]["coordinate"])
                    rows["label"].append(p[0]); rows["n_vox"].append(p[2]); rows["n_slices"].append(p[3])
                    rows["score"].append(si); rows["precision"].append(pi)
            if j % 200 == 0:
                el = time.time() - t0
                print(f"{j+1}/{len(idx)} patches, {len(rows['label'])} scored, {el:.0f}s "
                      f"({(j+1)/el:.2f} patch/s)", flush=True)

    np.savez(out / f"shard_{a.shard:03d}.npz",
             grid_idx=np.array(rows["grid_idx"], np.int64),
             coord=np.array(rows["coord"], np.int64).reshape(-1, 3),
             label=np.array(rows["label"], np.int64),
             n_vox=np.array(rows["n_vox"], np.int64),
             n_slices=np.array(rows["n_slices"], np.int64),
             score=np.array(rows["score"], np.float32),
             precision=np.array(rows["precision"], np.float32),
             ckpt=str(a.ckpt), config=str(a.config))
    print(f"done: {len(idx)} patches, {len(rows['label'])} rows, {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
