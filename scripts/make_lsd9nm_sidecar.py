#!/usr/bin/env python
"""Build an OME-NGFF sidecar for the Cortex / Hippocampus 9 nm LICONN volumes and their manual GT.

In ``/groups/miaai/miaai/lsd_segmentations/<T>_9nm.zarr`` the raw is a bare array (the store root
carries the multiscales block) and ``labels/manual_gt-cell-final`` is a bare array whose position
lives only in custom attributes (``offset`` in nm, ZYX). miao (and GTBoxEval) need each layer as an
OME multiscale group under one container, so this writes, per tissue, a zarr v3 container

    <DST>/<T>.zarr/raw   group, multiscales -> s0 = symlink to <T>_9nm.zarr/raw      (offset 0)
    <DST>/<T>.zarr/gt    group, multiscales -> s0 = symlink to manual_gt-cell-final (its offset)
    <DST>/<T>.zarr/seg   symlink to the LSD segments group in <T>_9nm_INFERENCE.zarr

No pixel data is copied and the sources are never opened for writing.

    python scripts/make_lsd9nm_sidecar.py
"""

import json
from pathlib import Path

SRC = Path("/groups/miaai/miaai/lsd_segmentations")
DST = Path("/groups/karashchuk/karashchuklab/segmentation-datasets/lsd_9nm")
SEGS = {
    "Cortex": "segments_sws_t05_b4_xy30_z40_lsd80_mean_Cortex_all_liconn",
    "Hippocampus": "segments_sws_t05_b4_xy20_z40_lsd80_mean_Hippocampus_all_liconn",
}
GROUP = {"zarr_format": 3, "node_type": "group", "attributes": {}}


def _multiscale(name, voxel, offset):
    axes = [{"name": a, "type": "space", "unit": "nanometer"} for a in "zyx"]
    ds = [{"path": "s0", "coordinateTransformations": [
        {"type": "scale", "scale": list(map(float, voxel))},
        {"type": "translation", "translation": list(map(float, offset))}]}]
    return {**GROUP, "attributes": {"ome": {"version": "0.5", "multiscales": [
        {"name": name, "axes": axes, "datasets": ds}]}}}


def _layer(dst, name, array):
    meta = json.loads((array / "zarr.json").read_text())["attributes"]
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "zarr.json").write_text(json.dumps(
        _multiscale(name, meta["voxel_size"], meta["offset"]), indent=1))
    link = dst / "s0"
    if link.is_symlink():
        link.unlink()
    link.symlink_to(array)


def _symlink(link, target):
    if link.is_symlink():
        link.unlink()
    link.symlink_to(target)


def main():
    for t, seg in SEGS.items():
        root = DST / f"{t}.zarr"
        root.mkdir(parents=True, exist_ok=True)
        (root / "zarr.json").write_text(json.dumps(GROUP))
        _layer(root / "raw", "raw", SRC / f"{t}_9nm.zarr/raw")
        _layer(root / "gt", "manual_gt-cell-final", SRC / f"{t}_9nm.zarr/labels/manual_gt-cell-final")
        _symlink(root / "seg", SRC / f"{t}_9nm_INFERENCE.zarr" / seg)
        print(f"wrote {root}")


if __name__ == "__main__":
    main()
