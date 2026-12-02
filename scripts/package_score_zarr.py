#!/usr/bin/env python
"""Package a segscorer per-voxel score zarr as a Fileglancer-friendly OME-Zarr.

Fileglancer builds its Neuroglancer layers from OME-NGFF metadata only and
shows one hue per channel. The score is therefore baked into an RGB uint8
array (channels R, G, B) with a matplotlib colormap. Fileglancer adds one
layer per channel with additive blending, so the three channels recombine
into the colour. NaN voxels (background or never scored) are written black.

The source zarr is opened read-only and never modified. The output directory
must not exist yet.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import zarr
from zarr.codecs import ZstdCodec

DEFAULT_CMAP = "RdYlGn"
DEFAULT_VMIN = -1.5
DEFAULT_VMAX = 1.5
N_COLORS = 256
SLAB_Z = 64  # z-slab size used when mapping a shard block, bounds peak memory
CHANNEL_LABELS = ("score red", "score green", "score blue")
CHANNEL_COLOURS = ("FF0000", "00FF00", "0000FF")


def colormap_lut(name: str, n: int = N_COLORS) -> np.ndarray:
    """Return an (n, 3) uint8 lookup table from a matplotlib colormap."""
    import matplotlib

    cmap = matplotlib.colormaps[name]
    rgba = cmap(np.linspace(0.0, 1.0, n))
    return np.rint(rgba[:, :3] * 255).astype(np.uint8)


def score_to_rgb(scores: np.ndarray, lut: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Map float scores to a (3, ...) uint8 RGB array; NaN and inf become black."""
    n = len(lut)
    finite = np.isfinite(scores)
    with np.errstate(invalid="ignore"):
        t = (scores - vmin) / (vmax - vmin)
        idx = np.rint(t * (n - 1))
    idx = np.clip(np.where(finite, idx, 0), 0, n - 1).astype(np.uint8)
    out = np.empty((3,) + scores.shape, dtype=np.uint8)
    for c in range(3):
        out[c] = lut[:, c][idx]
        out[c][~finite] = 0
    return out


def package_level(src, dst, lut: np.ndarray, vmin: float, vmax: float) -> None:
    """Write one pyramid level block by block, aligned to the source shards."""
    z_total, y_total, x_total = src.shape
    bz, by, bx = src.shards or src.chunks
    for z0 in range(0, z_total, bz):
        for y0 in range(0, y_total, by):
            for x0 in range(0, x_total, bx):
                z1, y1, x1 = min(z0 + bz, z_total), min(y0 + by, y_total), min(x0 + bx, x_total)
                block = np.asarray(src[z0:z1, y0:y1, x0:x1], dtype=np.float32)
                rgb = np.empty((3,) + block.shape, dtype=np.uint8)
                for s in range(0, block.shape[0], SLAB_Z):
                    rgb[:, s : s + SLAB_Z] = score_to_rgb(block[s : s + SLAB_Z], lut, vmin, vmax)
                dst[:, z0:z1, y0:y1, x0:x1] = rgb


def pick_default_z(arr) -> tuple[int, np.ndarray]:
    """Return the z index with the most finite voxels, and all per-slice counts."""
    counts = np.array([int(np.isfinite(np.asarray(arr[z])).sum()) for z in range(arr.shape[0])])
    return int(np.argmax(counts)), counts


def channel_entries(vmin: float, vmax: float) -> list[dict]:
    return [
        {
            "label": label,
            "color": colour,
            "active": True,
            "coefficient": 1,
            "family": "linear",
            "inverted": False,
            "window": {"start": 0, "end": 255, "min": 0, "max": 255},
        }
        for label, colour in zip(CHANNEL_LABELS, CHANNEL_COLOURS)
    ]


def build_multiscale(src_ms: dict, dataset_paths: list[str]) -> dict:
    """Copy the source multiscale and prepend a unit channel axis."""
    axes = [{"name": "c", "type": "channel"}] + [dict(a) for a in src_ms["axes"]]
    datasets = []
    for ds in src_ms["datasets"]:
        cts = []
        for ct in ds["coordinateTransformations"]:
            ct = dict(ct)
            if ct["type"] == "scale":
                ct["scale"] = [1.0] + list(ct["scale"])
            elif ct["type"] == "translation":
                ct["translation"] = [0.0] + list(ct["translation"])
            cts.append(ct)
        datasets.append({"path": ds["path"], "coordinateTransformations": cts})
    if [d["path"] for d in datasets] != dataset_paths:
        raise ValueError("dataset paths changed while building metadata")
    return {"name": src_ms.get("name", "score"), "axes": axes, "datasets": datasets}


def package(source: Path, output: Path, vmin: float, vmax: float, cmap: str, name: str) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    if output.resolve() == source.resolve() or source.resolve() in output.resolve().parents:
        raise ValueError("output must not be inside the source zarr")
    if vmax <= vmin:
        raise ValueError("vmax must be greater than vmin")

    src_root = zarr.open_group(str(source), mode="r")
    src_ome = src_root.attrs.get("ome")
    if not src_ome or "multiscales" not in src_ome:
        raise ValueError(f"{source} has no ome.multiscales metadata")
    src_ms = src_ome["multiscales"][0]
    dataset_paths = [d["path"] for d in src_ms["datasets"]]
    if [a["name"] for a in src_ms["axes"]] != ["z", "y", "x"]:
        raise ValueError(f"expected 3D z,y,x axes, got {src_ms['axes']}")

    lut = colormap_lut(cmap)
    out_root = zarr.open_group(str(output), mode="w-", zarr_format=3)
    arrays = {}
    for path in dataset_paths:
        src = src_root[path]
        if src.dtype != np.float32 or src.ndim != 3:
            raise ValueError(f"{path}: expected 3D float32 array, got {src.dtype} {src.shape}")
        chunks = (3,) + tuple(src.chunks)
        shards = (3,) + tuple(src.shards) if src.shards else None
        arrays[path] = out_root.create_array(
            path,
            shape=(3,) + tuple(src.shape),
            dtype="uint8",
            chunks=chunks,
            shards=shards,
            fill_value=0,
            compressors=ZstdCodec(level=5),
        )

    for path in dataset_paths:
        package_level(src_root[path], arrays[path], lut, vmin, vmax)

    coarsest = src_root[dataset_paths[-1]]
    default_z, counts = pick_default_z(coarsest)
    ome = {
        "version": "0.5",
        "multiscales": [build_multiscale(src_ms, dataset_paths)],
        "omero": {
            "id": 1,
            "name": name,
            "version": "0.5",
            "channels": channel_entries(vmin, vmax),
            "rdefs": {"defaultT": 0, "defaultZ": default_z, "model": "color"},
        },
    }
    out_root.attrs["ome"] = ome
    out_root.attrs["segscorer"] = {
        "packaged_from": str(source),
        "colormap": cmap,
        "vmin": vmin,
        "vmax": vmax,
        "encoding": "uint8 RGB; channel 0 red, 1 green, 2 blue; NaN written as black",
        "default_z_index_coarsest_level": default_z,
        "source_segscorer": dict(src_root.attrs.get("segscorer", {})),
    }
    return {
        "output": str(output),
        "levels": dataset_paths,
        "shape_s0": list(arrays[dataset_paths[0]].shape),
        "vmin": vmin,
        "vmax": vmax,
        "colormap": cmap,
        "default_z": default_z,
        "finite_slices_coarsest": int(counts[default_z]),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("source", type=Path, help="score zarr directory, e.g. score_cortex/voxel_score.zarr (read only)")
    p.add_argument("output", type=Path, help="new OME-Zarr directory to create; must not exist")
    p.add_argument("--vmin", type=float, default=DEFAULT_VMIN, help="score mapped to the low end of the colormap")
    p.add_argument("--vmax", type=float, default=DEFAULT_VMAX, help="score mapped to the high end of the colormap")
    p.add_argument("--cmap", default=DEFAULT_CMAP, help="matplotlib colormap name")
    p.add_argument("--name", default=None, help="dataset name shown in Fileglancer (default: source folder name)")
    args = p.parse_args(argv)
    name = args.name or args.source.resolve().parent.name
    summary = package(args.source, args.output, args.vmin, args.vmax, args.cmap, name)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
