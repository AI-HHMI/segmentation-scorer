"""Write a Fileglancer OME-Zarr that blends the score colour over the raw EM.

Each voxel is the raw grey level, mixed with the score colour (RdYlGn by default)
where the score is finite. Voxels without a score show raw grey only. The output
has three uint8 channels (red, green, blue) on the score's multiscale grid, so
Fileglancer draws it in colour with no custom server. Inputs are read only.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import sys
from pathlib import Path

import numpy as np
import zarr
from zarr.codecs import ZstdCodec

sys.path.insert(0, str(Path(__file__).resolve().parent))
from package_score_zarr import (  # noqa: E402
    CHANNEL_COLOURS,
    DEFAULT_CMAP,
    DEFAULT_VMAX,
    DEFAULT_VMIN,
    SLAB_Z,
    build_multiscale,
    colormap_lut,
    pick_default_z,
    score_to_rgb,
)

DEFAULT_ALPHA = 0.6
DEFAULT_RAW_LO = 0.0
DEFAULT_RAW_HI = 255.0
DEFAULT_WORKERS = 8
OVERLAY_LABELS = ("overlay red", "overlay green", "overlay blue")


def dataset_transform(ds: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (scale, translation) in nm for one multiscale dataset."""
    scale, trans = np.ones(3), np.zeros(3)
    for ct in ds.get("coordinateTransformations", []):
        if ct["type"] == "scale":
            scale = np.asarray(ct["scale"], dtype=float)
        elif ct["type"] == "translation":
            trans = np.asarray(ct["translation"], dtype=float)
    return scale, trans


def group_multiscale(group: zarr.Group) -> dict:
    attrs = dict(group.attrs)
    multiscales = (attrs.get("ome") or {}).get("multiscales") or attrs.get("multiscales")
    if not multiscales:
        raise ValueError("raw group has no multiscales metadata")
    return multiscales[0]


def align_raw(score_ms: dict, raw_ms: dict) -> tuple[str, np.ndarray]:
    """Return the raw level with the score's voxel size and the raw voxel offset of the score origin."""
    s_scale, s_trans = dataset_transform(score_ms["datasets"][0])
    for ds in raw_ms["datasets"]:
        r_scale, r_trans = dataset_transform(ds)
        if not np.allclose(r_scale, s_scale):
            continue
        off = (s_trans - r_trans) / r_scale
        if not np.allclose(off, np.round(off)) or (off < 0).any():
            raise ValueError(f"raw level {ds['path']} is not on the score grid: offset {off.tolist()}")
        return ds["path"], np.round(off).astype(int)
    raise ValueError(f"no raw level has the score voxel size {s_scale.tolist()}")


def read_padded(arr, start, stop, dtype) -> np.ndarray:
    """Read arr[start:stop] per axis, zero-filled where the request runs past the array end."""
    out = np.zeros([b - a for a, b in zip(start, stop)], dtype=dtype)
    take = [min(b, n) - a for a, b, n in zip(start, stop, arr.shape)]
    if min(take) > 0:
        src = tuple(slice(a, a + t) for a, t in zip(start, take))
        dst = tuple(slice(0, t) for t in take)
        out[dst] = np.asarray(arr[src])
    return out


def iter_boxes(shape, step):
    """Yield (z0, z1, y0, y1, x0, x1) boxes that tile shape in steps aligned to the shard grid."""
    for z0 in range(0, shape[0], step[0]):
        for y0 in range(0, shape[1], step[1]):
            for x0 in range(0, shape[2], step[2]):
                yield (
                    z0, min(z0 + step[0], shape[0]),
                    y0, min(y0 + step[1], shape[1]),
                    x0, min(x0 + step[2], shape[2]),
                )


def _fuse_box(job: dict) -> None:
    """Write the RGB overlay for one score block (runs in a worker process)."""
    score = zarr.open_array(job["score"], mode="r")
    raw = zarr.open_array(job["raw"], mode="r")
    out = zarr.open_array(job["out"], mode="r+")
    z0, z1, y0, y1, x0, x1 = job["box"]
    oz, oy, ox = job["offset"]
    s = np.asarray(score[z0:z1, y0:y1, x0:x1], dtype=np.float32)
    g = read_padded(raw, (z0 + oz, y0 + oy, x0 + ox), (z1 + oz, y1 + oy, x1 + ox), np.float32)
    lut, a = job["lut"], job["alpha"]
    lo, hi = job["raw_lo"], job["raw_hi"]
    rgb = np.empty((3,) + s.shape, dtype=np.uint8)
    for k in range(0, s.shape[0], SLAB_Z):
        sl = slice(k, k + SLAB_Z)
        grey = np.clip((g[sl] - lo) / (hi - lo), 0.0, 1.0) * 255.0
        colour = score_to_rgb(s[sl], lut, job["vmin"], job["vmax"]).astype(np.float32)
        scored = np.isfinite(s[sl])[None]
        mixed = np.where(scored, (1.0 - a) * grey[None] + a * colour, grey[None])
        rgb[:, sl] = np.clip(np.rint(mixed), 0, 255).astype(np.uint8)
    out[:, z0:z1, y0:y1, x0:x1] = rgb


def _downsample_box(job: dict) -> None:
    """Average 2x2x2 voxels of the previous overlay level into one block of the next level."""
    src = zarr.open_array(job["src"], mode="r")
    dst = zarr.open_array(job["dst"], mode="r+")
    z0, z1, y0, y1, x0, x1 = job["box"]
    n = (z1 - z0, y1 - y0, x1 - x0)
    start = (0, 2 * z0, 2 * y0, 2 * x0)
    stop = (3, 2 * z1, 2 * y1, 2 * x1)
    sub = read_padded(src, start, stop, np.uint8)
    valid = [min(b, s) - a for a, b, s in zip(start[1:], stop[1:], src.shape[1:])]
    counts = [np.clip(v - 2 * np.arange(m), 0, 2) for v, m in zip(valid, n)]
    div = counts[0][:, None, None] * counts[1][None, :, None] * counts[2][None, None, :]
    sums = sub.reshape(3, n[0], 2, n[1], 2, n[2], 2).sum(axis=(2, 4, 6), dtype=np.float32)
    dst[:, z0:z1, y0:y1, x0:x1] = np.clip(np.rint(sums / div), 0, 255).astype(np.uint8)


def run_jobs(fn, jobs: list[dict], workers: int) -> None:
    if workers <= 1:
        for job in jobs:
            fn(job)
        return
    with futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(fn, jobs):
            pass


def overlay(
    score: Path,
    raw: Path,
    output: Path,
    *,
    vmin: float,
    vmax: float,
    cmap: str,
    raw_lo: float,
    raw_hi: float,
    alpha: float,
    name: str,
    workers: int,
) -> dict:
    score, raw, output = Path(score), Path(raw), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    for src in (score, raw):
        if output.resolve() == src.resolve() or src.resolve() in output.resolve().parents:
            raise ValueError(f"output must not be inside an input: {src}")
    if vmax <= vmin:
        raise ValueError("vmax must be greater than vmin")
    if raw_hi <= raw_lo:
        raise ValueError("raw_hi must be greater than raw_lo")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")

    score_root = zarr.open_group(str(score), mode="r")
    score_ome = score_root.attrs.get("ome")
    if not score_ome or "multiscales" not in score_ome:
        raise ValueError(f"{score} has no ome.multiscales metadata")
    score_ms = score_ome["multiscales"][0]
    paths = [d["path"] for d in score_ms["datasets"]]
    if [a["name"] for a in score_ms["axes"]] != ["z", "y", "x"]:
        raise ValueError(f"expected 3D z,y,x axes, got {score_ms['axes']}")
    s0 = score_root[paths[0]]
    if s0.dtype != np.float32 or s0.ndim != 3:
        raise ValueError(f"expected 3D float32 score level, got {s0.dtype} {s0.shape}")

    raw_root = zarr.open_group(str(raw), mode="r")
    raw_level, offset = align_raw(score_ms, group_multiscale(raw_root))
    raw_arr = raw_root[raw_level]
    if raw_arr.ndim != 3:
        raise ValueError(f"expected 3D raw level, got {raw_arr.shape}")
    pad = [max(0, int(n + o - r)) for n, o, r in zip(s0.shape, offset, raw_arr.shape)]

    shapes = [tuple(s0.shape)]
    for _ in paths[1:]:
        shapes.append(tuple(-(-n // 2) for n in shapes[-1]))

    out_root = zarr.open_group(str(output), mode="w-", zarr_format=3)
    for path, shape in zip(paths, shapes):
        src_arr = score_root[path]
        shards = (3,) + tuple(src_arr.shards) if src_arr.shards else None
        out_root.create_array(
            path,
            shape=(3,) + shape,
            dtype="uint8",
            chunks=(3,) + tuple(src_arr.chunks),
            shards=shards,
            fill_value=0,
            compressors=ZstdCodec(level=5),
        )

    lut = colormap_lut(cmap)
    common = {"lut": lut, "vmin": vmin, "vmax": vmax, "raw_lo": raw_lo, "raw_hi": raw_hi, "alpha": alpha}
    s0_shards = tuple(s0.shards or s0.chunks)
    jobs0 = [
        dict(
            common,
            score=str(score / paths[0]),
            raw=str(raw / raw_level),
            out=str(output / paths[0]),
            box=box,
            offset=[int(o) for o in offset],
        )
        for box in iter_boxes(shapes[0], s0_shards)
    ]
    run_jobs(_fuse_box, jobs0, workers)
    for k in range(1, len(paths)):
        dst_shards = tuple(score_root[paths[k]].shards or score_root[paths[k]].chunks)
        jobs = [
            {"src": str(output / paths[k - 1]), "dst": str(output / paths[k]), "box": box}
            for box in iter_boxes(shapes[k], dst_shards)
        ]
        run_jobs(_downsample_box, jobs, workers)

    default_z, _ = pick_default_z(score_root[paths[-1]])
    channels = [
        {
            "label": label,
            "color": colour,
            "active": True,
            "coefficient": 1,
            "family": "linear",
            "inverted": False,
            "window": {"start": 0, "end": 255, "min": 0, "max": 255},
        }
        for label, colour in zip(OVERLAY_LABELS, CHANNEL_COLOURS)
    ]
    out_root.attrs["ome"] = {
        "version": "0.5",
        "multiscales": [build_multiscale(score_ms, paths)],
        "omero": {
            "id": 1,
            "name": name,
            "version": "0.5",
            "channels": channels,
            "rdefs": {"defaultT": 0, "defaultZ": default_z, "model": "color"},
        },
    }
    out_root.attrs["segscorer_overlay"] = {
        "score_source": str(score),
        "raw_source": str(raw),
        "raw_level": raw_level,
        "offset_voxels_zyx": offset.tolist(),
        "raw_pad_voxels_zyx": pad,
        "raw_window": [raw_lo, raw_hi],
        "alpha": alpha,
        "colormap": cmap,
        "vmin": vmin,
        "vmax": vmax,
        "encoding": "uint8 RGB; channel 0 red, 1 green, 2 blue; unscored voxels are raw grey",
        "default_z_index_coarsest_level": default_z,
        "source_segscorer": dict(score_root.attrs.get("segscorer", {})),
    }
    return {
        "output": str(output),
        "levels": paths,
        "shapes": [list(s) for s in shapes],
        "raw_level": raw_level,
        "offset_zyx": offset.tolist(),
        "raw_pad_zyx": pad,
        "raw_window": [raw_lo, raw_hi],
        "alpha": alpha,
        "colormap": cmap,
        "vmin": vmin,
        "vmax": vmax,
        "default_z": default_z,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("score", type=Path, help="score zarr directory (read only), e.g. score_cortex/voxel_score.zarr")
    p.add_argument("raw", type=Path, help="raw OME-Zarr group (read only), e.g. crop-002_sub.zarr/raw")
    p.add_argument("output", type=Path, help="new OME-Zarr directory to create; must not exist")
    p.add_argument("--raw-lo", type=float, default=DEFAULT_RAW_LO, help="raw value shown as black")
    p.add_argument("--raw-hi", type=float, default=DEFAULT_RAW_HI, help="raw value shown as white")
    p.add_argument(
        "--alpha", type=float, default=DEFAULT_ALPHA,
        help="weight of the score colour on scored voxels; 0 keeps raw grey only",
    )
    p.add_argument("--vmin", type=float, default=DEFAULT_VMIN, help="score mapped to the low end of the colormap")
    p.add_argument("--vmax", type=float, default=DEFAULT_VMAX, help="score mapped to the high end of the colormap")
    p.add_argument("--cmap", default=DEFAULT_CMAP, help="matplotlib colormap name")
    p.add_argument("--name", default=None, help="dataset name shown in Fileglancer (default: score folder name)")
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="parallel worker processes")
    args = p.parse_args(argv)
    name = args.name or args.score.resolve().parent.name
    summary = overlay(
        args.score,
        args.raw,
        args.output,
        vmin=args.vmin,
        vmax=args.vmax,
        cmap=args.cmap,
        raw_lo=args.raw_lo,
        raw_hi=args.raw_hi,
        alpha=args.alpha,
        name=name,
        workers=args.workers,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
