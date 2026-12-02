"""Tests for scripts/package_score_zarr.py.

Each test builds a small synthetic score zarr laid out like score_to_zarr.py
output (zarr v3, float32, NaN fill, sharded, ome.multiscales with z,y,x axes)
and checks the packaged copy. The source must never change.
"""

import hashlib
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pytest
import zarr
from zarr.codecs import ZstdCodec

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import package_score_zarr as pkg  # noqa: E402

SHAPE_S0 = (40, 70, 90)
SHAPE_S1 = (20, 35, 45)


def make_source(root: Path, seed: int = 0) -> tuple[Path, np.ndarray]:
    """Create a score zarr with two levels; returns its path and the s0 data."""
    src = root / "voxel_score.zarr"
    group = zarr.open_group(str(src), mode="w", zarr_format=3)
    rng = np.random.default_rng(seed)
    data0 = rng.normal(0.0, 1.0, SHAPE_S0).astype(np.float32)
    data0[:5] = np.nan  # empty leading slices
    data0[:, :10, :10] = np.nan  # unscored corner
    data0[20, 30, 30] = np.inf  # out-of-range sentinel must become black
    data1 = rng.normal(0.0, 1.0, SHAPE_S1).astype(np.float32)
    data1[:, :5, :5] = np.nan
    for path, data, shards, chunks in (
        ("s0", data0, (32, 64, 64), (16, 16, 16)),
        ("s1", data1, (16, 32, 32), (8, 8, 8)),
    ):
        arr = group.create_array(
            path,
            shape=data.shape,
            dtype="float32",
            chunks=chunks,
            shards=shards,
            fill_value=np.nan,
            compressors=ZstdCodec(level=5),
        )
        arr[:] = data
    scale = lambda f: [9.0 * f, 9.0 * f, 9.0 * f]  # noqa: E731
    axes = [{"name": n, "type": "space", "unit": "nanometer"} for n in ("z", "y", "x")]
    group.attrs["ome"] = {
        "version": "0.5",
        "multiscales": [
            {
                "name": "segment score",
                "axes": axes,
                "datasets": [
                    {
                        "path": "s0",
                        "coordinateTransformations": [
                            {"type": "scale", "scale": scale(1)},
                            {"type": "translation", "translation": [324.0, 324.0, 324.0]},
                        ],
                    },
                    {
                        "path": "s1",
                        "coordinateTransformations": [
                            {"type": "scale", "scale": scale(2)},
                            {"type": "translation", "translation": [324.0, 324.0, 324.0]},
                        ],
                    },
                ],
            }
        ],
    }
    group.attrs["segscorer"] = {"aggregation": "wmean_n2000", "n_segments": 3}
    return src, data0


def tree_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for f in sorted(p for p in path.rglob("*") if p.is_file()):
        digest.update(str(f.relative_to(path)).encode())
        digest.update(f.read_bytes())
    return digest.hexdigest()


def test_lut_matches_colormap():
    lut = pkg.colormap_lut("RdYlGn")
    assert lut.shape == (256, 3) and lut.dtype == np.uint8
    cmap = matplotlib.colormaps["RdYlGn"]
    expected0 = np.rint(np.asarray(cmap(0.0))[:3] * 255).astype(np.uint8)
    expected1 = np.rint(np.asarray(cmap(1.0))[:3] * 255).astype(np.uint8)
    assert np.array_equal(lut[0], expected0)
    assert np.array_equal(lut[-1], expected1)
    assert lut[0, 0] > lut[0, 1]  # low scores are red
    assert lut[-1, 1] > lut[-1, 0]  # high scores are green


def test_score_to_rgb_range_clip_and_nan_black():
    lut = pkg.colormap_lut("RdYlGn")
    scores = np.array([-1.5, 1.5, -9.0, 9.0, 0.0, np.nan, np.inf, -np.inf], dtype=np.float32)
    rgb = pkg.score_to_rgb(scores, lut, -1.5, 1.5)
    assert rgb.shape == (3, 8) and rgb.dtype == np.uint8
    assert np.array_equal(rgb[:, 0], lut[0])
    assert np.array_equal(rgb[:, 1], lut[255])
    assert np.array_equal(rgb[:, 2], lut[0])  # clipped low
    assert np.array_equal(rgb[:, 3], lut[255])  # clipped high
    mid = int(np.rint((0.0 + 1.5) / 3.0 * 255))
    assert np.array_equal(rgb[:, 4], lut[mid])
    assert np.all(rgb[:, 5:] == 0)  # NaN, inf and -inf are black


def test_package_leaves_source_unchanged_and_maps_values(tmp_path):
    src, data0 = make_source(tmp_path)
    before = tree_hash(src)
    out = tmp_path / "packaged" / "score_rgb.zarr"
    summary = pkg.package(src, out, -1.5, 1.5, "RdYlGn", "lsd_test")
    assert tree_hash(src) == before
    assert summary["levels"] == ["s0", "s1"]
    assert summary["shape_s0"] == [3, *SHAPE_S0]

    lut = pkg.colormap_lut("RdYlGn")
    out_root = zarr.open_group(str(out), mode="r")
    got = np.asarray(out_root["s0"][:])
    assert got.dtype == np.uint8 and got.shape == (3, *SHAPE_S0)
    assert np.array_equal(got, pkg.score_to_rgb(data0, lut, -1.5, 1.5))
    nan_mask = np.isnan(data0) | np.isinf(data0)
    assert np.all(got[:, nan_mask] == 0)
    assert out_root["s0"].shards == (3, 32, 64, 64)
    assert out_root["s0"].chunks == (3, 16, 16, 16)


def test_package_metadata_has_channel_axis_and_omero_colours(tmp_path):
    src, _ = make_source(tmp_path)
    out = tmp_path / "score_rgb.zarr"
    pkg.package(src, out, -1.5, 1.5, "RdYlGn", "lsd_test")
    ome = zarr.open_group(str(out), mode="r").attrs["ome"]

    ms = ome["multiscales"][0]
    assert [a["name"] for a in ms["axes"]] == ["c", "z", "y", "x"]
    assert ms["axes"][0]["type"] == "channel"
    ds = ms["datasets"][1]
    assert ds["path"] == "s1"
    scale = next(t["scale"] for t in ds["coordinateTransformations"] if t["type"] == "scale")
    trans = next(t["translation"] for t in ds["coordinateTransformations"] if t["type"] == "translation")
    assert scale == [1.0, 18.0, 18.0, 18.0]
    assert trans == [0.0, 324.0, 324.0, 324.0]

    channels = ome["omero"]["channels"]
    assert [c["color"] for c in channels] == ["FF0000", "00FF00", "0000FF"]
    assert all(c["window"]["start"] == 0 and c["window"]["end"] == 255 for c in channels)
    assert all(c["active"] for c in channels)
    rdefs = ome["omero"]["rdefs"]
    assert 0 <= rdefs["defaultZ"] < SHAPE_S1[0]


def test_default_z_is_slice_with_most_finite_voxels(tmp_path):
    src, _ = make_source(tmp_path)
    s1 = zarr.open_group(str(src), mode="r")["s1"]
    best, counts = pkg.pick_default_z(s1)
    assert counts[best] == counts.max()
    assert len(counts) == SHAPE_S1[0]


def test_refuses_existing_output(tmp_path):
    src, _ = make_source(tmp_path)
    out = tmp_path / "exists"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError):
        pkg.package(src, out, -1.5, 1.5, "RdYlGn", "x")


def test_accepts_empty_existing_output_dir(tmp_path):
    src, _ = make_source(tmp_path)
    out = tmp_path / "empty_dir"
    out.mkdir()
    pkg.package(src, out, -1.5, 1.5, "RdYlGn", "x")
    assert (out / "zarr.json").exists()


def test_refuses_output_inside_source(tmp_path):
    src, _ = make_source(tmp_path)
    with pytest.raises(ValueError):
        pkg.package(src, src / "packaged", -1.5, 1.5, "RdYlGn", "x")


def test_cli_writes_summary(tmp_path, capsys):
    src, _ = make_source(tmp_path)
    out = tmp_path / "cli" / "score_rgb.zarr"
    assert pkg.main([str(src), str(out), "--cmap", "viridis", "--name", "cli_test"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["colormap"] == "viridis"
    assert summary["output"] == str(out)
    ome = zarr.open_group(str(out), mode="r").attrs["ome"]
    assert ome["omero"]["name"] == "cli_test"
