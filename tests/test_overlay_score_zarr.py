import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import zarr

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import overlay_score_zarr as ov  # noqa: E402
from package_score_zarr import colormap_lut  # noqa: E402

SCORE_SHAPE = (20, 30, 40)
OFFSET = 2  # raw voxels between the raw origin and the score origin, 9 nm voxels
VMIN, VMAX, ALPHA = -1.5, 1.5, 0.6


def make_inputs(tmp: Path, raw_shape=(24, 34, 44), raw_trans=0.0, seed=0):
    rng = np.random.default_rng(seed)
    score_path = tmp / "voxel_score.zarr"
    root = zarr.open_group(str(score_path), mode="w", zarr_format=3)
    s0 = rng.uniform(-2, 2, SCORE_SHAPE).astype(np.float32)
    s0[rng.random(SCORE_SHAPE) < 0.3] = np.nan
    s1 = rng.uniform(-2, 2, (10, 15, 20)).astype(np.float32)
    for name, data in (("s0", s0), ("s1", s1)):
        arr = root.create_array(
            name, shape=data.shape, dtype="float32", chunks=(8, 8, 8), shards=(16, 16, 16), fill_value=np.nan
        )
        arr[...] = data
    axes = [{"name": n, "type": "space", "unit": "nanometer"} for n in "zyx"]
    root.attrs["ome"] = {
        "version": "0.5",
        "multiscales": [
            {
                "name": "segment score",
                "axes": axes,
                "datasets": [
                    {"path": "s0", "coordinateTransformations": [
                        {"type": "scale", "scale": [9.0] * 3}, {"type": "translation", "translation": [18.0] * 3}]},
                    {"path": "s1", "coordinateTransformations": [
                        {"type": "scale", "scale": [18.0] * 3}, {"type": "translation", "translation": [18.0] * 3}]},
                ],
            }
        ],
    }
    root.attrs["segscorer"] = {"aggregation": "test"}

    raw_path = tmp / "crop.zarr" / "raw"
    raw_root = zarr.open_group(str(raw_path), mode="w", zarr_format=3)
    raw = rng.integers(0, 256, size=raw_shape).astype(np.uint16)
    arr = raw_root.create_array("s0", shape=raw_shape, dtype="uint16", chunks=(8, 8, 8))
    arr[...] = raw
    raw_root.attrs["ome"] = {
        "version": "0.5",
        "multiscales": [
            {
                "name": "raw",
                "axes": axes,
                "datasets": [
                    {"path": "s0", "coordinateTransformations": [
                        {"type": "scale", "scale": [9.0] * 3}, {"type": "translation", "translation": [raw_trans] * 3}]}
                ],
            }
        ],
    }
    return score_path, raw_path, s0, raw


def run(score_path, raw_path, out, workers=1, alpha=ALPHA):
    return ov.overlay(
        score_path, raw_path, out, vmin=VMIN, vmax=VMAX, cmap="RdYlGn", raw_lo=0.0, raw_hi=255.0,
        alpha=alpha, name="test", workers=workers,
    )


def expected_rgb(score, raw_region, alpha=ALPHA):
    """Independent reference: LUT colour of each score, blended over raw grey where finite."""
    lut = colormap_lut("RdYlGn").astype(np.float32)
    finite = np.isfinite(score)
    idx = np.clip(np.rint((np.nan_to_num(score) - VMIN) / (VMAX - VMIN) * 255), 0, 255).astype(int)
    colour = np.moveaxis(lut[idx], -1, 0)
    grey = np.clip(raw_region.astype(np.float32) / 255.0, 0.0, 1.0) * 255.0
    mixed = np.where(finite[None], (1 - alpha) * grey[None] + alpha * colour, grey[None])
    return np.clip(np.rint(mixed), 0, 255).astype(np.uint8)


def tree_digest(path: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(q for q in path.rglob("*") if q.is_file()):
        h.update(str(p.relative_to(path)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def test_blend_matches_reference_and_offset(tmp_path):
    score_path, raw_path, s0, raw = make_inputs(tmp_path)
    out = tmp_path / "overlay.zarr"
    run(score_path, raw_path, out)
    got = np.asarray(zarr.open_array(str(out / "s0"), mode="r"))
    region = raw[OFFSET:OFFSET + 20, OFFSET:OFFSET + 30, OFFSET:OFFSET + 40]
    exp = expected_rgb(s0, region)
    assert got.shape == (3,) + SCORE_SHAPE and got.dtype == np.uint8
    assert np.abs(got.astype(int) - exp.astype(int)).max() <= 1


def test_unscored_voxels_are_raw_grey(tmp_path):
    score_path, raw_path, s0, raw = make_inputs(tmp_path)
    out = tmp_path / "overlay.zarr"
    run(score_path, raw_path, out)
    got = np.asarray(zarr.open_array(str(out / "s0"), mode="r")).astype(int)
    nan = ~np.isfinite(s0)
    assert np.array_equal(got[0][nan], got[1][nan])
    assert np.array_equal(got[1][nan], got[2][nan])
    grey = raw[OFFSET:OFFSET + 20, OFFSET:OFFSET + 30, OFFSET:OFFSET + 40].astype(int)
    assert np.abs(got[0][nan] - grey[nan]).max() <= 1


def test_raw_shorter_than_score_pads_zero(tmp_path):
    score_path, raw_path, s0, raw = make_inputs(tmp_path, raw_shape=(21, 34, 44))
    out = tmp_path / "overlay.zarr"
    summary = run(score_path, raw_path, out)
    padded = np.zeros((24, 34, 44), dtype=np.uint16)
    padded[:21] = raw
    exp = expected_rgb(s0, padded[OFFSET:OFFSET + 20, OFFSET:OFFSET + 30, OFFSET:OFFSET + 40])
    got = np.asarray(zarr.open_array(str(out / "s0"), mode="r"))
    assert np.abs(got.astype(int) - exp.astype(int)).max() <= 1
    assert summary["raw_pad_zyx"] == [1, 0, 0]


def test_raw_offset_is_read_from_translation(tmp_path):
    score_path, raw_path, s0, raw = make_inputs(tmp_path, raw_trans=0.0)
    out = tmp_path / "overlay.zarr"
    summary = run(score_path, raw_path, out)
    assert summary["offset_zyx"] == [2, 2, 2]
    assert summary["raw_level"] == "s0"


def test_misaligned_raw_rejected(tmp_path):
    score_path, raw_path, _, _ = make_inputs(tmp_path, raw_trans=5.0)
    with pytest.raises(ValueError, match="not on the score grid"):
        run(score_path, raw_path, tmp_path / "overlay.zarr")


def test_pyramid_is_mean_of_level0(tmp_path):
    score_path, raw_path, _, _ = make_inputs(tmp_path)
    out = tmp_path / "overlay.zarr"
    run(score_path, raw_path, out)
    l0 = np.asarray(zarr.open_array(str(out / "s0"), mode="r")).astype(np.float32)
    l1 = np.asarray(zarr.open_array(str(out / "s1"), mode="r")).astype(np.float32)
    assert l1.shape == (3, 10, 15, 20)
    mean = l0.reshape(3, 10, 2, 15, 2, 20, 2).mean(axis=(2, 4, 6))
    assert np.abs(np.rint(mean) - l1).max() <= 1


def test_metadata_has_channels_and_grid(tmp_path):
    score_path, raw_path, _, _ = make_inputs(tmp_path)
    out = tmp_path / "overlay.zarr"
    run(score_path, raw_path, out)
    root = zarr.open_group(str(out), mode="r")
    ome = dict(root.attrs)["ome"]
    ms = ome["multiscales"][0]
    assert [a["name"] for a in ms["axes"]] == ["c", "z", "y", "x"]
    ds0 = ms["datasets"][0]["coordinateTransformations"]
    assert [t["scale"] for t in ds0 if t["type"] == "scale"] == [[1.0, 9.0, 9.0, 9.0]]
    assert [t["translation"] for t in ds0 if t["type"] == "translation"] == [[0.0, 18.0, 18.0, 18.0]]
    chans = ome["omero"]["channels"]
    assert [c["color"] for c in chans] == ["FF0000", "00FF00", "0000FF"]
    assert all(c["window"]["start"] == 0 and c["window"]["end"] == 255 for c in chans)
    assert 0 <= ome["omero"]["rdefs"]["defaultZ"] < 20
    assert root.attrs["segscorer_overlay"]["alpha"] == ALPHA


def test_inputs_unchanged(tmp_path):
    score_path, raw_path, _, _ = make_inputs(tmp_path)
    before = (tree_digest(score_path), tree_digest(raw_path.parent))
    run(score_path, raw_path, tmp_path / "overlay.zarr")
    assert (tree_digest(score_path), tree_digest(raw_path.parent)) == before


def test_refuses_existing_output_and_output_inside_input(tmp_path):
    score_path, raw_path, _, _ = make_inputs(tmp_path)
    out = tmp_path / "overlay.zarr"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError):
        run(score_path, raw_path, out)
    with pytest.raises(ValueError):
        run(score_path, raw_path, score_path / "inside")


def test_parallel_matches_serial(tmp_path):
    score_path, raw_path, _, _ = make_inputs(tmp_path)
    a, b = tmp_path / "serial.zarr", tmp_path / "parallel.zarr"
    run(score_path, raw_path, a, workers=1)
    run(score_path, raw_path, b, workers=2)
    for lvl in ("s0", "s1"):
        x = np.asarray(zarr.open_array(str(a / lvl), mode="r"))
        y = np.asarray(zarr.open_array(str(b / lvl), mode="r"))
        assert np.array_equal(x, y)


def test_cli_writes_summary(tmp_path, capsys):
    score_path, raw_path, _, _ = make_inputs(tmp_path)
    out = tmp_path / "overlay.zarr"
    rc = ov.main([str(score_path), str(raw_path), str(out), "--workers", "1", "--vmin", str(VMIN), "--vmax", str(VMAX)])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["levels"] == ["s0", "s1"]
    assert summary["default_z"] >= 0
