#!/usr/bin/env python
"""Build a metadata sidecar for the ExPID82-1 dense label group.

``labels/seg_231030_agg_240123_dense`` in the shared LICONN store has no OME-NGFF
``multiscales`` block (its ``zarr.json`` is ``{"attributes": {}}``), so
``miao.zarr_meta.read_ome_metadata`` refuses to open it. The store is not writable by us,
so instead of patching it in place we build a small zarr v3 group elsewhere that symlinks
the source arrays and supplies the missing metadata.

The sibling group ``labels/seg_231030_agg_240123`` sits at the same resolutions with
identical per-level shapes and dtypes, so its ``multiscales`` block describes the dense
arrays exactly. That equality is the whole justification for reusing it, so it is asserted
before anything is written.

No pixel data is copied and the source is never opened for writing.

    python scripts/make_expid82_sidecar.py [--force]
"""

import argparse
import json
from pathlib import Path

SRC = Path("/groups/miaai/miaai/lmd-v0.0.1/liconn_data/ExPID82-1.zarr")
DST = Path("/groups/karashchuk/karashchuklab/segmentation-datasets/ExPID82-1_dense.zarr")
DENSE = "seg_231030_agg_240123_dense"
SIBLING = "seg_231030_agg_240123"          # metadata donor
GROUP_JSON = {"zarr_format": 3, "node_type": "group", "attributes": {}}


def _array_meta(path: Path) -> tuple[list[int], str]:
    """(shape, dtype) straight from a zarr v3 array's ``zarr.json``."""
    meta = json.loads((path / "zarr.json").read_text())
    return meta["shape"], meta["data_type"]


def _link(link: Path, target: Path) -> None:
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(target)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true",
                    help="rewrite an existing sidecar instead of refusing")
    args = ap.parse_args()

    if DST.exists() and not args.force:
        raise SystemExit(f"{DST} already exists; pass --force to rewrite")

    donor = json.loads((SRC / "labels" / SIBLING / "zarr.json").read_text())
    multiscales = donor["attributes"]["ome"]["multiscales"][0]
    levels = [d["path"] for d in multiscales["datasets"]]

    # The donor metadata is only valid for the dense arrays if they line up exactly.
    for lvl in levels:
        dense_meta = _array_meta(SRC / "labels" / DENSE / lvl)
        donor_meta = _array_meta(SRC / "labels" / SIBLING / lvl)
        assert dense_meta == donor_meta, (
            f"level {lvl}: dense {dense_meta} != {SIBLING} {donor_meta}. The sibling's "
            "multiscales metadata does not describe the dense arrays -- refusing to write "
            "a sidecar that would mislabel resolutions."
        )
    print(f"verified {len(levels)} levels match {SIBLING}: {levels}")

    labels_dst = DST / "labels" / DENSE
    labels_dst.mkdir(parents=True, exist_ok=True)

    (DST / "zarr.json").write_text(json.dumps(GROUP_JSON, indent=2))
    (DST / "labels" / "zarr.json").write_text(json.dumps(GROUP_JSON, indent=2))
    _link(DST / "raw", SRC / "raw")        # already carries valid multiscales

    # Rename the donor multiscale so the sidecar is self-describing, keep everything else.
    dense_group = dict(GROUP_JSON)
    dense_group["attributes"] = {
        "ome": {"version": "0.5",
                "multiscales": [{**multiscales, "name": f"{DENSE} (metadata sidecar)"}]}
    }
    (labels_dst / "zarr.json").write_text(json.dumps(dense_group, indent=2))
    for lvl in levels:
        _link(labels_dst / lvl, SRC / "labels" / DENSE / lvl)

    print(f"wrote sidecar {DST}")

    # Self-check: the sidecar only exists to make this call succeed.
    from miao.zarr_meta import read_ome_metadata

    for key in ("raw", f"labels/{DENSE}"):
        meta = read_ome_metadata(DST, key, "zarr3", None)
        s0 = meta.scales[0]
        print(f"  {key}: axes={meta.axis_names} levels={len(meta.scales)} "
              f"s0 scale={s0.scale_factors} shape={s0.shape} dtype={s0.dtype}")
        assert meta.axis_names == ["z", "y", "x"], meta.axis_names
    assert read_ome_metadata(DST, f"labels/{DENSE}", "zarr3", None).scales[0].scale_factors \
        == [24.0, 18.0, 18.0]
    print("sidecar reads back OK")


if __name__ == "__main__":
    main()
