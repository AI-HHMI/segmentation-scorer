#!/usr/bin/env bash
# Score every segment of a volume with a SegScorer checkpoint: an LSF job array on L4s
# (scripts/score_volume.py, one shard of the 96^3 grid each), then a dependent CPU job that merges
# the shards and writes the per-voxel score zarr (scripts/score_to_zarr.py).
# Run from a login node:
#   scripts/score_submit.sh <ckpt> <miao config> <label group> <out dir> [nshards]
# e.g.
#   scripts/score_submit.sh .../epoch449.ckpt configs/data/lsd9nm_cortex_full.yaml \
#       /groups/karashchuk/karashchuklab/segmentation-datasets/lsd_9nm/Cortex.zarr/seg \
#       /groups/karashchuk/home/karashchukl/results/segscorer/lsd9nm_p034/score_cortex 32
set -e
cd "$(dirname "$0")/.." || exit 1
. ./setup_env_vars.sh

ckpt="$1"; cfg="$2"; labels="$3"; out="$4"; n="${5:-32}"
[ -f "$ckpt" ] || { echo "no such ckpt: $ckpt" >&2; exit 1; }
[ -f "$cfg" ] || { echo "no such config: $cfg" >&2; exit 1; }
[ -d "$labels" ] || { echo "no such label group: $labels" >&2; exit 1; }
pixi install --frozen
mkdir -p "$out/logs"
job="score-$(basename "$out")-$(date +d%dh%H%M)"
bsub -J "$job[1-$n]" -o "$out/logs/%I.out" -e "$out/logs/%I.err" \
    -n 8 -q gpu_l4 -R "span[hosts=1]" -gpu "num=1" -W 4:00 \
    /bin/bash -c "module load cuda/12.8; pixi run --frozen python scripts/score_volume.py \
        --ckpt '$ckpt' --config '$cfg' --shard \$((LSB_JOBINDEX-1)) --nshards $n --out '$out' --workers 7"
# merge + zarr once every shard is done (done(), not ended(): a failed shard must not yield a gappy zarr)
bsub -J "$job-zarr" -w "done($job)" -o "$out/logs/zarr.out" -e "$out/logs/zarr.err" \
    -n 32 -q local -R "span[hosts=1]" -W 8:00 \
    /bin/bash -c "pixi run --frozen python scripts/score_to_zarr.py '$out' --labels '$labels' --workers 32"
echo "$job: $n scoring shards -> $out, then $out/voxel_score.zarr"
