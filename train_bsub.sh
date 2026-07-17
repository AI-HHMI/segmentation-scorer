#!/usr/bin/env sh
# Submit 4x H100 / 48h DDP training on the LSF cluster.
# GPU count is controlled solely by the `-gpu "num=N"` line below; `--devices -1`
# tells Lightning to use all GPUs LSF exposes to the job.

cd "$(dirname "$0")" || exit 1
source setup_env_vars.sh

d=$(date +d%dh%H%M)
mkdir -p ~/logs/segscorer

bsub -J segscorer-$d -e ~/logs/segscorer/segscorer-$d.err -o ~/logs/segscorer/segscorer-$d.out \
    -n 12 -q gpu_h100 -R "span[hosts=1]" -gpu "num=1:aff=yes" -W 24:00 \
    /bin/bash -c 'module load cuda/12.8; pixi run train --devices -1'
