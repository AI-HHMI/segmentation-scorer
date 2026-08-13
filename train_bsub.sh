#!/usr/bin/env sh
# Submit 4x H100 / 48h DDP training on the LSF cluster.
# GPU count is controlled solely by the `-gpu "num=N"` line below; `--devices -1`
# tells Lightning to use all GPUs LSF exposes to the job.

#
# Usage: ./train_bsub.sh [config]     (default: configs/train.yaml)
#   ./train_bsub.sh configs/train_expid82_p034.yaml

cd "$(dirname "$0")" || exit 1
source setup_env_vars.sh

cfg="${1:-configs/train.yaml}"
[ -f "$cfg" ] || { echo "no such config: $cfg" >&2; exit 1; }

# job/log name carries the config so concurrent runs stay distinguishable
name=$(basename "$cfg" .yaml)
d=$(date +d%dh%H%M)
job="segscorer-$name-$d"
mkdir -p ~/logs/segscorer

bsub -J "$job" -e ~/logs/segscorer/$job.err -o ~/logs/segscorer/$job.out \
    -n 12 -q gpu_h100 -R "span[hosts=1]" -gpu "num=1:aff=yes" -W 24:00 \
    /bin/bash -c "module load cuda/12.8; pixi run python scripts/train.py --config '$cfg' --devices -1"
