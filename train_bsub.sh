#!/usr/bin/env sh
# Submit a 1-GPU / 24h training job on the LSF cluster (default queue gpu_h100).
# GPU count is controlled solely by the `-gpu "num=N"` line below; `--devices -1`
# tells Lightning to use all GPUs LSF exposes to the job.

#
# Usage: ./train_bsub.sh [config]     (default: configs/train.yaml)
#   ./train_bsub.sh configs/train_expid82_p034.yaml
#   QUEUE=gpu_l4 NCPU=8 ./train_bsub.sh configs/train_expid82_p094.yaml

cd "$(dirname "$0")" || exit 1
source setup_env_vars.sh

cfg="${1:-configs/train.yaml}"
queue="${QUEUE:-gpu_h100}"
ncpu="${NCPU:-12}"
[ -f "$cfg" ] || { echo "no such config: $cfg" >&2; exit 1; }

# Materialize the env HERE, at submit time, so any install problem surfaces now
# instead of after hours in the queue. --frozen installs exactly what pixi.lock
# says and never solves.
#
# NOTE: not --locked. pixi 0.70.1 compares the manifest's muvit git URL against a
# normalized form ('ssh://github.com/ai-hhmi/mia-muvit' vs the manifest's
# 'ssh://git@github.com/AI-HHMI/mia-muvit.git') and always reports the lock stale,
# even straight after `pixi lock`. The lock itself stores the correct full URL, so
# --frozen is both correct and the only option that passes.
echo "installing env from pixi.lock ..."
pixi install --frozen || {
    echo "pixi install --frozen failed -- env not usable, not submitting." >&2
    exit 1
}

# job/log name carries the config so concurrent runs stay distinguishable
name=$(basename "$cfg" .yaml)
d=$(date +d%dh%H%M)
job="segscorer-$name-${queue#gpu_}-$d"
mkdir -p ~/logs/segscorer

# --frozen: use pixi.lock exactly as-is on the compute node -- never solve, never
# touch the lock. The env is already installed by the step above.
bsub -J "$job" -e ~/logs/segscorer/$job.err -o ~/logs/segscorer/$job.out \
    -n "$ncpu" -q "$queue" -R "span[hosts=1]" -gpu "num=1:aff=yes" -W 24:00 \
    /bin/bash -c "module load cuda/12.8; pixi run --frozen python scripts/train.py --config '$cfg' --devices -1"
