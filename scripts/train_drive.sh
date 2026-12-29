#!/usr/bin/env bash
# Uniform self-play on one map pool. Set SMOKE=1 for short CPU runs with offline W&B.
set -euo pipefail
cd "$(dirname "$0")/.."

export MAP_DIR="${MAP_DIR:-/data/prdrive/binaries/training_80000}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
HARD_FRACTION="${HARD_FRACTION:-0}"
steps=${STEPS:-2000000000}
seeds=${SEEDS:-"11 3 42"}
extra=()
if [[ ${SMOKE:-0} == 1 ]]; then
    export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 WANDB_MODE=offline
    seeds=11
    steps=65536
    extra=(--train.device cpu --vec.num-workers 1 --vec.num-envs 1 --vec.batch-size 1
           --env.num-agents 128 --train.batch-size 4096 --train.minibatch-size 1024
           --train.max-minibatch-size 1024 --env.resample-frequency 110)
fi
MAP_DIR=$(realpath -e "$MAP_DIR")
root=${OUT:-$(mktemp -d /data/prdrive/experiments/drive-XXXXXX)}
mkdir -p "$root"
root=$(realpath "$root")
.venv/bin/python scripts/audit_drive.py "$root"
hard_cars=
if [[ "$MAP_DIR" == /data/prdrive/binaries/training_80000 ]]; then
    n=$(.venv/bin/python -c 'import json,sys;print(json.load(open(sys.argv[1]))["num_maps"])' "$root/exclusions.json")
    hard_cars=/data/prdrive/hard_case/fail_cars_$n.npz
    [[ -f $hard_cars ]] || { echo "no $hard_cars, hard cars not tracked"; hard_cars=; }
fi
.venv/bin/python scripts/drive_goal_filter.py "$root/exclusions.json" "$hard_cars" "$root" "$HARD_FRACTION"
exclusions="$root/goal_exclusions.json" targets="$root/goal_targets.npz"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_DIR="$root"
maps=$(.venv/bin/python -c 'import json,sys;print(json.load(open(sys.argv[1]))["num_maps"])' "$exclusions")
echo "Drive maps=$maps output=$root"
if [[ ${PREPARE_ONLY:-0} == 1 ]]; then exit 0; fi
for seed in $seeds; do
    run="$root/s$seed"
    mkdir "$run"
    echo "$run"
    .venv/bin/puffer train puffer_drive \
        --env.map-dir "$MAP_DIR" --env.num-maps "$maps" \
        --env.exclusions-path "$exclusions" --env.fail-cars-path "$targets" \
        --env.hard-fraction "$HARD_FRACTION" --env.hard-metrics-only True \
        --env.map-sampling-strategy uniform \
        --train.seed "$seed" --vec.seed "$seed" --train.total-timesteps "$steps" \
        --train.data-dir "$run" --eval.self-play-eval False --eval.human-replay-eval False \
        --wandb --wandb-project drive-ablation --wandb-group "maps$maps" \
        --tag "maps${maps}_s$seed" "${extra[@]}" >"$run/train.log" 2>&1
done
