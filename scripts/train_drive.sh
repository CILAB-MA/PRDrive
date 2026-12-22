#!/usr/bin/env bash
# Matched 2x2 design. Set SMOKE=1 for short CPU runs with offline W&B.
set -euo pipefail
cd "$(dirname "$0")/.."

export MAP_DIR="${MAP_DIR:-/data/prdrive/binaries/training_80000}"
export DRIVE_SIL_METRICS="${DRIVE_SIL_METRICS:-1}"
export PUFFER_UPLOAD_MODELS="${PUFFER_UPLOAD_MODELS:-0}"
export DRIVE_METRICS_ONLY=1 PUFFER_SIL_HARD_ONLY=0 PUFFER_SIL_GOAL_ONLY=1
export WANDB_MODE="${WANDB_MODE:-offline}"
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
export DRIVE_HARD_FRACTION="${DRIVE_HARD_FRACTION:-0}"
steps=${STEPS:-2000000000}
seeds=${SEEDS:-"11 3 42"}
extra=(--env.num-agents 1024)
if [[ ${SMOKE:-0} == 1 ]]; then
    export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 WANDB_MODE=offline
    seeds=11
    steps=${PILOT_STEPS:-65536}
    extra=(--train.device cpu --vec.num-workers 1 --vec.num-envs 1 --vec.batch-size 1
           --env.num-agents 128 --train.batch-size 4096 --train.minibatch-size 1024
           --train.max-minibatch-size 1024 --env.resample-frequency 110)
fi
MAP_DIR=$(realpath -e "$MAP_DIR")
if [[ "$MAP_DIR" == /data/prdrive/binaries/training_80000 ]]; then
    : "${FAIL_CARS_PATH:=/data/prdrive/experiments/learn_fail66_sil_balanced/fail_cars.npz}"
fi
root=${OUT:-$(mktemp -d /data/prdrive/experiments/drive-XXXXXX)}
mkdir -p "$root"
root=$(realpath "$root")
.venv/bin/python scripts/audit_drive.py "$root"
.venv/bin/python scripts/drive_goal_filter.py "$root/exclusions.json" "${FAIL_CARS_PATH:-}" "$root"
export DRIVE_EXCLUSIONS="$root/goal_exclusions.json" FAIL_CARS_PATH="$root/goal_targets.npz"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_DIR="$root"
maps=$(.venv/bin/python -c 'import json,sys;print(json.load(open(sys.argv[1]))["num_maps"])' "$DRIVE_EXCLUSIONS")
echo "Drive maps=$maps output=$root"
if [[ ${PREPARE_ONLY:-0} == 1 ]]; then exit 0; fi
for seed in $seeds; do
    for route in ${ROUTES:-0.0 0.1}; do
        for sil in ${SILS:-0 1}; do
            name="route${route}_sil${sil}"
            [[ ${PUFFER_SIL_JS:-0} == 1 ]] && name+="_siljs"
            run="$root/${name}_s$seed"
            mkdir "$run"
            echo "$run"
            PUFFER_SIL="$sil" .venv/bin/puffer train puffer_drive \
                --env.map-dir "$MAP_DIR" --env.num-maps "$maps" --env.init-steps 0 \
                --env.early-collision-end 5 --env.reward-goal-progress 0.0 \
                --env.reward-route-progress "$route" --env.map-sampling-strategy uniform \
                --train.seed "$seed" --vec.seed "$seed" --train.total-timesteps "$steps" \
                --train.data-dir "$run" --eval.self-play-eval False --eval.human-replay-eval False \
                --eval.wosac-realism-eval False --wandb --wandb-project "${WANDB_PROJECT:-drive-ablation}" \
                --wandb-group "${maps}_$name" --tag "${maps}_${name}_s$seed" "${extra[@]}" >"$run/train.log" 2>&1
        done
    done
done
