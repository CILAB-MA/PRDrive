#!/usr/bin/env bash
# Uniform vs PLR comparison on one shared training pool.
#
# Audits the pool and applies the goal filter once, so every method trains on
# the same maps, exclusions and tracked hard targets (goal_targets.npz). Jobs
# (method x seed) are queued over GPUS with JOBS_PER_GPU concurrent runs each.
#
#   ./scripts/train_plr_suite.sh                       # all 6 methods x 3 seeds
#   METHODS="uniform learn_cvar" GPUS="0" ./scripts/train_plr_suite.sh
#   PREPARE_ONLY=1 ./scripts/train_plr_suite.sh        # pool + plan only
#   DRY_RUN=1 ./scripts/train_plr_suite.sh             # print commands
#
# Layout (one data dir per method, shared by its seeds):
#   /data/prdrive/experiments/${SUITE}/              pool, exclusions, targets
#   /data/prdrive/experiments/${SUITE}_<method>/     puffer_drive_<id>{.pt,/}
#   /data/prdrive/experiments/${SUITE}_<method>/seeds.tsv   seed -> run id
set -euo pipefail
cd "$(dirname "$0")/.."

SUITE="${SUITE:-plrsuite}"
METHODS="${METHODS:-uniform maxmc_mean learn_mean learn_cvar racgen_mean racgen_cvar}"
SEEDS="${SEEDS:-11 3 42}"
GPUS="${GPUS:-0 1}"
JOBS_PER_GPU="${JOBS_PER_GPU:-2}"
STEPS="${STEPS:-2000000000}"
MAX_MINIBATCH="${MAX_MINIBATCH:-32768}"
# One β/ρ for every PLR method so only the score and aggregate differ
# (matches the earlier *_b1_r0.1 runs).
PLR_TEMPERATURE=1
PLR_STALENESS=0.1
EXP_ROOT=/data/prdrive/experiments

export MAP_DIR=/data/prdrive/binaries/training_80000
export NUM_MAPS="${NUM_MAPS:-10000}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

pool="$EXP_ROOT/$SUITE"
mkdir -p "$pool"
if [[ ! -f "$pool/goal_exclusions.json" ]]; then
    .venv/bin/python scripts/audit_drive.py "$pool"
    hard_cars=/data/prdrive/hard_case/fail_cars_$NUM_MAPS.npz
    [[ -f $hard_cars ]] || { echo "no $hard_cars, hard cars not tracked"; hard_cars=; }
    .venv/bin/python scripts/drive_goal_filter.py "$pool/exclusions.json" "$hard_cars" "$pool"
fi
exclusions="$pool/goal_exclusions.json" targets="$pool/goal_targets.npz"
maps=$(.venv/bin/python -c 'import json,sys;print(json.load(open(sys.argv[1]))["num_maps"])' "$exclusions")

sampler_args() {
    local plr="--env.map-sampling-strategy prioritized --env.plr-temperature $PLR_TEMPERATURE --env.plr-staleness-coef $PLR_STALENESS"
    case "$1" in
        uniform)     echo "--env.map-sampling-strategy uniform" ;;
        maxmc_mean)  echo "$plr --env.map-score max_mc --env.score-aggregate mean" ;;
        learn_mean)  echo "$plr --env.map-score learnability --env.score-aggregate mean" ;;
        learn_cvar)  echo "$plr --env.map-score learnability --env.score-aggregate cvar" ;;
        racgen_mean) echo "$plr --env.map-score racgen --env.score-aggregate mean" ;;
        racgen_cvar) echo "$plr --env.map-score racgen --env.score-aggregate cvar" ;;
        *) echo "unknown method $1" >&2; return 1 ;;
    esac
}

jobs=()
for m in $METHODS; do
    sampler_args "$m" >/dev/null
    for s in $SEEDS; do jobs+=("$m:$s"); done
done

cat > "$pool/suite.json" <<EOF
{"suite": "$SUITE", "map_dir": "$MAP_DIR", "num_maps": $maps, "methods": "$(echo $METHODS)",
 "seeds": "$(echo $SEEDS)", "steps": $STEPS,
 "plr_temperature": $PLR_TEMPERATURE, "plr_staleness": $PLR_STALENESS,
 "fail_cars_path": "$targets", "exclusions": "$exclusions"}
EOF
echo "suite=$SUITE maps=$maps jobs=${#jobs[@]} gpus=($GPUS) x $JOBS_PER_GPU"
[[ ${PREPARE_ONLY:-0} == 1 ]] && exit 0

run_job() {
    local gpu=$1 m=${2%%:*} s=${2##*:}
    local dir="$EXP_ROOT/${SUITE}_$m"
    mkdir -p "$dir/logs"
    local log="$dir/logs/s$s.log"
    if [[ -f "$dir/seeds.tsv" ]] && awk -F'\t' -v s="$s" '$1==s{found=1} END{exit !found}' "$dir/seeds.tsv"; then
        echo "skip $m s$s (in seeds.tsv)"; return 0
    fi
    # shellcheck disable=SC2046
    local cmd=(.venv/bin/puffer train puffer_drive $(sampler_args "$m")
        --env.map-dir "$MAP_DIR" --env.num-maps "$maps"
        --env.exclusions-path "$exclusions" --env.fail-cars-path "$targets" --env.hard-metrics-only True
        --train.max-minibatch-size "$MAX_MINIBATCH"
        --train.seed "$s" --vec.seed "$s" --train.total-timesteps "$STEPS" --train.data-dir "$dir"
        --eval.self-play-eval False --eval.human-replay-eval False
        --wandb --wandb-project plr-suite --wandb-group "${SUITE}_$m"
        --tag "${SUITE}_${m}_s$s")
    if [[ ${DRY_RUN:-0} == 1 ]]; then echo "GPU$gpu ${cmd[*]}"; return 0; fi
    echo "$(date +%T) start $m s$s gpu$gpu -> $log"
    local rid
    if CUDA_VISIBLE_DEVICES="$gpu" WANDB_DIR="$dir" "${cmd[@]}" >"$log" 2>&1; then
        # Take the id from this job's own log (wandb run dir, run-<date>_<time>-<id>): other
        # seeds of the same method write to $dir at the same time.
        rid=$(tr -d '\r\n' <"$log" | grep -aoE 'run-[0-9]{8}_[0-9]{6}-[a-z0-9]{8}' | tail -1 | sed 's/.*-/puffer_drive_/' || true)
        if [[ -z "$rid" || ! -f "$dir/${rid}.pt" ]]; then
            echo "$(date +%T) FAIL  $m s$s (finished but no new checkpoint; see $log)"
            return 0
        fi
        printf '%s\t%s\n' "$s" "$rid" >> "$dir/seeds.tsv"
        echo "$(date +%T) done  $m s$s run=$rid"
    else
        echo "$(date +%T) FAIL  $m s$s (see $log)"
    fi
    return 0
}

# One worker per GPU slot pulls jobs round-robin from the shared list.
slots=()
for g in $GPUS; do for _ in $(seq "$JOBS_PER_GPU"); do slots+=("$g"); done; done
n=${#slots[@]}
for i in "${!slots[@]}"; do
    (
        for ((j = i; j < ${#jobs[@]}; j += n)); do run_job "${slots[$i]}" "${jobs[$j]}"; done
    ) &
done
wait
echo "suite $SUITE finished"
