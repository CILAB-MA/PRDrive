#!/usr/bin/env bash
# Uniform self-play on training pools of different sizes (the first N maps of training_80000).
#
# Same settings as the finished uniform_10k_s{11,3,42} runs, only the number of maps changes.
# 2B steps for every size, as in CL4AD (arXiv 2608.22549, Table 3: 2B for 1K, 10K and 80K scenarios).
# Each job trains, then runs clean zero-shot self-play and human replay (SDC only), then refreshes
# summary.txt. All sizes of a seed go before the next seed. 10000 is taken from the finished runs.
#
#   ./scripts/train_uniform_scaling.sh
#   SIZES="100 1000" SEEDS=11 GPUS=0 JOBS_PER_GPU=1 ./scripts/train_uniform_scaling.sh
#   DRY_RUN=1 ./scripts/train_uniform_scaling.sh     # print the training commands
#
# Run it again to continue: finished trainings and evals are skipped, unfinished trainings restart.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

SUITE=uniform_scaling
SIZES="${SIZES:-100 1000 20000 40000 80000}"
SEEDS="${SEEDS:-11 3 42}"
GPUS="${GPUS:-0 1}"
JOBS_PER_GPU="${JOBS_PER_GPU:-2}"
STEPS=2000000000
NEED_MB=10240     # free GPU memory needed before a job starts
SETTLE=120        # seconds before the next job on the same GPU may check memory
STALL_MIN=20      # kill a run whose log has not moved for this long

ROOT=/data/prdrive/experiments/$SUITE
RES=/data/prdrive/results/$SUITE
BIN=/data/prdrive/binaries

export WANDB_MODE="${WANDB_MODE:-offline}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

say() { echo "$(date '+%F %T') $*"; }

# Goal exclusions for the first $1 maps -> $ROOT/pool_$1/goal_exclusions.json
prepare() {
    local p=$ROOT/pool_$1
    [[ -f $p/goal_exclusions.json ]] && return 0
    mkdir -p "$p"
    MAP_DIR=$BIN/training_80000 NUM_MAPS=$1 .venv/bin/python scripts/audit_drive.py "$p" &&
        .venv/bin/python scripts/drive_goal_filter.py "$p/exclusions.json" "" "$p"
}

train() {  # gpu size seed dir
    local pid
    local cmd=(.venv/bin/puffer train puffer_drive --env.map-sampling-strategy uniform
        --env.map-dir $BIN/training_80000 --env.num-maps "$2"
        --env.exclusions-path "$ROOT/pool_$2/goal_exclusions.json" --env.hard-metrics-only True
        --train.seed "$3" --vec.seed "$3" --train.total-timesteps "$STEPS" --train.data-dir "$4"
        --eval.self-play-eval False --eval.human-replay-eval False
        --wandb --wandb-project "$SUITE" --wandb-group "maps$2" --tag "maps${2}_s$3")
    if [[ ${DRY_RUN:-0} == 1 ]]; then echo "${cmd[*]}"; return 0; fi
    # setsid gives the run its own process group, so a hung run dies together with its env workers.
    CUDA_VISIBLE_DEVICES=$1 WANDB_DIR=$4 \
        setsid "${cmd[@]}" >"$4/train.log" 2>&1 8>&- &
    pid=$!
    while kill -0 $pid 2>/dev/null; do
        sleep 10
        if (($(date +%s) - $(stat -c %Y "$4/train.log") > STALL_MIN * 60)); then
            say "$2 s$3 log stalled for $STALL_MIN min, killing"
            kill -9 -- -$pid
            break
        fi
    done
    wait $pid
}

evaluate() {  # gpu size seed checkpoint
    local m mode dir n out
    for m in cleanzs hr; do
        out=$RES/${2}_s${3}_$m
        [[ -f $out/DONE ]] && continue
        if [[ $m == hr ]]; then mode=human_replay dir=$BIN/validation n=10000
        else mode=self_play dir=$BIN/validation_clean n=9955; fi
        if CUDA_VISIBLE_DEVICES="$1" \
            .venv/bin/python analysis/eval_per_scenario.py --checkpoint "$4" --mode $mode --map-dir $dir \
            --num-maps $n --n-episodes 1 --max-agents 2048 --no-gif-failures --result-dir "$out" \
            >"$RES/logs/${2}_s${3}_$m.log" 2>&1 && [[ -s $out/per_scenario.csv ]]; then
            echo "$4" >"$out/DONE"
            say "$2 s$3 $m evaluated"
        else
            say "$2 s$3 $m EVAL FAIL (see $RES/logs/${2}_s${3}_$m.log)"
        fi
    done
    local tmp=$RES/.summary.${2}_s$3
    if .venv/bin/python analysis/summarize_uniform_scaling.py "$RES" >"$tmp" 2>&1; then mv "$tmp" "$RES/summary.txt"
    else say "summary failed (see $tmp)"; fi
}

# The final weights appear next to the run folder only when training completes.
final_ckpt() { find "$1" -maxdepth 1 -name 'puffer_drive_*.pt' | head -1; }

job() {  # gpu size seed
    local dir=$ROOT/${2}_s$3 ck try
    mkdir -p "$dir"
    prepare "$2" >>"$RES/logs/pool_$2.log" 2>&1 || { say "$2 s$3 FAIL, preparing maps (see $RES/logs/pool_$2.log)"; return; }
    for try in 1 2; do
        ck=$(final_ckpt "$dir")
        [[ -n $ck ]] && break
        [[ -f $dir/train.log ]] && mv "$dir/train.log" "$dir/train.$(date +%s).log"
        say "gpu$1 $2 s$3 train start (try $try)"
        train "$1" "$2" "$3" "$dir" || say "gpu$1 $2 s$3 train exited with an error (see $dir/train.log)"
    done
    ck=$(final_ckpt "$dir")
    if [[ -z $ck ]]; then say "gpu$1 $2 s$3 FAIL, no final checkpoint"; return; fi
    say "gpu$1 $2 s$3 trained $ck"
    evaluate "$1" "$2" "$3" "$ck"
}

room() {  # wait until GPU $1 has enough free memory on 3 checks in a row
    local ok=0 f
    while ((ok < 3)); do
        f=$(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits)
        if [[ $f =~ ^[0-9]+$ ]] && ((f >= NEED_MB)); then ok=$((ok + 1)); else ok=0; fi
        sleep 20
    done
}

# Lock the first job that is neither done, running, nor already tried by this launcher.
pick() {
    local s a
    for s in $SEEDS; do for a in $SIZES; do
        [[ -f $RES/${a}_s${s}_cleanzs/DONE && -f $RES/${a}_s${s}_hr/DONE ]] && continue
        [[ -e $TRIED/${a}_s$s ]] && continue
        exec 7>"$LOCKS/${a}_s$s"
        if flock -n 7; then
            touch "$TRIED/${a}_s$s"
            picked_size=$a picked_seed=$s
            return 0
        fi
    done; done
    return 1
}

worker() {  # one per GPU slot
    local picked_size picked_seed
    while :; do
        # One start at a time per GPU: hold the GPU lock until the new run has taken its memory.
        exec 8>"$LOCKS/gpu$1"
        flock 8
        pick || break
        room "$1"
        sleep "$SETTLE" 7>&- &
        exec 8>&-
        job "$1" "$picked_size" "$picked_seed"
        exec 7>&-
    done
}

if [[ ${DRY_RUN:-0} == 1 ]]; then
    for s in $SEEDS; do for a in $SIZES; do train - "$a" "$s" "$ROOT/${a}_s$s"; done; done
    exit 0
fi

LOCKS=/tmp/$SUITE.locks
mkdir -p "$ROOT" "$RES/logs" "$LOCKS"
TRIED=$(mktemp -d)
say "suite=$SUITE sizes=($SIZES) seeds=($SEEDS) gpus=($GPUS) x $JOBS_PER_GPU"
for ((slot = 0; slot < JOBS_PER_GPU; slot++)); do
    for g in $GPUS; do worker "$g" & sleep 1; done
done
wait
rm -r "$TRIED"
say "suite $SUITE finished"
