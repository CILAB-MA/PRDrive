#!/usr/bin/env bash
# Train puffer_drive with Prioritized Level Replay.
#
# Overrides map_sampling_strategy to prioritized. Map scores default to MaxMC
# (MAP_SCORE=max_mc; also return, learnability, learnability_hard).
# CL4AD 10K rank β / staleness ρ are set from MAP_SCORE unless PLR_TEMPERATURE
# or PLR_STALENESS is exported. The queue length comes from
# controllable_counts.npy next to the training bins.
#
# Usage:
#   ./scripts/train_plr.sh 0 maxmc_10k
#   MAP_SCORE=learnability ./scripts/train_plr.sh 1 learn_10k
#   MAP_SCORE=learnability_hard ./scripts/train_plr.sh 1 learn_hard_10k
#
# wandb group follows MAP_SCORE plus aggregate / rank β / staleness ρ:
# max_mc → maxmc, learnability → learn, learnability_hard → learn_hard.
# Checkpoints go to /data/prdrive/experiments/<name>_<agg>_b<β>_r<ρ>/
# unless <name> already contains that suffix.
#
# Args:
#   $1  GPU id
#   $2  experiment name prefix
#
# Seeds are the three values below. --train.seed resets the vecenv,
# --vec.seed is the env/map seed passed into Drive (and LevelSampler).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

if [[ -x "${ROOT}/.venv/bin/puffer" ]]; then
  export PATH="${ROOT}/.venv/bin:${PATH}"
elif ! command -v puffer >/dev/null 2>&1; then
  echo "puffer not found; activate .venv or install the package" >&2
  exit 1
fi

GPU_ID="${1:-${GPU_ID:-0}}"
EXP_NAME="${2:-${EXP_NAME:-}}"
if [[ -z "${EXP_NAME}" ]]; then
  echo "usage: $0 GPU_ID EXP_NAME" >&2
  exit 1
fi

MAP_DIR="${MAP_DIR:-/data/prdrive/binaries/training_80000}"
EVAL_MAP_DIR="${EVAL_MAP_DIR:-/data/prdrive/binaries/validation}"
COUNTS="${MAP_DIR}/controllable_counts.npy"
EVAL_COUNTS="${EVAL_MAP_DIR}/controllable_counts.npy"
SEEDS=(11 3 42)
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-2000000000}"
NUM_MAPS="${NUM_MAPS:-10000}"
MAP_SCORE="${MAP_SCORE:-max_mc}"
SCORE_AGGREGATE="${SCORE_AGGREGATE:-mean}"
case "${MAP_SCORE}" in
  max_mc)
    SCORE_GROUP="maxmc"
    PLR_TEMPERATURE="${PLR_TEMPERATURE:-2}"
    PLR_STALENESS="${PLR_STALENESS:-0.3}"
    ;;
  learnability)
    SCORE_GROUP="learn"
    PLR_TEMPERATURE="${PLR_TEMPERATURE:-2}"
    PLR_STALENESS="${PLR_STALENESS:-0.1}"
    ;;
  learnability_hard|learn_hard)
    MAP_SCORE="learnability_hard"
    SCORE_GROUP="learn_hard"
    PLR_TEMPERATURE="${PLR_TEMPERATURE:-2}"
    PLR_STALENESS="${PLR_STALENESS:-0.1}"
    ;;
  return)
    SCORE_GROUP="return"
    PLR_TEMPERATURE="${PLR_TEMPERATURE:-2}"
    PLR_STALENESS="${PLR_STALENESS:-0.3}"
    ;;
  *)
    SCORE_GROUP="${MAP_SCORE}"
    PLR_TEMPERATURE="${PLR_TEMPERATURE:-2}"
    PLR_STALENESS="${PLR_STALENESS:-0.3}"
    ;;
esac

b=$(printf '%g' "${PLR_TEMPERATURE}")
r=$(printf '%g' "${PLR_STALENESS}")
PARAM_SLUG="${SCORE_AGGREGATE}_b${b}_r${r}"
if [[ "${EXP_NAME}" == *"${PARAM_SLUG}"* ]]; then
  RUN_NAME="${EXP_NAME}"
else
  RUN_NAME="${EXP_NAME}_${PARAM_SLUG}"
fi
DATA_DIR="/data/prdrive/experiments/${RUN_NAME}"

if [[ ! -f "${COUNTS}" ]]; then
  echo "missing ${COUNTS}" >&2
  exit 1
fi

export WANDB_ENTITY="${WANDB_ENTITY:-cilab-ma}"
WANDB_PROJECT="${WANDB_PROJECT:-scp_drive}"
WANDB_GROUP="${WANDB_GROUP:-${SCORE_GROUP}_${PARAM_SLUG}}"
TAG_PREFIX="${TAG_PREFIX:-${SCORE_GROUP}_${PARAM_SLUG}}"

# SP eval always rolls 200 training maps (live PLR hard tail). HR needs
# validation counts; skip HR only when that file is missing.
EVAL_ARGS=(--eval.self-play-eval True --eval.score-tail-k 200)
if [[ ! -f "${EVAL_COUNTS}" ]]; then
  echo "no ${EVAL_COUNTS}; turning human-replay eval off (SP train-200 stays on)" >&2
  EVAL_ARGS+=(--eval.human-replay-eval False)
fi

echo "========== puffer_drive PLR =========="
mkdir -p "${DATA_DIR}"
cat > "${DATA_DIR}/plr_hparams.json" <<EOF
{
  "exp_name": "${EXP_NAME}",
  "run_name": "${RUN_NAME}",
  "map_score": "${MAP_SCORE}",
  "score_aggregate": "${SCORE_AGGREGATE}",
  "plr_temperature": ${PLR_TEMPERATURE},
  "plr_staleness_coef": ${PLR_STALENESS}
}
EOF

echo "  GPU=${GPU_ID}"
echo "  exp=${EXP_NAME}"
echo "  run=${RUN_NAME}"
echo "  data_dir=${DATA_DIR}"
echo "  map_dir=${MAP_DIR}"
echo "  strategy=prioritized score=${MAP_SCORE} aggregate=${SCORE_AGGREGATE} β=${PLR_TEMPERATURE} ρ=${PLR_STALENESS}"
echo "  seeds=${SEEDS[*]}"
echo "  total_timesteps=${TOTAL_TIMESTEPS}"
echo "  num_maps=${NUM_MAPS}"
  echo "  wandb entity=${WANDB_ENTITY} project=${WANDB_PROJECT} group=${WANDB_GROUP}"
  echo "  sp_eval=train score_tail_k=200  hr_eval=$([[ -f "${EVAL_COUNTS}" ]] && echo on || echo off)"
  echo "======================================"

for SEED in "${SEEDS[@]}"; do
  echo ""
  echo ">>> seed=${SEED}"
  CUDA_VISIBLE_DEVICES="${GPU_ID}" puffer train puffer_drive \
    --env.map-sampling-strategy prioritized \
    --env.map-score "${MAP_SCORE}" \
    --env.score-aggregate "${SCORE_AGGREGATE}" \
    --env.plr-temperature "${PLR_TEMPERATURE}" \
    --env.plr-staleness-coef "${PLR_STALENESS}" \
    --env.map-dir "${MAP_DIR}" \
    --env.num-maps "${NUM_MAPS}" \
    --train.seed "${SEED}" \
    --vec.seed "${SEED}" \
    --train.total-timesteps "${TOTAL_TIMESTEPS}" \
    --train.data-dir "${DATA_DIR}" \
    --wandb \
    --wandb-project "${WANDB_PROJECT}" \
    --wandb-group "${WANDB_GROUP}" \
    --tag "${TAG_PREFIX}" \
    --eval.render-human-replay-eval False \
    --eval.render-self-play-eval False \
    "${EVAL_ARGS[@]}"
done

echo ""
echo "Finished seeds: ${SEEDS[*]}"
