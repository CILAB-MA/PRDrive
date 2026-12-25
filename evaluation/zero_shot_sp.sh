#!/usr/bin/env bash
# Zero-shot self-play (all agents) on the validation pool (10k maps).
# Default: the three seed finals (exp/*.pt), matching existing *_zs dirs.
# Each map is rolled EVAL_N_EPISODES times so leftover labels come from
# per-car fail rates, not one episode.
#
#   ./evaluation/zero_shot_sp.sh maxmc_10k_v4
#   ./evaluation/zero_shot_sp.sh learn_lse --all-checkpoints
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PY="${ROOT}/.venv/bin/python"
else
  PY="python3"
fi

EXP_NAME="${1:-}"
if [[ -z "${EXP_NAME}" || "${EXP_NAME}" == -* ]]; then
  echo "usage: $0 EXP_NAME [eval_per_scenario.py args...]" >&2
  exit 1
fi
shift

EXTRA=("$@")
RESULT_DIR="/data/prdrive/results/${EXP_NAME}_zs"
RESULT_ARGS=()
if [[ ! " ${EXTRA[*]} " =~ " --result-dir " ]]; then
  RESULT_ARGS=(--result-dir "${RESULT_DIR}")
else
  for i in "${!EXTRA[@]}"; do
    if [[ "${EXTRA[$i]}" == "--result-dir" ]]; then
      RESULT_DIR="${EXTRA[$((i + 1))]}"
      break
    fi
  done
fi

exec_eval() {
  "${PY}" analysis/eval_per_scenario.py \
    --exp-name "${EXP_NAME}" \
    --mode self_play \
    --map-dir /data/prdrive/binaries/validation \
    --num-maps 10000 \
    --no-gif-failures \
    "${RESULT_ARGS[@]}" \
    "${EXTRA[@]}"
}

exec_eval
"${PY}" evaluation/plot_hr.py --result-dir "${RESULT_DIR}"
