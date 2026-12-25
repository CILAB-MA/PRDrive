#!/usr/bin/env bash
# Fast path for HF GPUDrive when /data is NAS:
#   1) download to local NVMe STAGE_DIR (resume-safe)
#   2) periodically copy new files to NAS FINAL_DIR
#
# Usage:
#   nohup ./scripts/download_gpudrive_hf.sh >> /tmp/hf_gpudrive_download.log 2>&1 &
#
# Env:
#   STAGE_DIR     local SSD cache (default: /workspace/.cache/gpudrive_hf)
#   FINAL_DIR     NAS destination  (default: /data/prdrive/GPUDrive)
#   WORKERS       HF download threads (default 8 — Hub 429s if too high unauth)
#   RETRIES       per-file retries (default 8)
#   SYNC_EVERY    seconds between NAS syncs (default 120)
#   SKIP_SEED     1 = do not copy existing NAS files into STAGE first
#   WRAPPER_SLEEP seconds between crash restarts (default 20)
#   HF_TOKEN      optional Hub token (strongly recommended)
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PYTHON="${ROOT}/.venv/bin/python"
else
  PYTHON="${PYTHON:-python3}"
fi

STAGE_DIR="${STAGE_DIR:-${LOCAL_DIR:-/workspace/.cache/gpudrive_hf}}"
FINAL_DIR="${FINAL_DIR:-/data/prdrive/GPUDrive}"
WORKERS="${WORKERS:-8}"
RETRIES="${RETRIES:-8}"
MAX_PASSES="${MAX_PASSES:-0}"
WRAPPER_SLEEP="${WRAPPER_SLEEP:-20}"
SYNC_EVERY="${SYNC_EVERY:-${RSYNC_EVERY:-120}}"
SKIP_SEED="${SKIP_SEED:-0}"
LOG="${LOG:-/tmp/hf_gpudrive_download.log}"
PIDFILE="${PIDFILE:-/tmp/hf_gpudrive_download.pid}"
SYNC_PIDFILE="${SYNC_PIDFILE:-/tmp/hf_gpudrive_rsync.pid}"

mkdir -p "${STAGE_DIR}" "${FINAL_DIR}"
echo $$ > "${PIDFILE}"

echo "========== GPUDrive HF download (local→NAS) =========="
echo "  repo=EMERGE-lab/GPUDrive"
echo "  STAGE (local NVMe)=${STAGE_DIR}"
echo "  FINAL (NAS)=${FINAL_DIR}"
echo "  workers=${WORKERS}  retries=${RETRIES}  sync_every=${SYNC_EVERY}s"
echo "  HF_TOKEN set=$([ -n "${HF_TOKEN:-}" ] && echo yes || echo no)"
echo "======================================================"

sync_dirs() {
  # Copy missing/newer JSON from src → dst without requiring rsync.
  local src="$1" dst="$2"
  "${PYTHON}" - <<PY
from pathlib import Path
import shutil, os, time
src, dst = Path(${src@Q}), Path(${dst@Q})
copied = 0
skipped = 0
for sp in src.rglob("*.json"):
    if sp.stat().st_size <= 0:
        continue
    rel = sp.relative_to(src)
    dp = dst / rel
    if dp.is_file() and dp.stat().st_size == sp.stat().st_size:
        skipped += 1
        continue
    dp.parent.mkdir(parents=True, exist_ok=True)
    tmp = dp.with_suffix(dp.suffix + ".partial")
    shutil.copy2(sp, tmp)
    os.replace(tmp, dp)
    copied += 1
print(f"copied={copied} skipped={skipped}", flush=True)
PY
}

# Seed local stage from anything already on NAS (avoid re-download).
if [[ "${SKIP_SEED}" != "1" ]]; then
  nas_n=$(find "${FINAL_DIR}" -name '*.json' 2>/dev/null | wc -l | tr -d ' ')
  if [[ "${nas_n}" -gt 0 ]]; then
    echo "[seed] copying ${nas_n} existing NAS JSON → local stage"
    sync_dirs "${FINAL_DIR}" "${STAGE_DIR}"
  fi
fi

stop_sync_loop() {
  if [[ -f "${SYNC_PIDFILE}" ]]; then
    local rp
    rp="$(cat "${SYNC_PIDFILE}" 2>/dev/null || true)"
    if [[ -n "${rp}" ]] && kill -0 "${rp}" 2>/dev/null; then
      kill "${rp}" 2>/dev/null || true
      wait "${rp}" 2>/dev/null || true
    fi
    rm -f "${SYNC_PIDFILE}"
  fi
}

start_sync_loop() {
  stop_sync_loop
  (
    while true; do
      {
        echo "[sync $(date '+%F %T')] begin"
        sync_dirs "${STAGE_DIR}" "${FINAL_DIR}"
        stage_n=$(find "${STAGE_DIR}" -name '*.json' 2>/dev/null | wc -l | tr -d ' ')
        final_n=$(find "${FINAL_DIR}" -name '*.json' 2>/dev/null | wc -l | tr -d ' ')
        echo "[sync $(date '+%F %T')] stage=${stage_n} nas=${final_n}"
      } >>/tmp/hf_gpudrive_rsync.log 2>&1 || true
      sleep "${SYNC_EVERY}"
    done
  ) &
  echo $! > "${SYNC_PIDFILE}"
  echo "[sync] background NAS sync pid=$(cat "${SYNC_PIDFILE}") every ${SYNC_EVERY}s"
}

trap 'stop_sync_loop; rm -f "${PIDFILE}"' EXIT
start_sync_loop

count_missing() {
  "${PYTHON}" - <<PY
from pathlib import Path
from huggingface_hub import HfApi
local = Path(${STAGE_DIR@Q})
try:
    files = [s.rfilename for s in HfApi().dataset_info("EMERGE-lab/GPUDrive").siblings if s.rfilename.endswith(".json")]
except Exception as e:
    print(f"list_error:{e}")
    raise SystemExit(2)
missing = 0
for rel in files:
    p = local / rel
    if not (p.is_file() and p.stat().st_size > 0):
        missing += 1
print(missing)
PY
}

attempt=0
while true; do
  attempt=$((attempt + 1))
  remaining="$(count_missing)"
  list_rc=$?
  if [[ ${list_rc} -eq 2 ]]; then
    echo "[wrapper] list failed (attempt ${attempt}); sleep ${WRAPPER_SLEEP}s"
    sleep "${WRAPPER_SLEEP}"
    continue
  fi
  if [[ "${remaining}" == "0" ]]; then
    echo "[wrapper] STAGE complete — final sync to NAS..."
    stop_sync_loop
    sync_dirs "${STAGE_DIR}" "${FINAL_DIR}"
    stage_n=$(find "${STAGE_DIR}" -name '*.json' 2>/dev/null | wc -l | tr -d ' ')
    final_n=$(find "${FINAL_DIR}" -name '*.json' 2>/dev/null | wc -l | tr -d ' ')
    echo "[wrapper] COMPLETE stage=${stage_n} nas=${final_n}"
    echo "[wrapper] local cache kept at ${STAGE_DIR} (delete when disk needed)"
    exit 0
  fi

  echo "[wrapper] attempt=${attempt} remaining≈${remaining} — download to STAGE"
  set +e
  "${PYTHON}" "${ROOT}/scripts/download_gpudrive_hf.py" \
    --local-dir "${STAGE_DIR}" \
    --workers "${WORKERS}" \
    --retries "${RETRIES}" \
    --max-passes "${MAX_PASSES}"
  rc=$?
  set -e

  if [[ ${rc} -eq 0 ]]; then
    echo "[wrapper] python exited 0; verifying STAGE..."
    continue
  fi
  echo "[wrapper] python exited ${rc}; resume in ${WRAPPER_SLEEP}s"
  sleep "${WRAPPER_SLEEP}"
done
