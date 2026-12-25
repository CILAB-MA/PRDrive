# Drive training

Run from the repository root inside the training container. Use a fresh OUT per run.
The default MAP_DIR is /data/prdrive/binaries/training_80000. The launcher selects
all contiguous map files starting at map_000.bin. NUM_MAPS selects a prefix.
Missing IDs in the requested range stop the audit. The pool must be writable.

    PREPARE_ONLY=1 OUT=/tmp/drive-full bash scripts/train_drive.sh
    OUT=/tmp/drive-full PYTHONPATH=. .venv/bin/python scripts/check_goal_filter.py
    NUM_MAPS=20000 SMOKE=1 ROUTES=0.0 SILS=1 bash scripts/train_drive.sh
    NUM_MAPS=40000 SEEDS=11 ROUTES=0.0 SILS=1 DRIVE_HARD_FRACTION=0.1 bash scripts/train_drive.sh

With no overrides, training runs 3 seeds (11, 3, 42), 2 route rewards (0, 0.1)
and SIL off/on for 2 billion steps each. SMOKE uses CPU, seed 11 and
PILOT_STEPS (65536 by default). W&B defaults to offline and weights stay local.

## Preparation

- audit_drive.py compiles drive_goal_scan.c and reuses 500-map shards in
  MAP_DIR/.drive_audit keyed by scanner and header contents, file sizes and
  modification times. FORCE_AUDIT=1 rescans the selected prefix.
- MAP_DIR/controllable_counts.npy stores raw counts before pruning. A shorter
  run preserves the suffix. The first replaced index is backed up as
  controllable_counts.pre_auto.npy. The JSON sidecar describes the index.
- OUT/exclusions.json records original slots, active masks and occupancy.
  Optional DRIVE_EXCLUSIONS adds masks for the same directory and map count.
- Occupancy rows record map, original slot, entity, blocker and reason
  (1 for footprint over goal, 2 for centre within 2.5 m).
  Only static or logged background vehicles occupying the goal throughout
  the 109 decisions qualify. Drive also prunes unreachable and early-contact
  vehicles (frames 0 through 5).
- drive_goal_filter.py writes goal_exclusions.json and goal_targets.npz.
- check_goal_filter.py checks all occupancy mask bits and samples maps in
  the actual simulator at initialization and after resampling.

DRIVE_HARD_FRACTION defaults to zero. It controls the fraction of queue entries
sampled from retained hard maps, not the fraction of individual vehicles.
FAIL_CARS_PATH supplies an NPZ with original_map_id and car_slot. The default
pool uses the historical learn_fail66_sil_balanced targets. Enlarging the pool
does not discover new hard cases. Provide matching targets for a different pool.
