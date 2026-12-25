# Preparing a Drive training pool

Run from the source checkout with the editable Drive binding, cc and raylib headers installed.
Use trusted Drive files only. Raw inputs must remain unchanged while training.
The scanner uses the native loader and geometry. It does not run a training job.

    .venv/bin/python pufferlib/ocean/drive/drive.py --data-folder /data/my_json --output-root /data/new_version
    .venv/bin/python pufferlib/ocean/drive/drive.py --binary-dir /data/my_bins --clean-dir /data/my_clean

--data-root converts each split into its own output folder. --convert-only skips preparation.
All maps are read by default. --max-maps selects the first N. Use a fresh output for each version.
For JSON inputs, clean/ is created below the converted folder. For existing binaries it defaults
to a clean/ subdirectory. The clean folder contains links to the raw files, reindexed from zero.
Do not move, edit or remove the source bins. A reader that ignores drive_manifest.json sees raw actors.
Use the printed training command with this checkout. It disables unrelated benchmark datasets.
Unset DRIVE_EXCLUSIONS when training from prepared maps.

The supported training view uses init_steps=0, create_all_valid, control_agents and goal_behavior=0.
--early-collision-end 5 checks frames 0 through 5 inclusive. Use -1 to disable it.
--episode-length 110 --dt 0.1 --goal-radius 2.5 set the optimistic distance bound for delta_local.
Classic and jerk skip the distance test. A passing bound does not guarantee a feasible trajectory.

Optional --exclude-csv and --failed-csv each take a CSV with scenario_id,entity_id.
Use the stable scenario ID stored in the binary header (maximum 16 bytes) and the source actor ID.
Generated map_NNN names and row numbers are not stable identities. Keep IDs unique.
If the source has no stable IDs, omit both lists. Failed labels come from a prior evaluation,
not from the collision filter. Exclusions take precedence. Failed labels never weight training.
SIL uses the regular population. A missing failed/ series can mean no tracked episodes finished.

summary.json records exclusions, unmatched IDs and settings. maps.csv maps input names to training
indices. excluded.csv lists rejected actors and contacts. tracked.csv lists surviving metrics-only
actors. controllable_counts.npy contains per-map counts for the sampler. Empty maps are omitted.
The runtime consumes drive_manifest.json automatically. Rebuild the view after any source changes.
