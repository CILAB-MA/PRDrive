# nuPlan → PRDrive

Tools for running nuPlan scenes (converted with [ScenarioMax](https://github.com/valeoai/ScenarioMax))
in PRDrive, including full-length scenes longer than WOMD's 91 steps.

## Pipeline

```
nuPlan .db logs + maps
  │ scenariomax-convert --target_format gpudrive          (own Python 3.10 env)
  ▼
GPUDrive JSON
  │ prepare_nuplan_json.py --length N                     (renumber ids, cut to N, reset goals)
  ▼
prepared JSON
  │ pufferlib/ocean/drive/drive.py --trajectory-length N  (JSON → map_XXX.bin)
  ▼
map binaries
  │ make_controllable_counts.py                           (controllable_counts.npy for batching)
  ▼
analysis/eval_per_scenario.py --sim-steps N-1
```

## Commands (full-length scenes, N = 201)

```bash
# 1. ScenarioMax (separate env with nuPlan support)
export NUPLAN_DATA_ROOT=<dir with nuPlan .db files>
export NUPLAN_MAPS_ROOT=<nuPlan maps dir>
scenariomax-convert --nuplan_src $NUPLAN_DATA_ROOT --dst <json_raw> --target_format gpudrive --num_workers 8

# 2. Prepare JSON (output folder must be <root>/<name> for drive.py --data-root)
python data_utils/nuplan/prepare_nuplan_json.py --src <json_raw> --dst <json_root>/nuplan_long --length 201

# 3. JSON -> binaries
python pufferlib/ocean/drive/drive.py --data-root <json_root> --output-root <bin_root> --trajectory-length 201

# 4. Count controllable agents
python data_utils/nuplan/make_controllable_counts.py --map-dir <bin_root>/nuplan_long

# 5. Evaluate with matching rollout length
python analysis/eval_per_scenario.py --checkpoint <ckpt.pt> --map-dir <bin_root>/nuplan_long \
    --num-maps <N maps> --mode self_play --sim-steps 200 --no-gif-failures --plot
```

For WOMD-length scenes use `--length 91`, the default `--trajectory-length` (91) and the
default `--sim-steps` (episode_length from drive.ini).

## Notes

- nuPlan ids can exceed 32-bit ints; without step 2 the converter fails on those scenes and the
  missing map numbers crash the loader.
- `make_controllable_counts.py --check-only` compares against an existing counts file
  (e.g. on WOMD binaries) to confirm the counting matches.
- PRDrive creates at most 32 agents per scene, only those valid at step 0, so dense nuPlan
  scenes are simplified.
- nuPlan raw data is 20 Hz; ScenarioMax downsamples to 10 Hz.
