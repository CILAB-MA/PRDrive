# Safety-critical scenes (JARD) → PRDrive

Tools to run the JARD safety-critical nuPlan scenes (`.pt` files in nuPlan conventions, see the README
that comes with them) in PRDrive, evaluate a policy in log replay, and visualize failures.

- **Cars** come from the `.pt` (`agents` = generated scene, `log_agents` = original nuPlan log).
- **Roads** are built by ScenarioMax from the nuPlan map at the scene's position, so they match nuPlan
  scenes converted with `scenariomax-convert` (lanes, road lines, road edges, crosswalks).
- **Ego**: `sdc_track_index` = the reactive vehicle's row (`agent_R` in `results.csv`); the adversarial
  vehicle keeps its row (`agent_A`) and is saved as `metadata["adversarial_index"]`.
- **Time**: 21 steps at 0.5 s are filled in to PRDrive's 0.1 s steps (straight lines) → 101 steps.

## Pipeline

```bash
# 1) export .pt -> .pkl (PRDrive env, needs torch)
python data_utils/safety_critical/sc_to_gpudrive_smax.py export \
    --src <jard_ttc_samples_nuplan_t0_r0> --dst <export dir>

# 2) build GPUDrive JSON with ScenarioMax roads (ScenarioMax env with nuplan-devkit)
python data_utils/safety_critical/sc_to_gpudrive_smax.py build --src <export dir> \
    --dst <json root>/sc_gen --which agents --maps-root <nuplan maps root>

# 3) prepare, convert, counts (as for nuPlan, 101 steps)
python data_utils/nuplan/prepare_nuplan_json.py --src <json root>/sc_gen --dst <ready root>/sc_gen --length 101
python pufferlib/ocean/drive/drive.py --data-root <ready root> --output-root <bin root> --trajectory-length 101
python data_utils/nuplan/make_controllable_counts.py --map-dir <bin root>/sc_gen

# 4) eval in log replay (the policy drives only the reactive car)
python analysis/eval_per_scenario.py --checkpoint <ckpt.pt> --map-dir <bin root>/sc_gen \
    --num-maps 96 --mode human_replay --sim-steps 100 --no-gif-failures --device cpu --result-dir <results>

# 5) videos of failures, adversarial car red in the simulator video
python analysis/record_failures_video.py --checkpoint <ckpt.pt> --map-dir <bin root>/sc_gen \
    --num-maps 96 --mode human_replay --steps 100 --json-dir <ready root>/sc_gen \
    --device cpu --result-dir <video dir>
```

## Notes

- **Red adversarial car in videos**: `record_failures_video.py --json-dir` sets `PRDRIVE_HIGHLIGHT_AGENT`
  to the adversarial index; `drive.h` draws that entity red. Without the variable rendering is unchanged.
  Rebuild after pulling: `python setup.py build_ext --inplace --force`.
- **32-agent limit**: PRDrive creates the ego first, then other cars in row order up to 32. In a few
  scenes the adversarial row is high and it is not created; `build --reorder` puts the adversarial car
  second and the others by distance (the ego index then stays the reactive car, the adversarial index changes).
- **Randomness**: `eval_per_scenario.py` samples actions without a fixed seed, so failure counts vary a
  little between runs; `record_failures_video.py` fixes its seed (`--seed`) and replays exactly.
- `build` writes `index.csv` per folder: `sdc_track_index`, `reactive_row`, `adversarial_index`,
  `adversarial_row`, `index_equals_row`, road types.
