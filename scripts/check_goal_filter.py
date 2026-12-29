import os
import json
import numpy as np
from pufferlib.ocean.drive.drive import Drive

base = os.environ["OUT"]
exclusions = base + "/goal_exclusions.json"
fail_cars = base + "/goal_targets.npz"
cfg = json.load(open(exclusions))
blocked = {(m, s) for m, s, *_ in cfg["goal_occupancy"]}
with np.load(fail_cars) as d:
    kept = set(zip(d["original_map_id"], d["car_slot"]))
n = cfg["num_maps"]
assert all(cfg["masks"][str(m)] & (1 << s) for m, s in blocked)
assert not kept & blocked


def sample(pairs, limit):
    maps = sorted({int(m) for m, s in pairs})
    return {maps[i] for i in np.linspace(0, len(maps) - 1, min(limit, len(maps)), dtype=int)}


ids = sorted(sample(blocked, 42) | sample(kept, 18))
q = np.resize(np.array(ids + list(range(min(n, 2500))), np.int32), 4096)
e = Drive(
    dt=0.1,
    goal_radius=2.5,
    dynamics_model="delta_local",
    episode_length=110,
    control_mode="control_agents",
    map_dir=cfg["map_dir"],
    num_maps=n,
    exclusions_path=exclusions,
    fail_cars_path=fail_cars,
    hard_fraction=0.1 if kept else 0.0,
    hard_metrics_only=True,
    init_steps=0,
    early_collision_end=5,
    num_agents=2048,
    map_id_queue=q.copy(),
    async_resets=False,
    resample_frequency=0,
)
if e.mix_rate:
    assert set(e.mix_ids) == {m for m, s in kept}
e._build_map_id_queue = lambda _: q.copy()
for stage in ["init", "resample"]:
    if stage == "resample":
        e.resample_maps()
    slots = {(int(m), int(s)) for m, ss in zip(e.map_ids, e.original_slots) for s in ss}
    assert len(e.map_ids) > len(ids)
    assert not slots & blocked, slots & blocked
    assert {pair for pair in kept if pair[0] in ids} <= slots, kept - slots
    print(stage, len(kept), len(blocked), len(slots), flush=True)
e.close()
