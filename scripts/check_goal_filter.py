import os
import json
import numpy as np
from pufferlib.ocean.drive.drive import Drive

base = os.environ["OUT"]
os.environ.update(
    DRIVE_EXCLUSIONS=base + "/goal_exclusions.json",
    FAIL_CARS_PATH=base + "/goal_targets.npz",
    DRIVE_METRICS_ONLY="1",
    DRIVE_HARD_FRACTION="0.1",
)
cfg = json.load(open(os.environ["DRIVE_EXCLUSIONS"]))
blocked = {(m, s) for m, s, *_ in cfg["goal_occupancy"]}
with np.load(os.environ["FAIL_CARS_PATH"]) as d:
    kept = set(zip(d["original_map_id"], d["car_slot"]))
n = cfg["num_maps"]
assert all(cfg["masks"][str(m)] & (1 << s) for m, s in blocked)
assert not kept & blocked
if not kept:
    os.environ["DRIVE_HARD_FRACTION"] = "0"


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
