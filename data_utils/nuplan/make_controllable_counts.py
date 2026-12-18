"""Write controllable_counts.npy (policy agents per map) for a folder of map_XXX.bin files.

The per-scenario evaluation needs this file to pack maps into batches. Counting is done by the
simulator's own C code (binding.shared -> set_active_agents) with the self-play eval settings
(control_mode = control_agents), so the rules are not re-implemented here.

Usage (from the repo root, after building PRDrive):
    python data_utils/nuplan/make_controllable_counts.py --map-dir <dir with map_XXX.bin>
    # check against an existing counts file first (read-only):
    python data_utils/nuplan/make_controllable_counts.py --map-dir <dir> --num-maps 200 --check-only
"""
import argparse
import glob
import os
import re

import numpy as np

from pufferlib.ocean.drive import binding

MAX_AGENTS_PER_MAP = 32  # MAX_AGENTS in drive.h


def count_maps(map_dir, num_maps):
    # Walk maps 0..N-1 in order with an agent budget above any possible total, so C consumes the
    # whole queue; afterwards it falls back to random maps (warning printed), which are ignored.
    offsets, map_ids, _ = binding.shared(
        map_dir=map_dir,
        num_agents=MAX_AGENTS_PER_MAP * num_maps + 1,
        num_maps=num_maps,
        init_mode=0,               # create_all_valid
        control_mode=1,            # control_agents
        sdc_controller=1,          # policy
        non_sdc_controller=1,      # policy
        non_vehicle_controller=1,  # policy ("auto" resolves to policy)
        init_steps=0,
        goal_behavior=0,
        goal_target_distance=30.0,
        max_controlled_agents=32,
        seed=0,
        map_id_queue=np.arange(num_maps, dtype=np.int32),
    )
    counts = np.zeros(num_maps, dtype=np.int32)
    k = 0
    for j in range(num_maps):  # maps with 0 agents are skipped by C and never appear
        if k < len(map_ids) and int(map_ids[k]) == j:
            counts[j] = int(offsets[k + 1]) - int(offsets[k])
            k += 1
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map-dir", required=True)
    ap.add_argument("--num-maps", type=int, default=None, help="default: all map_*.bin in the folder")
    ap.add_argument("--check-only", action="store_true", help="compare with the existing file, do not write")
    a = ap.parse_args()

    n_files = len([f for f in glob.glob(os.path.join(a.map_dir, "map_*.bin")) if re.search(r"map_\d+\.bin$", f)])
    num_maps = a.num_maps or n_files
    if num_maps == 0:
        raise SystemExit(f"no map_*.bin in {a.map_dir}")

    counts = count_maps(a.map_dir, num_maps)
    print(f"maps: {num_maps}  agents: {int(counts.sum())}  per map min/mean/max: "
          f"{counts.min()}/{counts.mean():.1f}/{counts.max()}  maps with 0 agents: {int((counts == 0).sum())}")

    path = os.path.join(a.map_dir, "controllable_counts.npy")
    if a.check_only:
        if not os.path.isfile(path):
            raise SystemExit(f"no existing {path} to compare with")
        old = np.load(path)[:num_maps]
        same = int((old == counts).sum())
        print(f"matches existing file: {same}/{num_maps}")
        if same != num_maps:
            bad = np.where(old != counts)[0][:10]
            print("first differences (map, existing, ours):", [(int(i), int(old[i]), int(counts[i])) for i in bad])
        return
    np.save(path, counts)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
