"""Find scenarios whose cars collide / go off-road within the first K steps at init_steps=0.

Two passes per map (no policy involved):
  replay : every car follows its expert log  -> collisions that are in the data itself
  still  : controlled cars hold still (noop) -> spawn overlaps / frozen-static contacts
A car is "early" if it collides (vehicle) within steps 1..K in either pass.

Output (npz): map_id, car_slot, first_coll_replay, first_coll_still, first_off_replay,
first_off_still (step index 1..H, 0 = never), plus per-map summary and exclude list.
"""
import argparse
import numpy as np
from pufferlib.ocean.drive.drive import Drive

NOOP = (25, 25, 63)  # delta_local center bins: dx=0, dy=0, dyaw=0


def run_pass(mode, map_dir, maps, horizon, budget):
    ctrl = "replay" if mode == "replay" else "policy"
    out = {}
    pos = 0
    while pos < len(maps):
        q = np.asarray(maps[pos:], dtype=np.int32)
        env = Drive(num_agents=budget, map_dir=map_dir, num_maps=int(maps.max()) + 1,
                    map_id_queue=q, control_mode="control_agents",
                    sdc_controller=ctrl, non_sdc_controller=ctrl,
                    init_steps=0, episode_length=110, dynamics_model="delta_local",
                    action_type="discrete", reward_goal=0.0, reward_vehicle_collision=-1.0,
                    reward_offroad_collision=-0.01, fix_rewards=True,
                    report_interval=10**9, resample_frequency=0, async_resets=False)
        env.reset()
        n = env.num_agents
        act = np.tile(np.asarray(NOOP, dtype=env.actions.dtype), (n, 1)).reshape(env.actions.shape)
        fc = np.zeros(n, np.int32)
        fo = np.zeros(n, np.int32)
        for t in range(1, horizon + 1):
            _, r, _, _, _ = env.step(act)
            r = np.asarray(r)
            coll = r <= -0.5
            off = np.isclose(r, -0.01) | np.isclose(r, -1.01)
            fc[(fc == 0) & coll] = t
            fo[(fo == 0) & off] = t
        offs = np.asarray(env.agent_offsets)
        mids = [int(m) for m in env.map_ids]
        # last env may be truncated by the agent budget -> redo it next batch
        keep = len(mids) - 1 if pos + len(mids) < len(maps) else len(mids)
        keep = max(keep, 1)
        for e in range(keep):
            a, b = offs[e], offs[e + 1]
            out[mids[e]] = (fc[a:b].copy(), fo[a:b].copy())
        env.close()
        pos += keep
        print(f"[{mode}] {pos}/{len(maps)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map_dir", default="/data/prdrive/binaries/training_80000")
    ap.add_argument("--num_maps", type=int, default=10000)
    ap.add_argument("--k", type=int, default=5, help="early window (steps)")
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--budget", type=int, default=4096)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    maps = np.arange(args.num_maps, dtype=np.int32)
    rep = run_pass("replay", args.map_dir, maps, args.horizon, args.budget)
    sti = run_pass("still", args.map_dir, maps, args.horizon, args.budget)
    rows = []
    for m in maps.tolist():
        if m not in rep or m not in sti:
            continue
        rc, ro = rep[m]
        sc, so = sti[m]
        n = min(len(rc), len(sc))
        for s in range(n):
            rows.append((m, s, rc[s], sc[s], ro[s], so[s]))
    arr = np.asarray(rows, dtype=np.int32)
    k = args.k
    early = ((arr[:, 2] > 0) & (arr[:, 2] <= k)) | ((arr[:, 3] > 0) & (arr[:, 3] <= k))
    early_maps = np.unique(arr[early, 0])
    out = args.out or f"{args.map_dir}/early_collision_k{k}.npz"
    np.savez(out, map_id=arr[:, 0], car_slot=arr[:, 1], first_coll_replay=arr[:, 2],
             first_coll_still=arr[:, 3], first_off_replay=arr[:, 4], first_off_still=arr[:, 5],
             early=early, exclude_map_ids=early_maps.astype(np.int32), k=k)
    n_cars = len(arr)
    print(f"cars={n_cars} maps={len(np.unique(arr[:,0]))}")
    for name, col in (("replay", 2), ("still", 3)):
        hit = (arr[:, col] > 0) & (arr[:, col] <= k)
        print(f"  {name:6s}: early-coll cars={hit.sum()} ({hit.mean():.2%})  maps={len(np.unique(arr[hit,0]))}")
    print(f"  union : cars={early.sum()} ({early.mean():.2%})  maps={len(early_maps)} ({len(early_maps)/len(np.unique(arr[:,0])):.2%})")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
