"""Step the training Drive config and check sequential map loads.

Uses drive.ini env settings, with map selection set to sequential so the
precomputed controllable_counts.npy decides how many maps each resample opens.
"""

import time

import numpy as np

from pufferlib.ocean.drive.drive import Drive
from pufferlib.pufferl import load_config

STEPS = 100_000


def _contiguous(map_ids, num_maps):
    return all(b == (a + 1) % num_maps for a, b in zip(map_ids, map_ids[1:]))


def main():
    cfg = load_config("puffer_drive")["env"]
    cfg["map_sampling_strategy"] = "sequential"
    print(
        "train env settings: "
        f"num_agents={cfg['num_agents']} num_maps={cfg['num_maps']} "
        f"map_dir={cfg['map_dir']} control_mode={cfg['control_mode']} "
        f"init_mode={cfg['init_mode']} resample_frequency={cfg['resample_frequency']} "
        f"episode_length={cfg['episode_length']}",
        flush=True,
    )
    print("map_sampling_strategy overridden to sequential for this check", flush=True)

    env = Drive(**cfg)
    env.reset(seed=int(cfg.get("seed", 0) or 0))
    actions = np.zeros(env.actions.shape, dtype=env.actions.dtype)
    started = time.time()
    for step in range(1, STEPS + 1):
        env.step(actions)
        if step % 5000 == 0 or step == STEPS:
            print(
                f"step {step}/{STEPS} loads={len(env.map_load_log)} "
                f"elapsed={time.time() - started:.1f}s",
                flush=True,
            )

    budget = int(env.num_agents)
    log = env.map_load_log
    if len(log) < 2:
        raise SystemExit(f"expected a resample inside {STEPS} steps, got {len(log)} loads")

    for prev, rec in zip(log, log[1:]):
        if rec["opened"][0] != prev["next"] % env.num_maps:
            raise SystemExit(f"load {rec['load']} did not continue at {prev['next']}: {rec['opened'][:4]}")

    for rec in log:
        opened = rec["opened"]
        table = rec["table_agents"]
        actual = rec["opened_agents"]
        if opened != rec["queued"]:
            raise SystemExit(f"load {rec['load']} queue and opened maps differ")
        if not _contiguous(opened, env.num_maps):
            raise SystemExit(f"load {rec['load']} is not sequential: {opened[:8]}...")
        if rec["next"] % env.num_maps != (opened[-1] + 1) % env.num_maps:
            raise SystemExit(f"load {rec['load']} next cursor is {rec['next']}, last opened {opened[-1]}")
        if sum(table) < budget or sum(table) - table[-1] >= budget:
            raise SystemExit(f"load {rec['load']} table sum {sum(table)} does not stop on the budget")
        if sum(actual) != budget:
            raise SystemExit(f"load {rec['load']} opened {sum(actual)} agents, budget {budget}")
        if actual[-1] > table[-1]:
            raise SystemExit(f"load {rec['load']} opened more agents than the table on the last map")

    print(
        f"ok loads={len(log)} budget={budget} "
        f"first={log[0]['opened'][0]}..{log[0]['opened'][-1]} "
        f"last={log[-1]['opened'][0]}..{log[-1]['opened'][-1]} next={log[-1]['next']}",
        flush=True,
    )
    env.close()


if __name__ == "__main__":
    main()
