"""Evaluate like eval_per_scenario.py and save a FULL video of every failed map.

"Full" = the simulator's own renderer (FULL_SIM_STATE): every car (policy, parked/static,
log-replayed), pedestrians, cyclists, lanes, road edges and goals -- everything in the scene.

How it gets the EXACT failed episode (not a new random one):
  pass 1  run a batch of maps with a fixed random seed -> find the failed maps
  pass 2  for each failed map, run the SAME batch again with the SAME seed, rendering that map
          -> same random numbers -> same actions -> same episode.
  Each replay is checked against pass 1 (score / collisions / return must match).
  Videos that did not match are marked __MISMATCH in their name and in videos_index.csv.

Needs Xvfb + ffmpeg in the container (apt-get install -y xvfb ffmpeg).
Does not change any existing file. Writes only to --result-dir.

Works with both the old and the new (cilab/main PR #11) per_scenario.py.

Safety-critical scenes (--json-dir): the adversarial car is drawn RED in the simulator video
  (sets PRDRIVE_HIGHLIGHT_AGENT to the scene's metadata["adversarial_index"]; drive.h reads it when rendering).
  --json-dir must be the prepared JSON folder the .bin files were made from (map N = N-th JSON).

Examples (inside the container, from /workspace):
    # full-length nuPlan maps (201 steps): record 200 steps
    python analysis/record_failures_video.py \
        --checkpoint /data/prdrive/experiments/1202/maxmc_10k_v4/puffer_drive_1ytny3sf.pt \
        --map-dir <bin dir>/nuplan_long --num-maps 594 --steps 200 --device cpu \
        --result-dir <result dir>
    # safety-critical scenes, log replay, adversarial car red in the videos
    python analysis/record_failures_video.py --checkpoint <ckpt.pt> --map-dir <bin dir>/sc_gen \
        --num-maps 96 --mode human_replay --steps 100 --maps 18,20,48 \
        --json-dir <prepared json dir>/sc_gen --result-dir <result dir>
    # only some maps, pedestrians/cyclists replaying their logs
    python analysis/record_failures_video.py --checkpoint <ckpt.pt> --map-dir <dir> --num-maps <N> \
        --steps 200 --maps 12,40,77 --ped-replay --result-dir /workspace/results/test_videos
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from eval_per_scenario import ENV_NAME, _ckpt_stem, _load_config, _tag_logs, find_checkpoints
from per_scenario import DEFAULT_TRAIN_MAP_DIR, PerScenarioEvaluator, _controllable_counts, _safe_name

try:  # these helpers were removed from per_scenario.py in the newer code; keep our own copies
    from per_scenario import _find_mp4, _start_headless_display, _stop_headless_display
except ImportError:
    def _find_mp4(directory, scenario_id):
        exact = os.path.join(directory, f"{scenario_id}.mp4")
        if os.path.isfile(exact):
            return exact
        matches = [os.path.join(directory, n) for n in os.listdir(directory) if n.endswith(".mp4")]
        return matches[0] if len(matches) == 1 else None

    def _start_headless_display():
        """The simulator's renderer needs an X server; start a virtual one (Xvfb)."""
        xvfb = shutil.which("Xvfb")
        if xvfb is None:
            raise RuntimeError("Xvfb not found; apt-get install -y xvfb")
        prev = os.environ.get("DISPLAY")
        num = 100 + (os.getpid() % 900)
        proc = subprocess.Popen(
            [xvfb, f":{num}", "-screen", "0", "1920x1080x24", "+extension", "GLX", "-ac", "-noreset"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        for _ in range(40):
            if os.path.exists(f"/tmp/.X{num}-lock") or proc.poll() is not None:
                break
            time.sleep(0.1)
        time.sleep(0.2)
        if proc.poll() is not None:
            raise RuntimeError(f"Xvfb failed to start on :{num}")
        os.environ["DISPLAY"] = f":{num}"
        print(f"  headless display :{num} (was {prev!r})")
        return {"proc": proc, "prev_display": prev}

    def _stop_headless_display(state):
        if not state:
            return
        proc = state["proc"]
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
        if state["prev_display"] is None:
            os.environ.pop("DISPLAY", None)
        else:
            os.environ["DISPLAY"] = state["prev_display"]
from pufferlib import pufferl
from pufferlib.ocean.benchmark.structure import classify_structure

FAILED_CATEGORIES = ("localized_failure", "globally_difficult", "many_fail")
MATCH_KEYS = ("score", "collision_rate", "offroad_rate", "episode_return")


def same_episode(a, b, tol=1e-5):
    """Did the replay produce the same result as pass 1?"""
    if not a or not b:
        return False
    return all(abs(float(a.get(k, 0) or 0) - float(b.get(k, 0) or 0)) <= tol for k in MATCH_KEYS)


def batches_for_maps(map_dir, map_ids, max_agents):
    """Split a chosen list of map ids into batches of at most max_agents agents."""
    counts = _controllable_counts(map_dir, max(map_ids) + 1)
    groups, cur, total = [], [], 0
    for m in map_ids:
        c = int(counts[m]) if counts is not None else 1
        if cur and total + c > max_agents:
            groups.append(cur)
            cur, total = [], 0
        cur.append(m)
        total += c
    if cur:
        groups.append(cur)
    return [np.array(g, dtype=np.int32) for g in groups]


def write_index(rows, result_dir):
    """Rewrite videos_index.csv after every video, so a crash keeps the list."""
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(result_dir, "videos_index.csv"), index=False)


def run_batch(evaluator, policy, env, mode, seed):
    """Pass 1: normal evaluation rollout of one batch, with a fixed seed."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if mode == "human_replay":
        evaluator.hr_env = env
    else:
        evaluator.sp_env = env
    try:
        return evaluator.rollout(policy, mode=mode)  # mentor's rollout, adds map_id / env_idx / mode
    finally:
        evaluator.hr_env = evaluator.sp_env = None


def replay_and_render(evaluator, policy, load_env_fn, mode, map_ids, env_idx, seed, tmp_dir):
    """Pass 2: re-run the same batch with the same seed and render one map with the simulator."""
    cfg = evaluator.config_for_batch(mode, map_ids, render=True)  # render_mode = headless video
    env = load_env_fn(cfg)
    old_cwd = os.getcwd()
    os.chdir(tmp_dir)  # the simulator writes <scenario_id>.mp4 into the current folder
    try:
        torch.manual_seed(seed)
        np.random.seed(seed)
        logs = evaluator._run_rollout(policy, env, mode, render_env_idx=env_idx, per_env_logs=True)
        try:
            env.driver_env.stop_recorder(env_idx)  # flush the video file
        except Exception:
            pass
        replay_log = logs[env_idx] if logs and env_idx < len(logs) else None
    finally:
        os.chdir(old_cwd)
        env.close()
    return replay_log


def parse_args():
    p = argparse.ArgumentParser(description="Eval + full simulator video of every failed map")
    p.add_argument("--exp-name", default=None)
    p.add_argument("--checkpoint", default=None, help="one .pt instead of all seeds")
    p.add_argument("--max-seeds", type=int, default=None, help="only the first N seed checkpoints")
    p.add_argument("--map-dir", default=DEFAULT_TRAIN_MAP_DIR)
    p.add_argument("--num-maps", type=int, default=10000)
    p.add_argument("--max-agents", type=int, default=2048)
    p.add_argument("--mode", default="self_play", choices=["self_play", "human_replay", "both"])
    p.add_argument("--steps", type=int, default=90,
                   help="sim steps per rollout (90 for 91-step maps, 200 for 201-step maps)")
    p.add_argument("--categories", default=",".join(FAILED_CATEGORIES), help="comma-separated")
    p.add_argument("--max-videos", type=int, default=100000, help="max videos per seed")
    p.add_argument("--seed", type=int, default=0, help="base random seed (batch b uses seed + b)")
    p.add_argument("--result-dir", default=None)
    p.add_argument("--device", default="cpu", help="cpu recommended: replays are exactly repeatable")
    p.add_argument("--maps", default=None,
                   help="only these map ids: '12,40,77' or a text file with one id per line")
    p.add_argument("--ped-replay", action="store_true",
                   help="pedestrians and cyclists follow their recorded paths (not the policy)")
    p.add_argument("--json-dir", default=None,
                   help="safety-critical scenes: prepared JSON folder of these maps -> draw the adversarial "
                        "car red in the videos")
    return p.parse_args()


def main():
    a = parse_args()
    for tool in ("ffmpeg", "Xvfb"):
        if shutil.which(tool) is None:
            raise SystemExit(f"{tool} not found. In the container run: apt-get install -y xvfb ffmpeg")

    checkpoints = find_checkpoints(a.exp_name, a.checkpoint)
    if a.max_seeds:
        checkpoints = checkpoints[: a.max_seeds]
    result_dir = a.result_dir or os.path.join("/workspace/results", (a.exp_name or "ckpt") + "_rec")
    os.makedirs(result_dir, exist_ok=True)
    categories = tuple(c.strip() for c in a.categories.split(",") if c.strip())
    modes = ["human_replay", "self_play"] if a.mode == "both" else [a.mode]

    config = _load_config()
    config["train"]["device"] = a.device
    config["load_id"] = None
    config["env"]["map_dir"] = a.map_dir

    evaluator = PerScenarioEvaluator(config, map_dir=a.map_dir, num_maps=a.num_maps)
    evaluator.sim_steps = int(a.steps)
    for cfg in (evaluator.sp_eval_config, evaluator.hr_eval_config):
        # the episode must be long enough for the requested steps (newer code fixes it at creation)
        cfg["env"]["episode_length"] = max(int(cfg["env"].get("episode_length") or 0), int(a.steps) + 1)
        if a.ped_replay:
            cfg["env"]["non_vehicle_controller"] = "replay"
    if a.ped_replay:
        print("pedestrians/cyclists: replaying recorded paths")
    chosen = None
    if a.maps:
        text = open(a.maps).read() if os.path.isfile(a.maps) else a.maps
        chosen = sorted({int(x) for x in text.replace("\n", ",").split(",") if x.strip()})
        print(f"only {len(chosen)} chosen maps")
    load_env_fn = lambda cfg: pufferl.load_env(ENV_NAME, cfg)
    json_files = None
    if a.json_dir:
        import glob
        json_files = sorted(glob.glob(os.path.join(a.json_dir, "*.json")))
        print(f"adversarial cars red, from {len(json_files)} JSON files in {a.json_dir}")

    print(f"checkpoints: {len(checkpoints)}  maps: {a.num_maps}  modes: {modes}  steps: {a.steps}")
    print(f"videos for: {categories}  -> {result_dir}")

    display = _start_headless_display()
    tmp_dir = tempfile.mkdtemp(prefix="rec_", dir=result_dir)
    os.symlink(os.path.abspath("resources"), os.path.join(tmp_dir, "resources"))
    index = []
    try:
        for ckpt in checkpoints:
            stem = _ckpt_stem(ckpt)
            print(f"\n--- {stem} ---")
            config["load_model_path"] = ckpt
            evaluator.self_play_stats = None
            evaluator.human_replay_stats = None
            ckpt_dir = os.path.join(result_dir, stem)
            left = a.max_videos
            policy = None

            for mode in modes:
                if chosen:
                    batches = batches_for_maps(evaluator.map_dir, chosen, a.max_agents)
                else:
                    batches = evaluator.map_batches(mode, max_agents=a.max_agents)
                print(f"  {mode}: {len(batches)} batches")
                for b, map_ids in enumerate(batches, start=1):
                    seed = a.seed + b
                    env = load_env_fn(evaluator.config_for_batch(mode, map_ids))
                    if policy is None:
                        policy = pufferl.load_policy(config, env, ENV_NAME)
                        policy.eval()
                    try:
                        logs = run_batch(evaluator, policy, env, mode, seed) or []
                    finally:
                        env.close()

                    # which maps of this batch failed?
                    failed = []
                    for log in logs:
                        if not log:
                            continue
                        log["category"] = classify_structure(log, max_localized_cars=evaluator.max_localized_cars)
                        if log["category"] in categories:
                            failed.append(log)

                    made = 0
                    for log in failed:
                        if left <= 0:
                            break
                        env_idx = int(log["env_idx"])
                        if json_files:  # draw the adversarial car red in the simulator video
                            import json as _json
                            _adv = _json.load(open(json_files[int(log["map_id"])]))["metadata"].get("adversarial_index", -1)
                            os.environ["PRDRIVE_HIGHLIGHT_AGENT"] = str(_adv if _adv is not None else -1)
                        replay = replay_and_render(evaluator, policy, load_env_fn, mode, map_ids,
                                                   env_idx, seed, tmp_dir)
                        match = same_episode(log, replay)
                        mp4 = _find_mp4(tmp_dir, log.get("scenario_id", ""))
                        if mp4 is None:
                            print(f"    warning: no video for map {log['map_id']}")
                            continue
                        sub = os.path.join(ckpt_dir, "videos", mode, log["category"])
                        os.makedirs(sub, exist_ok=True)
                        name = (f"{stem}__map_{int(log['map_id']):05d}__{_safe_name(log.get('scenario_id', ''))}"
                                f"__score_{float(log.get('score', 0)):.2f}{'' if match else '__MISMATCH'}.mp4")
                        dest = os.path.join(sub, name)
                        shutil.move(mp4, dest)
                        extra = {}
                        for f in os.listdir(tmp_dir):  # clean leftover videos, keep the resources link
                            if f.endswith(".mp4"):
                                os.remove(os.path.join(tmp_dir, f))
                        index.append({"seed": stem, "batch": b, "batch_seed": seed, "exact_replay": match,
                                      **{k: log.get(k) for k in ("mode", "map_id", "scenario_id", "n", "score",
                                                                   "collision_rate", "at_fault_collision_rate",
                                                                   "offroad_rate", "episode_return", "category")},
                                      "video": dest, **extra})
                        write_index(index, result_dir)
                        made += 1
                        left -= 1

                    print(f"    batch {b}/{len(batches)}  maps {int(map_ids[0])}-{int(map_ids[-1])}  "
                          f"scenes={len(logs)}  failed={len(failed)}  videos={made}")

            _tag_logs(evaluator.self_play_stats, ckpt, a.exp_name)
            _tag_logs(evaluator.human_replay_stats, ckpt, a.exp_name)
            paths = evaluator.save(ckpt_dir)  # same per_scenario.csv / map_log.jsonl as the normal eval
            print(f"  wrote {paths['n_scenarios']} scenarios -> {paths['csv']}")
    finally:
        _stop_headless_display(display)
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if index:
        df = pd.DataFrame(index).sort_values(["seed", "category", "score"])
        df.to_csv(os.path.join(result_dir, "videos_index.csv"), index=False)
        print(f"\n{len(df)} videos -> {os.path.join(result_dir, 'videos_index.csv')}")
        print(df.groupby(["seed", "category"]).size().unstack(fill_value=0).to_string())
        bad = int((~df["exact_replay"]).sum())
        print(f"exact replays: {len(df) - bad}/{len(df)}" + (f"  ({bad} marked __MISMATCH)" if bad else ""))
    else:
        print("\nno failed maps recorded")


if __name__ == "__main__":
    main()