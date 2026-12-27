"""Uniform vs PLR suite: hard-set construction and evaluation driver.

  hardset  Fixed hard sets from a reference policy's existing results (default:
           the earlier uniform_10k runs, which are independent of the suite).
           Writes hard ids and symlinked map subsets for the large WOMD pools.
  eval     Final checkpoints on every benchmark, plus every model_*.pt on the
           hard subsets (hard-set solve rate over training).

  python evaluation/plr_suite.py hardset
  python evaluation/plr_suite.py eval --gpus 0 1 --jobs-per-gpu 2
  python evaluation/plr_suite.py eval --stage final --benches womd_hr nuplan_hr --dry-run

Results: /data/prdrive/results/<suite>/<method>/<bench>[_track]/<ckpt>/map_log.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import queue
import re
import subprocess
import sys
import threading
from collections import defaultdict

import numpy as np

EXP_ROOT = "/data/prdrive/experiments"
RESULT_ROOT = "/data/prdrive/results"
BIN_ROOT = "/data/prdrive/binaries"
RUN_RE = re.compile(r"puffer_drive_[a-z0-9]{8}")
METHODS = ("uniform", "maxmc_mean", "learn_mean", "learn_cvar", "racgen_mean", "racgen_cvar")
LABELS = {
    "uniform": "Uniform",
    "maxmc_mean": "MaxMC-mean",
    "learn_mean": "Learn-mean",
    "learn_cvar": "Learn-CVaR",
    "racgen_mean": "RACGen-mean",
    "racgen_cvar": "RACGen-CVaR",
}

# name: (mode, map_dir, num_maps, sim_steps, n_episodes, reference result dir, track subset)
# track subset: "hard" = symlinked subset of reference-hard maps, "full" = whole pool
# (small pools), None = final checkpoints only.
BENCHES = {
    "womd_zs": ("self_play", "validation", 10000, None, 1, "uniform_10k_eval_zs", "hard"),
    "womd_hr": ("human_replay", "validation", 10000, None, 1, "uniform_10k_eval_hr", "hard"),
    "nuplan_zs": ("self_play", "nuplan_mini_clean", 210, 149, 3, "uniform_10k_eval_nuplan_clean_zs", "full"),
    "nuplan_hr": ("human_replay", "nuplan_mini_hr_clean", 203, 149, 3, "uniform_10k_eval_nuplan_clean_hr", "full"),
    "sc_hr": ("human_replay", "sc_gen_reorder", 96, 100, 3, "uniform_10k_eval_screorder_hr", "full"),
    "train_zs": ("self_play", "training_80000", 10000, None, 1, None, None),
}
DEFAULT_BENCHES = ("womd_zs", "womd_hr", "nuplan_zs", "nuplan_hr", "sc_hr")


def load_map_logs(result_dir, final_only=False):
    """Rows from every <ckpt>/map_log.jsonl under result_dir."""
    rows = []
    for path in sorted(glob.glob(os.path.join(result_dir, "*", "map_log.jsonl"))):
        with open(path) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    if final_only:
        rows = [r for r in rows if int(r.get("epoch", -1)) < 0]
    return rows


def run_of(row):
    """Training run (puffer_drive_<id>) of a map_log row; run_id holds the exp name."""
    m = RUN_RE.search(str(row.get("checkpoint_path") or row.get("checkpoint") or ""))
    return m.group(0) if m else str(row.get("checkpoint"))


def per_map(rows):
    """{(run, epoch): {map_id: dict(score, n, coll, off)}} with n-weighted merges
    (self-play logs split large maps over several env rows)."""
    acc = defaultdict(lambda: defaultdict(lambda: np.zeros(4)))
    for r in rows:
        n = float(r.get("n", 1.0)) or 1.0
        a = acc[(run_of(r), int(r.get("epoch", -1)))][int(r["map_id"])]
        a += [n * float(r["score"]), n, n * float(r.get("collision_rate", 0.0)), n * float(r.get("offroad_rate", 0.0))]
    out = {}
    for key, maps in acc.items():
        out[key] = {
            m: {"score": v[0] / v[1], "n": v[1], "coll": v[2] / v[1], "off": v[3] / v[1]} for m, v in maps.items()
        }
    return out


def hard_ids_from_reference(result_dir, mode):
    """Maps where some controlled car fails in at least half of the reference seeds
    (same rule as the failure heatmaps)."""
    runs = per_map(load_map_logs(result_dir))
    if not runs:
        raise SystemExit(f"no reference logs in {result_dir}")
    maps = sorted(set().union(*[set(v) for v in runs.values()]))
    fail = np.zeros(len(maps))
    for v in runs.values():
        fail += np.array([v.get(m, {"score": 1.0})["score"] < 1.0 - 1e-6 for m in maps])
    fail /= len(runs)
    return [m for m, f in zip(maps, fail) if f >= 0.5], len(maps), len(runs)


def make_subset(src, ids, dst):
    os.makedirs(dst, exist_ok=True)
    for p in glob.glob(os.path.join(dst, "map_*.bin")):
        os.unlink(p)
    counts = np.load(os.path.join(src, "controllable_counts.npy"))
    for new, old in enumerate(ids):
        os.symlink(os.path.join(src, f"map_{old:03d}.bin"), os.path.join(dst, f"map_{new:03d}.bin"))
    np.save(os.path.join(dst, "controllable_counts.npy"), counts[np.asarray(ids, dtype=np.int64)])
    with open(os.path.join(dst, "id_map.json"), "w") as f:
        json.dump({"source": src, "orig_ids": [int(i) for i in ids]}, f)


def cmd_hardset(args):
    root = os.path.join(RESULT_ROOT, args.suite)
    os.makedirs(root, exist_ok=True)
    meta = {}
    for name in args.benches:
        mode, map_dir, num_maps, _, _, ref, track = BENCHES[name]
        if ref is None:
            continue
        ids, n_maps, n_runs = hard_ids_from_reference(os.path.join(RESULT_ROOT, ref), mode)
        entry = {"reference": ref, "ref_runs": n_runs, "maps": n_maps, "hard_ids": ids}
        if track == "hard":
            dst = os.path.join(BIN_ROOT, f"{args.suite}_hard", name)
            make_subset(os.path.join(BIN_ROOT, map_dir), ids, dst)
            entry["subset_dir"] = dst
        meta[name] = entry
        print(f"{name:10s} ref={ref} seeds={n_runs} hard={len(ids)}/{n_maps}")
    with open(os.path.join(root, "hardsets.json"), "w") as f:
        json.dump(meta, f)
    print(f"wrote {root}/hardsets.json")


def _tasks(args):
    root = os.path.join(RESULT_ROOT, args.suite)
    hard = {}
    if os.path.isfile(os.path.join(root, "hardsets.json")):
        with open(os.path.join(root, "hardsets.json")) as f:
            hard = json.load(f)
    tasks = []
    for m in args.methods:
        exp = f"{args.suite}_{m}"
        if not glob.glob(os.path.join(EXP_ROOT, exp, "*.pt")):
            print(f"skip {exp}: no final checkpoints yet", file=sys.stderr)
            continue
        for b in args.benches:
            mode, map_dir, num_maps, sim, eps, _, track = BENCHES[b]
            base = ["analysis/eval_per_scenario.py", "--exp-name", exp, "--mode", mode, "--no-gif-failures",
                    "--n-episodes", str(args.n_episodes or eps)]
            if sim:
                base += ["--sim-steps", str(sim)]
            if args.stage in ("final", "all"):
                tasks.append((f"{m}/{b}", base + ["--map-dir", os.path.join(BIN_ROOT, map_dir),
                              "--num-maps", str(num_maps), "--result-dir", os.path.join(root, m, b)]))
            if args.stage in ("track", "all") and track:
                if track == "hard":
                    if b not in hard:
                        print(f"skip {b} track: run `hardset` first", file=sys.stderr)
                        continue
                    tdir, tnum = hard[b]["subset_dir"], len(hard[b]["hard_ids"])
                else:
                    tdir, tnum = os.path.join(BIN_ROOT, map_dir), num_maps
                tasks.append((f"{m}/{b}_track", base + ["--map-dir", tdir, "--num-maps", str(tnum),
                              "--all-checkpoints", "--result-dir", os.path.join(root, m, f"{b}_track")]))
    return tasks


def cmd_eval(args):
    tasks = _tasks(args)
    py = os.path.join(os.getcwd(), ".venv/bin/python")
    py = py if os.path.isfile(py) else sys.executable
    if args.dry_run:
        for name, cmd in tasks:
            print(name, ":", py, " ".join(cmd))
        return
    log_dir = os.path.join(RESULT_ROOT, args.suite, "logs")
    os.makedirs(log_dir, exist_ok=True)
    q = queue.Queue()
    for t in tasks:
        q.put(t)

    def worker(gpu):
        while True:
            try:
                name, cmd = q.get_nowait()
            except queue.Empty:
                return
            log = os.path.join(log_dir, name.replace("/", "__") + ".log")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
            with open(log, "a") as f:
                rc = subprocess.call([py] + cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
            print(f"{'done' if rc == 0 else 'FAIL'} gpu{gpu} {name} (log {log})", flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in args.gpus for _ in range(args.jobs_per_gpu)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["hardset", "eval"])
    p.add_argument("--suite", default=os.environ.get("SUITE", "plrsuite"))
    p.add_argument("--methods", nargs="+", default=list(METHODS))
    p.add_argument("--benches", nargs="+", default=list(DEFAULT_BENCHES), choices=list(BENCHES))
    p.add_argument("--stage", default="all", choices=["final", "track", "all"])
    p.add_argument("--n-episodes", type=int, default=None, help="Override the per-bench episode count")
    p.add_argument("--gpus", nargs="+", default=["0", "1"])
    p.add_argument("--jobs-per-gpu", type=int, default=2)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    {"hardset": cmd_hardset, "eval": cmd_eval}[args.command](args)


if __name__ == "__main__":
    main()
