"""Score against the number of training maps for scripts/train_uniform_scaling.sh.

usage: summarize_uniform_scaling.py RESULT_DIR

Human replay keeps only maps whose ego goal is at least 2.5 m away at the start (hr_sdc.csv).
"""

import os
import sys

import numpy as np
import pandas as pd

RESULTS = "/data/prdrive/results"
HR_GOALS = f"{RESULTS}/hr_sdc.csv"
METRICS = {"score": "score", "coll": "collision_rate", "offroad": "offroad_rate"}
SIZES = [100, 1000, 10000, 20000, 40000, 80000]
SEEDS = [11, 3, 42]


def main(root):
    goals = pd.read_csv(HR_GOALS)
    skip = set(goals.loc[goals["goal0"] < 2.5, "map_id"])
    for mode, title in (("cleanzs", "clean zero-shot self-play"), ("hr", "human replay, ego goal >= 2.5 m")):
        print(f"\n{title} (%)")
        print(f"{'maps':>6} {'seeds':>8} " + " ".join(f"{m:>15}" for m in METRICS) + "   score per seed")
        for n in SIZES:
            base = f"{RESULTS}/siljs_10k/uniform" if n == 10000 else f"{root}/{n}"  # 10000: finished earlier
            rows, seeds = [], []
            for s in SEEDS:
                path = f"{base}_s{s}_{mode}"
                if not os.path.exists(f"{path}/DONE"):
                    continue
                d = pd.read_csv(f"{path}/per_scenario.csv")
                if mode == "hr":
                    d = d[~d["map_id"].isin(skip)]
                rows.append([100 * np.average(d[c], weights=d["n"]) for c in METRICS.values()])
                seeds.append(s)
            if not rows:
                print(f"{n:>6}        -")
                continue
            a = np.array(rows)
            sd = a.std(0, ddof=1) if len(a) > 1 else np.full(a.shape[1], np.nan)
            print(f"{n:>6} {','.join(map(str, seeds)):>8} " + " ".join(f"{m:7.2f} ± {e:5.2f}" for m, e in zip(a.mean(0), sd))
                  + "   " + " / ".join(f"{x:.2f}" for x in a[:, 0]))


if __name__ == "__main__":
    main(sys.argv[1])
