
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))

METRICS = (
    ("score", "mean score", False, "#4daf4a"),
    ("episode_return", "mean episode return", False, "#444444"),
    ("collision_rate", "vehicle collision (%)", True, "#6a3d9a"),
    ("offroad_rate", "off-road (%)", True, "#e07b39"),
)


def load_logs(result_dir):
    paths = sorted(glob.glob(os.path.join(result_dir, "puffer_drive_*", "map_log.jsonl")))
    if not paths:
        paths = [os.path.join(result_dir, "map_log.jsonl")]
    rows = []
    for path in paths:
        if not os.path.isfile(path):
            continue
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                log = json.loads(line)
                if float(log.get("n", 0) or 0) <= 0:
                    continue
                rows.append(log)
    if not rows:
        raise SystemExit(f"no map logs under {result_dir}")
    return rows


def checkpoint_frame(logs):
    records = []
    for log in logs:
        records.append(
            {
                "run_id": log.get("run_id") or log.get("checkpoint") or "run",
                "epoch": int(log.get("epoch") if log.get("epoch") not in (None, "", -1) else -1),
                "mode": log.get("mode", "human_replay"),
                "score": float(log.get("score", np.nan)),
                "collision_rate": float(log.get("collision_rate", np.nan)),
                "offroad_rate": float(log.get("offroad_rate", np.nan)),
                "episode_return": float(log.get("episode_return", np.nan)),
            }
        )
    raw = pd.DataFrame(records)
    grouped = []
    for (run_id, epoch, mode), part in raw.groupby(["run_id", "epoch", "mode"], sort=True):
        grouped.append(
            {
                "run_id": run_id,
                "epoch": int(epoch),
                "mode": mode,
                "n": float(len(part)),
                "score": float(part["score"].mean()),
                "collision_rate": float(part["collision_rate"].mean()),
                "offroad_rate": float(part["offroad_rate"].mean()),
                "episode_return": float(part["episode_return"].mean()),
            }
        )
    return pd.DataFrame(grouped).sort_values(["mode", "run_id", "epoch"])


def seed_summary(df):
    rows = []
    for (mode, epoch), part in df.groupby(["mode", "epoch"], sort=True):
        row = {"mode": mode, "epoch": int(epoch), "n_seeds": int(part["run_id"].nunique())}
        for key, _, _, _ in METRICS:
            vals = part[key].to_numpy(dtype=float)
            row[f"{key}_mean"] = float(np.mean(vals))
            row[f"{key}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["mode", "epoch"])


def _plot_mean_std(ax, summary, key, ylabel, color, percent=False):
    x = summary["epoch"].to_numpy()
    mean = summary[f"{key}_mean"].to_numpy()
    std = summary[f"{key}_std"].to_numpy()
    if percent:
        mean = 100.0 * mean
        std = 100.0 * std
    ax.plot(x, mean, color=color, lw=2.0, marker="o", ms=4.5)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.22, linewidth=0)
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.28)
    ax.set_axisbelow(True)


def write_plots(df, result_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(result_dir, exist_ok=True)
    written = []
    per_seed = os.path.join(result_dir, "hr_by_checkpoint.csv")
    df.to_csv(per_seed, index=False)
    written.append(per_seed)
    summary = seed_summary(df)
    summary_path = os.path.join(result_dir, "hr_by_epoch_mean_std.csv")
    summary.to_csv(summary_path, index=False)
    written.append(summary_path)

    n_seeds = int(df["run_id"].nunique())
    for mode, part in summary.groupby("mode"):
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=140)
        for ax, (key, ylabel, percent, color) in zip(axes.ravel(), METRICS):
            _plot_mean_std(ax, part, key, ylabel, color, percent=percent)
            ax.set_title(f"{mode}: {key.replace('_', ' ')}")
        fig.suptitle(
            f"Validation human-replay (SDC vs log, 10k maps) · {n_seeds} seeds, mean ± std",
            fontsize=11,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        path = os.path.join(result_dir, f"hr_over_epoch_{mode}.png")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        written.append(path)
    return written


def main():
    parser = argparse.ArgumentParser(description="Plot human-replay metrics over checkpoints")
    parser.add_argument("--result-dir", required=True)
    args = parser.parse_args()
    logs = load_logs(args.result_dir)
    df = checkpoint_frame(logs)
    if df.empty:
        raise SystemExit("no checkpoint rows to plot")
    paths = write_plots(df, args.result_dir)
    print(f"checkpoints={len(df)} runs={df['run_id'].nunique()}")
    for path in paths:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
