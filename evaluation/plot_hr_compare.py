
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from plot_hr import METRICS, checkpoint_frame, load_logs, seed_summary

RESULT_ROOT = "/data/prdrive/results"
DEFAULT_RUNS = (
    ("SP", "sp_10k_v2_hr", "#444444"),
    ("MaxMC-mean", "maxmc_10k_v4_hr", "#4daf4a"),
    ("MaxMC-CVaR v1", "maxmc_10k_cvar_hr", "#377eb8"),
    ("MaxMC-CVaR v2", "maxmc_10k_cvar_v2_hr", "#1f78b4"),
    ("MaxMC-CVaR β2", "maxmc_10k_cvar_beta2_hr", "#1b4f72"),
    ("MaxMC-CVaR β1", "maxmc_cvar_hr", "#984ea3"),
    ("MaxMC-CVaR β1 #2", "maxmc_cvar_2_hr", "#a65628"),
    ("Learnability", "learn_10k_v4_hr", "#e41a1c"),
    ("LSE linear", "lse_beta_linear_hr", "#ff7f00"),
    ("LSE exp50", "learn_lse_hr", "#f781bf"),
)


def _dir_for(name):
    if os.path.isdir(name):
        return os.path.abspath(name)
    return os.path.join(RESULT_ROOT, name)


def load_summary(result_dir):
    csv_path = os.path.join(result_dir, "hr_by_epoch_mean_std.csv")
    if os.path.isfile(csv_path):
        return pd.read_csv(csv_path)
    logs = load_logs(result_dir)
    return seed_summary(checkpoint_frame(logs))


def parse_runs(items):
    if not items:
        return [(label, _dir_for(folder), color) for label, folder, color in DEFAULT_RUNS]
    palette = ("#444444", "#4daf4a", "#377eb8", "#e41a1c", "#ff7f00", "#984ea3")
    runs = []
    for i, item in enumerate(items):
        if "=" in item:
            label, folder = item.split("=", 1)
        else:
            folder = item
            label = os.path.basename(folder.rstrip("/")).removesuffix("_hr")
        runs.append((label, _dir_for(folder), palette[i % len(palette)]))
    return runs


def write_plot(series, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=140)
    for ax, (key, ylabel, percent, _) in zip(axes.ravel(), METRICS):
        for label, summary, color in series:
            part = summary.sort_values("epoch")
            x = part["epoch"].to_numpy()
            mean = part[f"{key}_mean"].to_numpy()
            std = part[f"{key}_std"].to_numpy()
            if percent:
                mean = 100.0 * mean
                std = 100.0 * std
            ax.plot(x, mean, color=color, lw=2.0, marker="o", ms=4.5, label=label)
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18, linewidth=0)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(key.replace("_", " "))
        ax.grid(True, alpha=0.28)
        ax.set_axisbelow(True)
    axes[0, 0].legend(frameon=False, loc="lower right", fontsize=8, ncol=2)
    fig.suptitle(
        "Validation human-replay (SDC vs log, 10k maps) · seed mean ± std",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="Overlay HR seed-mean±std curves for every method on one figure."
    )
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        help="label=result_dir_or_name (repeat). Default: SP, MaxMC-mean, MaxMC-CVaR, Learnability.",
    )
    parser.add_argument(
        "--out",
        default=os.path.join(RESULT_ROOT, "hr_over_epoch_compare.png"),
    )
    args = parser.parse_args()
    series = []
    for label, path, color in parse_runs(args.run):
        if not os.path.isdir(path):
            print(f"skip {label}: missing {path}")
            continue
        summary = load_summary(path)
        if summary.empty:
            print(f"skip {label}: empty {path}")
            continue
        series.append((label, summary, color))
        print(f"{label}: epochs={sorted(summary['epoch'].unique())} seeds={int(summary['n_seeds'].max())}")
    if not series:
        raise SystemExit("no HR result dirs to plot")
    path = write_plot(series, args.out)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
