"""Scatter of failed maps: mean return vs fail fraction and veh+off-road load."""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pufferlib.ocean.benchmark.structure import classify_structure, failed_cars

MARKER_SIZE = 36.0
RESULT_ROOT = "/data/prdrive/results"
CATEGORY_STYLE = {
    "localized_failure": {
        "color": "#ff7f0e",
        "label": "localized failure\nexactly 1 complete-fail car",
    },
    "globally_suboptimal": {
        "color": "#17becf",
        "label": "globally suboptimal\n2+ complete-fail cars",
    },
    "many_fail": {
        "color": "#d62728",
        "label": "many-fail\nreturn < 0 (more hits than cars)",
    },
}
DEFAULT_METHODS = (
    ("SP", "sp_10k_v2"),
    ("MaxMC-mean", "maxmc_10k_v4"),
    ("CVaR v1", "maxmc_10k_cvar"),
    ("CVaR v2", "maxmc_10k_cvar_v2"),
    ("CVaR β2", "maxmc_10k_cvar_beta2"),
    ("CVaR β1", "maxmc_cvar"),
    ("CVaR β1 #2", "maxmc_cvar_2"),
    ("Learnability", "learn_10k_v4"),
    ("LSE linear", "lse_beta_linear"),
    ("LSE exp50", "learn_lse"),
)


def load_seed_rows(result_dir, last_only=False):
    pattern = os.path.join(result_dir, "puffer_drive_*", "per_scenario.csv")
    paths = sorted(glob.glob(pattern))
    if last_only:
        numbered = [p for p in paths if _folder_epoch(p) >= 0]
        if numbered:
            last = max(_folder_epoch(p) for p in numbered)
            paths = [p for p in paths if _folder_epoch(p) in (last, -1)]
    if not paths:
        raise SystemExit(f"no puffer_drive_*/per_scenario.csv under {result_dir}")
    rows = []
    for path in paths:
        table = pd.read_csv(path)
        table["checkpoint"] = os.path.basename(os.path.dirname(path))
        rows.append(table)
    table = pd.concat(rows, ignore_index=True)
    return last_checkpoint_rows(table) if last_only else table


def _folder_epoch(path):
    match = re.search(r"_(\d+)$", os.path.basename(os.path.dirname(path)))
    return int(match.group(1)) if match else -1


def last_checkpoint_rows(raw):
    table = raw.copy()
    parsed = pd.Series(np.nan, index=table.index)
    if "checkpoint" in table.columns:
        parsed = pd.to_numeric(table["checkpoint"].astype(str).str.extract(r"_(\d+)$")[0], errors="coerce")
    if "epoch" in table.columns:
        epoch = pd.to_numeric(table["epoch"], errors="coerce")
        epoch = epoch.where(epoch.notna() & (epoch >= 0), parsed)
    else:
        epoch = parsed
    table["_epoch"] = epoch.fillna(-1)
    if "run_id" in table.columns:
        group = table["run_id"].astype(str)
    else:
        group = table["checkpoint"].astype(str).str.replace(r"_\d+$", "", regex=True)
    picks = []
    for _, part in table.groupby(group, sort=False):
        e = part["_epoch"]
        picks.append(part[e == e.max()] if (e >= 0).any() else part)
    return pd.concat(picks, ignore_index=True)


def failure_table(raw, mode="self_play"):
    table = raw[raw["mode"] == mode].copy() if "mode" in raw.columns else raw.copy()
    table["category"] = table.apply(classify_structure, axis=1)
    if "n_fail_cars" in table.columns:
        persistent = pd.to_numeric(table["n_fail_cars"], errors="coerce")
        table["failed_agents"] = persistent.fillna(table.apply(failed_cars, axis=1).round())
    else:
        table["failed_agents"] = table.apply(failed_cars, axis=1).round()
    fail = table[table["failed_agents"] > 0].copy()
    if fail.empty:
        return fail
    fail["agents_per_map"] = fail["n"]
    fail["fail_rate"] = fail["failed_agents"] / fail["agents_per_map"]
    fail["veh_offroad_events"] = fail["collisions_per_agent"] * fail["n"] + fail["offroad_per_agent"] * fail["n"]
    fail["veh_offroad_rate"] = fail["veh_offroad_events"] / fail["agents_per_map"]
    inferred = np.where(
        fail["failed_agents"] <= 1,
        fail["veh_offroad_events"],
        np.maximum(fail["veh_offroad_events"] - (fail["failed_agents"] - 1), 1.0),
    )
    if "fail_worst_hits" in fail.columns:
        stored = pd.to_numeric(fail["fail_worst_hits"], errors="coerce")
        fail["worst_agent_hits"] = stored.fillna(pd.Series(inferred, index=fail.index))
    else:
        fail["worst_agent_hits"] = inferred
    return fail


def _return_xlim(fail):
    lo = float(np.percentile(fail["episode_return"], 1))
    return (min(-3.8, lo - 0.2), 1.08)


def _hits_vmax(fail):
    return max(float(np.percentile(fail["worst_agent_hits"], 98)), 3.0)


def write_failure_scatter(raw, out_dir, exp_name, mode="self_play", out_name="return_accident_scatter.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    fail = failure_table(raw, mode=mode)
    if fail.empty:
        return None

    hits_vmax = _hits_vmax(fail)
    n_min = float(fail["agents_per_map"].min())
    n_max = float(fail["agents_per_map"].max())
    xlim = _return_xlim(fail)
    frac_ymax = max(float(np.percentile(fail["fail_rate"], 99)), 1.05)

    fig, axes = plt.subplots(1, 3, figsize=(16.4, 4.8), dpi=140)
    fig.subplots_adjust(wspace=0.32, top=0.80, bottom=0.16, left=0.05, right=0.98)

    sc_left = axes[0].scatter(
        fail["episode_return"],
        fail["fail_rate"],
        c=fail["worst_agent_hits"],
        cmap=plt.cm.viridis,
        norm=Normalize(vmin=1.0, vmax=hits_vmax),
        s=MARKER_SIZE,
        alpha=0.75,
        linewidths=0,
        zorder=3,
    )
    axes[0].set_ylabel("failed agents / agents per map")
    axes[0].set_title("Color: hits on the worst agent")
    axes[0].set_ylim(0, frac_ymax)
    cbar_left = fig.colorbar(sc_left, ax=axes[0], pad=0.02)
    cbar_left.set_label("hits on the worst agent")

    mid = axes[1]
    for cat, style in CATEGORY_STYLE.items():
        part = fail[fail["category"] == cat]
        if part.empty:
            continue
        mid.scatter(
            part["episode_return"],
            part["fail_rate"],
            c=style["color"],
            s=MARKER_SIZE,
            alpha=0.78,
            linewidths=0,
            zorder=3,
            label=style["label"],
        )
    mid.set_ylabel("failed agents / agents per map")
    mid.set_title("Label: 1-car vs 2+ cars")
    mid.set_ylim(0, frac_ymax)
    mid.legend(loc="upper left", frameon=True, fontsize=8, borderpad=0.6, handletextpad=0.5)

    sc_right = axes[2].scatter(
        fail["episode_return"],
        fail["worst_agent_hits"],
        c=fail["agents_per_map"],
        cmap=plt.cm.plasma,
        norm=Normalize(vmin=n_min, vmax=n_max),
        s=MARKER_SIZE,
        alpha=0.75,
        linewidths=0,
        zorder=3,
    )
    axes[2].set_ylabel("hits on the worst agent")
    axes[2].set_title("Same local hits, diluted by n")
    axes[2].set_ylim(0.4, hits_vmax + 0.6)
    cbar_right = fig.colorbar(sc_right, ax=axes[2], pad=0.02)
    cbar_right.set_label("# of agents per map")

    for ax in axes:
        ax.axvline(1.0, color="#2ca02c", lw=1, ls="--", alpha=0.7, zorder=1)
        ax.set_xlabel("map mean return")
        ax.set_xlim(*xlim)
        ax.grid(True, alpha=0.28)
        ax.set_axisbelow(True)

    fig.suptitle(f"Failure cases · last ckpt · {exp_name} · {mode}", fontsize=12)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, out_name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def write_compare_grid(series, out_path, mode, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    pooled = pd.concat([fail for _, fail in series], ignore_index=True)
    xlim = _return_xlim(pooled)
    ymax = _hits_vmax(pooled) + 0.6

    n = len(series)
    ncols = 5 if n > 8 else 4
    nrows = int(np.ceil(n / ncols)) if n else 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.15 * nrows + 0.6), dpi=140, sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    fig.subplots_adjust(wspace=0.12, hspace=0.36, top=0.90, bottom=0.14, left=0.06, right=0.98)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    for ax, (label, fail) in zip(axes.ravel(), series):
        for cat, style in CATEGORY_STYLE.items():
            part = fail[fail["category"] == cat]
            if part.empty:
                continue
            ax.scatter(
                part["episode_return"],
                part["worst_agent_hits"],
                c=style["color"],
                s=12,
                alpha=0.55,
                linewidths=0,
                zorder=3,
            )
        counts = " · ".join(
            f"{cat.split('_')[0]} {int((fail['category'] == cat).sum())}"
            for cat in CATEGORY_STYLE
            if (fail["category"] == cat).any()
        )
        ax.set_title(f"{label}\n{len(fail)} fails · {counts}", fontsize=9)
        ax.axvline(1.0, color="#2ca02c", lw=1, ls="--", alpha=0.7, zorder=1)
        ax.set_xlim(*xlim)
        ax.set_ylim(0.4, ymax)
        ax.grid(True, alpha=0.28)
        ax.set_axisbelow(True)
    for ax in axes[-1]:
        ax.set_xlabel("map mean return")
    for ax in axes[:, 0]:
        ax.set_ylabel("hits on the worst agent")
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=style["color"], markersize=8, label=style["label"].split("\n")[0])
        for style in CATEGORY_STYLE.values()
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(title, fontsize=12, y=0.98)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_last_ckpt_figures(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for mode, suffix, title in (
        ("human_replay", "_hr", "Validation HR · last ckpt · return vs worst-agent hits"),
        ("self_play", "_zs", "Validation self-play · last ckpt · return vs worst-agent hits"),
    ):
        series = []
        for label, name in DEFAULT_METHODS:
            path = os.path.join(RESULT_ROOT, f"{name}{suffix}")
            if not os.path.isdir(path):
                print(f"skip {label} {suffix}: missing {path}")
                continue
            raw = load_seed_rows(path, last_only=True)
            fail = failure_table(raw, mode=mode)
            if fail.empty:
                print(f"skip {label} {suffix}: no last-ckpt failures")
                continue
            n_seed = fail["checkpoint"].nunique() if "checkpoint" in fail.columns else "?"
            print(f"{label:14} {mode:14} seeds={n_seed} fail_rows={len(fail)}")
            per_path = write_failure_scatter(
                raw,
                out_dir,
                label,
                mode=mode,
                out_name=f"{name}_{mode}_last.png",
            )
            series.append((label, fail))
            if per_path:
                written.append(per_path)
        if not series:
            continue
        grid = write_compare_grid(
            series,
            os.path.join(out_dir, f"failure_scatter_last_{mode}.png"),
            mode,
            title,
        )
        written.append(grid)
    return written


def main():
    parser = argparse.ArgumentParser(description="Failure-case return scatter")
    parser.add_argument("--result-dir", default=None)
    parser.add_argument("--exp-name", default=None)
    parser.add_argument("--mode", default="self_play", choices=["self_play", "human_replay"])
    parser.add_argument("--last", action="store_true", help="Keep only the last checkpoint per seed")
    parser.add_argument(
        "--compare-last",
        action="store_true",
        help="Last-ckpt HR and validation SP scatters for the default method set",
    )
    parser.add_argument("--out-dir", default=os.path.join(RESULT_ROOT, "failure_scatter_last"))
    args = parser.parse_args()
    if args.compare_last:
        for path in write_last_ckpt_figures(args.out_dir):
            print(f"wrote {path}")
        return
    if not args.result_dir:
        raise SystemExit("pass --result-dir or --compare-last")
    exp_name = args.exp_name or os.path.basename(os.path.abspath(args.result_dir))
    raw = load_seed_rows(args.result_dir, last_only=args.last)
    path = write_failure_scatter(raw, args.result_dir, exp_name, mode=args.mode)
    if path is None:
        raise SystemExit("no failed scenes to plot")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
