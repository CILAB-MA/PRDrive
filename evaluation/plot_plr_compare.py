
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))

from plot_plr_analyze import (
    CATEGORIES,
    FAIL_COLLISION_EMA,
    FAIL_STRUCTURAL_TOP1,
    MIN_OUTCOME_EPISODES,
    _hardk_ids,
    classify_structure,
    fail_top1_share,
    fail_worst_stat,
)

EXP_ROOT = "/data/prdrive/experiments"
RESULT_ROOT = "/data/prdrive/results"
DEFAULT_EXPS = (
    ("MaxMC-mean", "maxmc_10k_v4", "#4daf4a"),
    ("MaxMC-CVaR v2", "maxmc_10k_cvar_v2", "#1f78b4"),
    ("MaxMC-CVaR β2", "maxmc_10k_cvar_beta2", "#1b4f72"),
    ("MaxMC-CVaR β1", "maxmc_cvar_cvar_b1_r0.1", "#984ea3"),
    ("MaxMC-CVaR β1 #2", "maxmc_cvar_2_cvar_b1_r0.1", "#a65628"),
    ("Learnability", "learn_10k_v4", "#e41a1c"),
    ("LSE linear", "lse_beta_linear", "#ff7f00"),
    ("LSE exp50", "learn_lse", "#f781bf"),
)
PANELS = (
    ("hardk_solved", "hard-k solved (%)"),
    ("hardk_lf", "hard-k localized failure (%)"),
    ("hardk_gs", "hard-k globally suboptimal (%)"),
    ("hardk_lf_structural", "hard-k LF structural (%)"),
)


def buffer_row(path, k=200):
    with np.load(path) as data:
        epoch = int(np.asarray(data["epoch"]).reshape(-1)[0])
        scores = np.asarray(data["scores"], dtype=np.float64)
        seen = np.asarray(data["seen"], dtype=bool)
        fail = np.asarray(data["fail_ema"], dtype=np.float64)
        coll = np.asarray(data["coll_ema"], dtype=np.float64)
        n = np.asarray(data["outcome_n"], dtype=np.float64)
    hard_ids = _hardk_ids(scores, seen, k=k)
    all_ids = np.flatnonzero(seen)
    hard_counts = {cat: 0 for cat, _, _ in CATEGORIES}
    all_counts = {cat: 0 for cat, _, _ in CATEGORIES}
    structural = crash = cars = 0
    for idx in hard_ids:
        valid = n[idx] >= float(MIN_OUTCOME_EPISODES)
        if not valid.any():
            continue
        cat = classify_structure({}, fail_ema=fail[idx], outcome_n=n[idx])
        hard_counts[cat] += 1
        cars += int(valid.sum())
        if cat == "localized_failure":
            top1 = fail_top1_share(fail[idx], n[idx])
            if top1 is not None and top1 >= FAIL_STRUCTURAL_TOP1:
                structural += 1
            worst = fail_worst_stat(fail[idx], coll[idx], n[idx])
            if worst is not None and worst >= FAIL_COLLISION_EMA:
                crash += 1
    for idx in all_ids:
        all_counts[classify_structure({}, fail_ema=fail[idx], outcome_n=n[idx])] += 1
    hard_n = float(sum(hard_counts.values())) or 1.0
    all_n = float(sum(all_counts.values())) or 1.0
    tail = scores[hard_ids] if hard_ids.size else np.array([np.nan])
    seen_s = scores[seen] if seen.any() else np.array([np.nan])
    return {
        "epoch": epoch,
        "seen": int(seen.sum()),
        "hardk_solved": hard_counts["solved"] / hard_n,
        "hardk_lf": hard_counts["localized_failure"] / hard_n,
        "hardk_gs": hard_counts["globally_suboptimal"] / hard_n,
        "hardk_many_fail": hard_counts["many_fail"] / hard_n,
        "hardk_lf_structural": structural / hard_n,
        "hardk_lf_crash": crash / hard_n,
        "hardk_cars": float(cars),
        "all_solved": all_counts["solved"] / all_n,
        "all_lf": all_counts["localized_failure"] / all_n,
        "all_gs": all_counts["globally_suboptimal"] / all_n,
        "score_seen_mean": float(np.mean(seen_s)),
        "score_hardk_mean": float(np.mean(tail)),
        "score_hardk_p10": float(np.nanpercentile(tail, 10)),
        "score_hardk_p90": float(np.nanpercentile(tail, 90)),
    }


def collect_exp(exp_dir, k=200):
    rows = []
    for run_dir in sorted(glob.glob(os.path.join(exp_dir, "puffer_drive_*"))):
        if not os.path.isdir(run_dir):
            continue
        paths = sorted(
            p
            for p in glob.glob(os.path.join(run_dir, "plr_state_*.npz"))
            if os.path.basename(p) != "plr_state.latest.npz"
        )
        run_id = os.path.basename(run_dir)
        for path in paths:
            row = buffer_row(path, k=k)
            row["run_id"] = run_id
            rows.append(row)
    return pd.DataFrame(rows)


def seed_summary(df, method):
    rows = []
    for epoch, part in df.groupby("epoch", sort=True):
        row = {"method": method, "epoch": int(epoch), "n_seeds": int(part["run_id"].nunique())}
        for key in (
            "hardk_solved",
            "hardk_lf",
            "hardk_gs",
            "hardk_many_fail",
            "hardk_lf_structural",
            "hardk_lf_crash",
            "hardk_cars",
            "all_solved",
            "all_lf",
            "all_gs",
            "score_seen_mean",
            "score_hardk_mean",
            "seen",
        ):
            vals = part[key].to_numpy(dtype=float)
            row[f"{key}_mean"] = float(np.mean(vals))
            row[f"{key}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def write_plot(series, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=140)
    for ax, (key, ylabel) in zip(axes.ravel(), PANELS):
        for label, summary, color in series:
            part = summary.sort_values("epoch")
            x = part["epoch"].to_numpy()
            mean = 100.0 * part[f"{key}_mean"].to_numpy()
            std = 100.0 * part[f"{key}_std"].to_numpy()
            ax.plot(x, mean, color=color, lw=2.0, marker="o", ms=4.5, label=label)
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.18, linewidth=0)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel.replace(" (%)", ""))
        ax.grid(True, alpha=0.28)
        ax.set_axisbelow(True)
        ax.set_ylim(0, 100)
    axes[0, 0].legend(frameon=False, loc="best", fontsize=8)
    fig.suptitle(
        "PLR score buffer · hard-k 200 (fail EMA labels) · seed mean ± std",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def write_allmap_plot(series, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = (
        ("all_solved", "all maps solved (%)"),
        ("all_lf", "all maps localized failure (%)"),
        ("all_gs", "all maps globally suboptimal (%)"),
        ("hardk_cars", "hard-k cars (count)"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), dpi=140)
    for ax, (key, ylabel) in zip(axes.ravel(), panels):
        percent = key != "hardk_cars"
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
        ax.set_title(ylabel.replace(" (%)", "").replace(" (count)", ""))
        ax.grid(True, alpha=0.28)
        ax.set_axisbelow(True)
        if percent:
            ax.set_ylim(0, 100)
    axes[0, 0].legend(frameon=False, loc="best", fontsize=8)
    fig.suptitle("Fail-EMA labels on all seen maps · seed mean ± std", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def parse_exps(items):
    if not items:
        return list(DEFAULT_EXPS)
    palette = ("#4daf4a", "#377eb8", "#1f78b4", "#e41a1c", "#ff7f00", "#984ea3", "#444444")
    out = []
    for i, item in enumerate(items):
        if "=" in item:
            label, name = item.split("=", 1)
        else:
            name = item
            label = os.path.basename(name.rstrip("/"))
        path = name if os.path.isdir(name) else os.path.join(EXP_ROOT, name)
        out.append((label, path, palette[i % len(palette)]))
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Compare PLR score buffers (plr_state_*.npz) across methods over epoch."
    )
    parser.add_argument("--exp", action="append", default=[], help="label=exp_dir_or_name (repeat)")
    parser.add_argument("--k", type=int, default=200)
    parser.add_argument("--out-dir", default=RESULT_ROOT)
    args = parser.parse_args()
    series = []
    summaries = []
    for label, path, color in parse_exps(args.exp):
        exp_dir = path if os.path.isdir(path) else os.path.join(EXP_ROOT, path)
        if not os.path.isdir(exp_dir):
            print(f"skip {label}: missing {exp_dir}")
            continue
        df = collect_exp(exp_dir, k=args.k)
        if df.empty:
            print(f"skip {label}: no plr_state_*.npz in {exp_dir} (SP has no score buffer)")
            continue
        summary = seed_summary(df, label)
        series.append((label, summary, color))
        summaries.append(summary)
        print(
            f"{label}: runs={df.run_id.nunique()} ckpts={len(df)} "
            f"epochs={sorted(df.epoch.unique())}"
        )
    if not series:
        raise SystemExit("no PLR buffers to plot")
    os.makedirs(args.out_dir, exist_ok=True)
    combined = pd.concat(summaries, ignore_index=True)
    csv_path = os.path.join(args.out_dir, "plr_buffer_by_epoch_mean_std.csv")
    combined.to_csv(csv_path, index=False)
    hardk = write_plot(series, os.path.join(args.out_dir, "plr_buffer_hardk_compare.png"))
    allmap = write_allmap_plot(series, os.path.join(args.out_dir, "plr_buffer_allmaps_compare.png"))
    print(f"wrote {csv_path}")
    print(f"wrote {hardk}")
    print(f"wrote {allmap}")
    last = combined[combined.epoch == combined.epoch.max()].copy()
    print(f"\n===== epoch {int(combined.epoch.max())} hard-k {args.k} =====")
    for _, row in last.iterrows():
        print(
            f"{row['method']:16s} seeds={int(row['n_seeds'])}  "
            f"solved {100*row['hardk_solved_mean']:5.1f}±{100*row['hardk_solved_std']:4.1f}%  "
            f"LF {100*row['hardk_lf_mean']:5.1f}±{100*row['hardk_lf_std']:4.1f}%  "
            f"GS {100*row['hardk_gs_mean']:5.1f}±{100*row['hardk_gs_std']:4.1f}%  "
            f"cars {row['hardk_cars_mean']:.0f}"
        )


if __name__ == "__main__":
    main()
