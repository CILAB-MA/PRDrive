from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

EXP_ROOT = "/data/prdrive/experiments"
RESULT_ROOT = "/data/prdrive/results"
DEFAULT_EXPS = (
    ("MaxMC-mean", "maxmc_10k_v4"),
    ("MaxMC-CVaR v1", "maxmc_10k_cvar"),
    ("MaxMC-CVaR v2", "maxmc_10k_cvar_v2"),
    ("MaxMC-CVaR β1", "maxmc_cvar_cvar_b1_r0.1"),
    ("MaxMC-CVaR β1 #2", "maxmc_cvar_2_cvar_b1_r0.1"),
    ("Learnability", "learn_10k_v4"),
    ("LSE", "lse_beta_linear"),
)
HARD_K = 200
N_BINS = 200


def _run_states(run_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(run_dir, "plr_state_*.npz"))):
        if os.path.basename(path) == "plr_state.latest.npz":
            continue
        with np.load(path) as data:
            epoch = int(np.asarray(data["epoch"]).reshape(-1)[0])
            scores = np.asarray(data["scores"], dtype=np.float64)
            seen = np.asarray(data["seen"], dtype=bool)
        rows.append((epoch, scores, seen))
    return rows


def load_method(exp_dir, k=HARD_K):
    run_dirs = sorted(
        p for p in glob.glob(os.path.join(exp_dir, "puffer_drive_*")) if os.path.isdir(p)
    )
    per_epoch = {}
    num_maps = None
    for run_dir in run_dirs:
        for epoch, scores, seen in _run_states(run_dir):
            if num_maps is None:
                num_maps = int(scores.shape[0])
            s = np.full(num_maps, np.nan, dtype=np.float64)
            n = min(num_maps, scores.shape[0], seen.shape[0])
            s[:n] = np.where(seen[:n], scores[:n], np.nan)
            hard = np.zeros(num_maps, dtype=np.float64)
            ids = np.flatnonzero(np.isfinite(s))
            if ids.size:
                take = min(int(k), int(ids.size))
                order = np.argsort(s[ids], kind="mergesort")
                hard[ids[order[-take:]]] = 1.0
            per_epoch.setdefault(epoch, []).append((s, hard))
    epochs = sorted(per_epoch)
    maps = int(num_maps or 0)
    score = np.full((len(epochs), maps), np.nan)
    hard = np.full((len(epochs), maps), np.nan)
    for i, epoch in enumerate(epochs):
        score[i] = np.nanmean([s for s, _ in per_epoch[epoch]], axis=0)
        hard[i] = np.mean([h for _, h in per_epoch[epoch]], axis=0)
    return {
        "epochs": np.asarray(epochs, dtype=int),
        "score": score,
        "hard": hard,
        "n_seeds": max((len(v) for v in per_epoch.values()), default=0),
    }


def bin_rows(mat, n_bins):
    maps = mat.shape[1]
    width = int(np.ceil(maps / n_bins))
    out = np.full((mat.shape[0], n_bins), np.nan)
    for b in range(n_bins):
        sl = mat[:, b * width : (b + 1) * width]
        if sl.size:
            out[:, b] = np.nanmean(sl, axis=1)
    return out


def _limits(mat):
    finite = mat[np.isfinite(mat)]
    if finite.size == 0:
        return -1.0, 1.0
    lo, hi = np.nanpercentile(finite, [2, 98])
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        lo, hi = float(np.nanmin(finite)), float(np.nanmax(finite))
    if lo == hi:
        lo, hi = lo - 1e-3, hi + 1e-3
    return float(lo), float(hi)


def write_heatmaps(methods, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    n = len(methods)
    fig, axes = plt.subplots(n, 2, figsize=(16.4, 2.15 * n + 0.8), dpi=140, squeeze=False)
    for row, (label, packed) in enumerate(methods):
        epochs = packed["epochs"]
        score = packed["score"]
        hard = packed["hard"]
        lo, hi = _limits(score)
        if lo < 0 < hi:
            norm = mcolors.TwoSlopeNorm(vmin=lo, vcenter=0.0, vmax=hi)
        else:
            norm = mcolors.Normalize(vmin=lo, vmax=hi)
        ax_s, ax_h = axes[row]
        im_s = ax_s.imshow(
            score,
            aspect="auto",
            interpolation="nearest",
            cmap="RdBu_r",
            norm=norm,
            origin="upper",
        )
        ax_s.set_yticks(np.arange(len(epochs)), [str(int(e)) for e in epochs], fontsize=8)
        ax_s.set_ylabel(label, fontsize=9)
        fig.colorbar(im_s, ax=ax_s, fraction=0.046, pad=0.012)
        im_h = ax_h.imshow(
            hard,
            aspect="auto",
            interpolation="nearest",
            cmap="YlOrRd",
            vmin=0.0,
            vmax=1.0,
            origin="upper",
        )
        ax_h.set_yticks(np.arange(len(epochs)), [str(int(e)) for e in epochs], fontsize=8)
        fig.colorbar(im_h, ax=ax_h, fraction=0.046, pad=0.012)
        if row == 0:
            ax_s.set_title("PLR map score (seed mean)", fontsize=10)
            ax_h.set_title(f"hard-k {HARD_K} membership (seed fraction)", fontsize=10)
        if row == n - 1:
            ax_s.set_xlabel("map index")
            ax_h.set_xlabel("map index")
        else:
            ax_s.set_xticklabels([])
            ax_h.set_xticklabels([])
    fig.suptitle(
        "Training PLR buffer by map index · 3-seed mean · unseen = blank",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    score_path = os.path.join(out_dir, "plr_buffer_maps_by_epoch.png")
    fig.savefig(score_path, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(n, 1, figsize=(16.4, 1.85 * n + 0.6), dpi=140, squeeze=False)
    for row, (label, packed) in enumerate(methods):
        epochs = packed["epochs"]
        score = packed["score"]
        delta = score - score[0]
        lim = max(abs(x) for x in _limits(delta))
        ax = axes[row, 0]
        im = ax.imshow(
            delta,
            aspect="auto",
            interpolation="nearest",
            cmap="RdBu_r",
            vmin=-lim,
            vmax=lim,
            origin="upper",
        )
        ax.set_yticks(np.arange(len(epochs)), [str(int(e)) for e in epochs], fontsize=8)
        ax.set_ylabel(label, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
        if row == n - 1:
            ax.set_xlabel("map index")
        else:
            ax.set_xticklabels([])
    fig.suptitle(
        f"Score change vs first checkpoint (epoch {int(methods[0][1]['epochs'][0])})",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    delta_path = os.path.join(out_dir, "plr_buffer_maps_delta.png")
    fig.savefig(delta_path, bbox_inches="tight")
    plt.close(fig)
    return score_path, delta_path


def canvas_payload(methods, n_bins=N_BINS):
    payload = []
    for label, packed in methods:
        score = packed["score"]
        hard = packed["hard"]
        payload.append(
            {
                "label": label,
                "epochs": [int(e) for e in packed["epochs"]],
                "n_seeds": int(packed["n_seeds"]),
                "n_maps": int(score.shape[1]),
                "bin_width": int(np.ceil(score.shape[1] / n_bins)),
                "score_bins": np.where(np.isfinite(bin_rows(score, n_bins)), bin_rows(score, n_bins), None).tolist(),
                "hard_bins": np.where(np.isfinite(bin_rows(hard, n_bins)), bin_rows(hard, n_bins), None).tolist(),
                "score_lo": _limits(score)[0],
                "score_hi": _limits(score)[1],
            }
        )
    return payload


def parse_exps(items):
    if not items:
        return list(DEFAULT_EXPS)
    out = []
    for item in items:
        if "=" in item:
            label, name = item.split("=", 1)
        else:
            name = item
            label = os.path.basename(name.rstrip("/"))
        out.append((label, name))
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Heatmap of training PLR scores by map index over checkpoints."
    )
    parser.add_argument("--exp", action="append", default=[], help="label=exp_dir_or_name")
    parser.add_argument("--out-dir", default=RESULT_ROOT)
    parser.add_argument("--k", type=int, default=HARD_K)
    args = parser.parse_args()
    methods = []
    for label, name in parse_exps(args.exp):
        path = name if os.path.isdir(name) else os.path.join(EXP_ROOT, name)
        packed = load_method(path, k=args.k)
        if packed["score"].size == 0:
            print(f"skip {label}: no plr_state in {path}")
            continue
        methods.append((label, packed))
        print(
            f"{label}: epochs={packed['epochs'].tolist()} "
            f"maps={packed['score'].shape[1]} seeds={packed['n_seeds']}"
        )
    if not methods:
        raise SystemExit("no PLR buffers to plot")
    score_path, delta_path = write_heatmaps(methods, args.out_dir)
    payload_path = os.path.join(args.out_dir, "plr_buffer_maps_bins.json")
    with open(payload_path, "w") as f:
        json.dump(canvas_payload(methods), f)
    print(f"wrote {score_path}")
    print(f"wrote {delta_path}")
    print(f"wrote {payload_path}")


if __name__ == "__main__":
    main()
