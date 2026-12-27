"""Plots and summary metrics for the uniform vs PLR suite (see plr_suite.py).

  python evaluation/plot_plr_suite.py [--suite plrsuite] [--max-rows 300]

Writes to /data/prdrive/results/<suite>/plots/:
  summary.csv                 method x bench: score, coll, offroad, hard-set solve,
                              CVaR10, fixed/broken vs uniform, failure Jaccard, seed std
  bench_scores.png            ZS / HR score and reference-hard solve per benchmark
  hard_track.png              reference-hard solve rate over training checkpoints
  fail_heatmap_<bench>.png    failed scenarios x methods (seed-mean failure rate)
  fail_patterns_<bench>.png   most common "which methods fail" patterns
  fix_break_<bench>.png       fixed / broken / shared failures vs uniform + Jaccard
  buffer_dynamics.png         sampling ESS, seen share, mass on train-hard maps
  buffer_final.png            sorted sampling weights, score rank correlation, top-K overlap
  buffer_levels.png           level-score rank percentile per method on the same maps
  buffer_vs_difficulty.png    level score vs uniform train failure (needs train_zs eval)
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plr_suite import BENCHES, DEFAULT_BENCHES, EXP_ROOT, LABELS, METHODS, RESULT_ROOT, load_map_logs, run_of  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {
    "uniform": "#7f7f7f",
    "maxmc_mean": "#1f77b4",
    "learn_mean": "#2ca02c",
    "learn_cvar": "#98df8a",
    "racgen_mean": "#d62728",
    "racgen_cvar": "#ff9896",
}
TOP_K = 200


def seed_map(method, suite):
    out = {}
    path = os.path.join(EXP_ROOT, f"{suite}_{method}", "seeds.tsv")
    if os.path.isfile(path):
        for line in open(path):
            parts = line.split()
            if len(parts) == 2:
                out[parts[1]] = parts[0]
    return out


def runs_by_epoch(rows):
    """{(run, epoch): {map_id: (score, n, coll, off)}} with n-weighted merges."""
    acc = {}
    for r in rows:
        n = float(r.get("n", 1.0)) or 1.0
        key = (run_of(r), int(r.get("epoch", -1)))
        a = acc.setdefault(key, {}).setdefault(int(r["map_id"]), np.zeros(4))
        a += [n * float(r["score"]), n, n * float(r.get("collision_rate", 0)), n * float(r.get("offroad_rate", 0))]
    return {k: {m: (v[0] / v[1], v[1], v[2] / v[1], v[3] / v[1]) for m, v in maps.items()} for k, maps in acc.items()}


def finals(rows):
    """Final checkpoint per run: epoch -1 rows if present, else the latest epoch."""
    runs = runs_by_epoch(rows)
    best = {}
    for run, ep in runs:
        if run not in best or ep == -1 or (best[run] != -1 and ep > best[run]):
            best[run] = ep
    return {run: runs[(run, ep)] for run, ep in best.items()}


class Suite:
    def __init__(self, suite, methods, benches):
        self.suite, self.methods, self.benches = suite, methods, benches
        self.root = os.path.join(RESULT_ROOT, suite)
        self.out = os.path.join(self.root, "plots")
        os.makedirs(self.out, exist_ok=True)
        hpath = os.path.join(self.root, "hardsets.json")
        self.hard = json.load(open(hpath)) if os.path.isfile(hpath) else {}
        self.final = {}  # (method, bench) -> {run: {map: stats}}
        for m in methods:
            for b in benches:
                rows = load_map_logs(os.path.join(self.root, m, b))
                if rows:
                    self.final[(m, b)] = finals(rows)

    def hard_ids(self, bench):
        return set(self.hard.get(bench, {}).get("hard_ids", []))

    def maps(self, bench):
        return sorted(set().union(*[set(v) for (m, b), runs in self.final.items() if b == bench for v in runs.values()]))

    def fail_matrix(self, bench, maps):
        """{method: (seed-mean 1-score per map, seed-majority binary fail per map)}."""
        out = {}
        for m in self.methods:
            runs = self.final.get((m, bench))
            if not runs:
                continue
            s = np.array([[v.get(i, (1.0,))[0] for i in maps] for v in runs.values()])
            out[m] = (1.0 - s).mean(0), ((s < 1 - 1e-6).mean(0) >= 0.5)
        return out


def summarize(S):
    rows = []
    for b in S.benches:
        maps = S.maps(b)
        if not maps:
            continue
        fm = S.fail_matrix(b, maps)
        hard = S.hard_ids(b)
        uni = fm.get("uniform", (None, None))[1]
        for m in S.methods:
            runs = S.final.get((m, b))
            if not runs:
                continue
            per = []
            for v in runs.values():
                st = np.array(list(v.values()))
                w = st[:, 1]
                sc = np.array([v[i][0] for i in v])
                hs = [v[i][0] for i in v if i in hard]
                k = max(1, int(round(0.1 * len(sc))))
                per.append([
                    np.average(st[:, 0], weights=w), np.mean(sc >= 1 - 1e-6), np.average(st[:, 2], weights=w),
                    np.average(st[:, 3], weights=w), np.mean(hs) if hs else np.nan, np.sort(sc)[:k].mean(),
                ])
            per = np.array(per)
            mean, std = per.mean(0), per.std(0)
            fail = fm[m][1]
            row = {
                "bench": b, "method": m, "seeds": len(runs), "maps": len(maps),
                "score": mean[0], "score_std": std[0], "map_solve": mean[1], "collision": mean[2],
                "offroad": mean[3], "hard_solve": mean[4], "hard_solve_std": std[4], "hard_n": len(hard),
                "cvar10": mean[5], "fails": int(fail.sum()),
            }
            if uni is not None:
                row.update(
                    fixed=int((uni & ~fail).sum()), broken=int((~uni & fail).sum()), shared=int((uni & fail).sum()),
                    jaccard_uniform=float((uni & fail).sum() / max(1, (uni | fail).sum())),
                )
                row["net_fixed"] = row["fixed"] - row["broken"]
            rows.append(row)
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(S.out, "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {S.out}/summary.csv")
    return rows


def plot_bench_scores(S, rows):
    benches = [b for b in S.benches if any(r["bench"] == b for r in rows)]
    if not benches:
        return
    fig, axes = plt.subplots(2, len(benches), figsize=(3.2 * len(benches), 6.5), squeeze=False)
    for j, b in enumerate(benches):
        for i, (key, title) in enumerate([("score", "score"), ("hard_solve", "reference-hard solve")]):
            ax = axes[i, j]
            ms = [m for m in S.methods if (m, b) in S.final]
            for x, m in enumerate(ms):
                vals = []
                hard = S.hard_ids(b)
                for v in S.final[(m, b)].values():
                    if key == "score":
                        st = np.array(list(v.values()))
                        vals.append(np.average(st[:, 0], weights=st[:, 1]))
                    elif hard:
                        vals.append(np.mean([v[k][0] for k in v if k in hard]))
                if not vals:
                    continue
                ax.bar(x, np.mean(vals), color=COLORS.get(m), yerr=np.std(vals), capsize=3)
                ax.scatter([x] * len(vals), vals, s=10, color="k", zorder=3)
            ax.set_xticks(range(len(ms)))
            ax.set_xticklabels([LABELS[m] for m in ms], rotation=45, ha="right", fontsize=7)
            ax.set_title(f"{b}: {title}" + (f" (n={len(S.hard_ids(b))})" if key == "hard_solve" else ""), fontsize=9)
            hs = [p.get_height() for p in ax.patches]
            if hs and key == "score":
                ax.set_ylim(max(0.0, min(hs) - 0.08), min(1.0, max(hs) + 0.03))
    fig.tight_layout()
    fig.savefig(os.path.join(S.out, "bench_scores.png"), dpi=140)
    plt.close(fig)


def plot_hard_track(S):
    benches = [b for b in S.benches if BENCHES[b][6]]
    data = {}
    for b in benches:
        sub = BENCHES[b][6] == "hard"
        hard = S.hard_ids(b)
        for m in S.methods:
            rows = load_map_logs(os.path.join(S.root, m, f"{b}_track"))
            if not rows:
                continue
            curves = {}
            for (run, ep), maps in runs_by_epoch(rows).items():
                if ep < 0:
                    continue
                vals = [v[0] for i, v in maps.items() if sub or i in hard]
                if vals:
                    curves.setdefault(run, {})[ep] = np.mean(vals)
            data[(b, m)] = curves
    benches = [b for b in benches if any((b, m) in data for m in S.methods)]
    if not benches:
        print("no *_track results yet; skip hard_track.png")
        return
    fig, axes = plt.subplots(1, len(benches), figsize=(4 * len(benches), 3.4), squeeze=False)
    for ax, b in zip(axes[0], benches):
        for m in S.methods:
            curves = data.get((b, m))
            if not curves:
                continue
            eps = sorted(set.intersection(*[set(c) for c in curves.values()]))
            if not eps:
                continue
            y = np.array([[c[e] for e in eps] for c in curves.values()])
            ax.plot(eps, y.mean(0), color=COLORS.get(m), label=LABELS[m])
            if len(y) > 1:
                ax.fill_between(eps, y.mean(0) - y.std(0), y.mean(0) + y.std(0), color=COLORS.get(m), alpha=0.15)
        ax.set_title(f"{b}: reference-hard solve (n={len(S.hard_ids(b))})", fontsize=9)
        ax.set_xlabel("epoch")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(S.out, "hard_track.png"), dpi=140)
    plt.close(fig)


def plot_failures(S, max_rows):
    for b in S.benches:
        maps = S.maps(b)
        fm = S.fail_matrix(b, maps)
        if len(fm) < 2:
            continue
        ms = [m for m in S.methods if m in fm]
        rate = np.stack([fm[m][0] for m in ms], 1)
        binf = np.stack([fm[m][1] for m in ms], 1)
        keep = np.flatnonzero(rate.max(1) > 0)
        if not keep.size:
            continue
        hard = S.hard_ids(b)
        uidx = ms.index("uniform") if "uniform" in ms else None
        n_fail = binf[keep].sum(1)
        u_fail = binf[keep, uidx] if uidx is not None else np.zeros(len(keep), bool)
        # Uniform failures first (what PLR should fix), then by how many methods fail,
        # then by the failure pattern so identical patterns form blocks.
        pattern = binf[keep] @ (1 << np.arange(len(ms)))[::-1]
        order = np.lexsort((-rate[keep].mean(1), pattern, -n_fail, ~u_fail))
        rows = keep[order]
        dropped = 0
        if 0 < max_rows < len(rows):
            var = rate[rows].std(1) + 1e-3 * binf[rows].any(1)
            top = np.sort(np.argsort(-var, kind="stable")[:max_rows])
            dropped = len(rows) - max_rows
            rows = rows[top]
        fig, (ax0, ax) = plt.subplots(1, 2, figsize=(1.0 * len(ms) + 2.2, min(30, 6 + len(rows) / 150)),
                                      gridspec_kw={"width_ratios": [0.25, len(ms)]}, sharey=True)
        ax0.imshow(np.array([[maps[i] in hard] for i in rows], float), aspect="auto", cmap="Greys", vmin=0, vmax=1,
                   interpolation="nearest")
        ax0.set_xticks([0])
        ax0.set_xticklabels(["ref\nhard"], fontsize=7)
        im = ax.imshow(rate[rows], aspect="auto", cmap="Reds", vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels([LABELS[m] for m in ms], rotation=45, ha="right", fontsize=8)
        ax0.set_ylabel(f"failed scenarios ({len(rows)} shown" + (f", {dropped} low-variance hidden)" if dropped else ")"))
        if uidx is not None:
            cut = int(binf[rows, uidx].sum())
            ax.axhline(cut - 0.5, color="k", lw=0.8)
            ax.text(len(ms) - 0.5, cut - 1, " uniform fails above", fontsize=7, va="bottom", ha="right")
        fig.colorbar(im, ax=ax, fraction=0.04, label="seed-mean failure rate")
        fig.suptitle(f"{b}: shared vs method-specific failures", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(S.out, f"fail_heatmap_{b}.png"), dpi=140)
        plt.close(fig)
        _plot_patterns(S, b, ms, binf[keep])
        _plot_fix_break(S, b, ms, binf)


def _plot_patterns(S, b, ms, binf, top=15):
    pats, counts = np.unique(binf, axis=0, return_counts=True)
    nz = pats.any(1)
    pats, counts = pats[nz], counts[nz]
    order = np.argsort(-counts)[:top]
    fig, (ax, axd) = plt.subplots(2, 1, figsize=(0.45 * len(order) + 2.5, 5), gridspec_kw={"height_ratios": [2, 1]},
                                  sharex=True)
    ax.bar(range(len(order)), counts[order], color="#555")
    for x, c in enumerate(counts[order]):
        ax.text(x, c, str(c), ha="center", va="bottom", fontsize=7)
    ax.set_ylabel("scenarios")
    ax.set_title(f"{b}: failure patterns (majority-of-seeds fail)", fontsize=10)
    for x, j in enumerate(order):
        on = np.flatnonzero(pats[j])
        axd.scatter([x] * len(ms), range(len(ms)), color="#ddd", s=25)
        axd.scatter([x] * len(on), on, color="k", s=25)
        if len(on) > 1:
            axd.plot([x, x], [on.min(), on.max()], color="k", lw=1)
    axd.set_yticks(range(len(ms)))
    axd.set_yticklabels([LABELS[m] for m in ms], fontsize=7)
    axd.set_xticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(S.out, f"fail_patterns_{b}.png"), dpi=140)
    plt.close(fig)


def _plot_fix_break(S, b, ms, binf):
    if "uniform" not in ms:
        return
    u = binf[:, ms.index("uniform")]
    others = [m for m in ms if m != "uniform"]
    fig, (ax, axj) = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(len(others))
    fixed = np.array([(u & ~binf[:, ms.index(m)]).sum() for m in others])
    broken = np.array([(~u & binf[:, ms.index(m)]).sum() for m in others])
    shared = np.array([(u & binf[:, ms.index(m)]).sum() for m in others])
    ax.bar(x, fixed, color="#2ca02c", label="fixed (uniform fails, method solves)")
    ax.bar(x, -broken, color="#d62728", label="broken (uniform solves, method fails)")
    ax.bar(x, shared, bottom=fixed, color="#bbb", label="still failing (shared)")
    for i in range(len(others)):
        ax.text(i, fixed[i] + shared[i], f"net {fixed[i] - broken[i]:+d}", ha="center", va="bottom", fontsize=7)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in others], rotation=30, ha="right", fontsize=8)
    ax.set_title(f"{b}: vs uniform ({int(u.sum())} uniform failures)", fontsize=9)
    ax.legend(fontsize=6, loc="lower left")
    jac = np.zeros((len(ms), len(ms)))
    for i in range(len(ms)):
        for j in range(len(ms)):
            a, c = binf[:, i], binf[:, j]
            jac[i, j] = (a & c).sum() / max(1, (a | c).sum())
    im = axj.imshow(jac, cmap="viridis", vmin=0, vmax=1)
    for i in range(len(ms)):
        for j in range(len(ms)):
            axj.text(j, i, f"{jac[i, j]:.2f}", ha="center", va="center", fontsize=7, color="w" if jac[i, j] < 0.6 else "k")
    axj.set_xticks(range(len(ms)))
    axj.set_yticks(range(len(ms)))
    axj.set_xticklabels([LABELS[m] for m in ms], rotation=45, ha="right", fontsize=7)
    axj.set_yticklabels([LABELS[m] for m in ms], fontsize=7)
    axj.set_title("failure-set Jaccard", fontsize=9)
    fig.colorbar(im, ax=axj, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(S.out, f"fix_break_{b}.png"), dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------- buffer


def load_buffers(suite, methods):
    """{method: {run: [(epoch, scores, seen, weights|None), ...]}}"""
    out = {}
    for m in methods:
        for run_dir in sorted(glob.glob(os.path.join(EXP_ROOT, f"{suite}_{m}", "puffer_drive_*"))):
            if not os.path.isdir(run_dir):
                continue
            states = []
            for p in sorted(glob.glob(os.path.join(run_dir, "plr_state_*.npz"))):
                if p.endswith("latest.npz"):
                    continue
                with np.load(p, allow_pickle=False) as d:
                    w = np.asarray(d["sample_weights"], float) if "sample_weights" in d.files else None
                    states.append((int(np.asarray(d["epoch"]).reshape(-1)[0]), np.asarray(d["scores"], float),
                                   np.asarray(d["seen"], bool), w,
                                   float(d["temperature"]) if "temperature" in d.files else 1.0))
            if states:
                out.setdefault(m, {})[os.path.basename(run_dir)] = sorted(states, key=lambda s: s[0])
    return out


def rank_pct(scores, seen):
    """Rank percentile among seen maps (1 = highest priority), NaN when unseen."""
    out = np.full(scores.shape, np.nan)
    idx = np.flatnonzero(seen & np.isfinite(scores))
    if idx.size:
        out[idx] = (np.argsort(np.argsort(scores[idx], kind="stable"), kind="stable") + 1) / idx.size
    return out


def weights_of(scores, seen, w, temp):
    if w is not None and w.sum() > 0:
        return w / w.sum()
    r = rank_pct(scores, seen)
    idx = np.flatnonzero(np.isfinite(r))
    p = np.zeros(scores.shape)
    if idx.size:
        rank = idx.size - np.argsort(np.argsort(scores[idx], kind="stable"), kind="stable")
        p[idx] = (1.0 / rank) ** (1.0 / max(temp, 1e-6))
        p /= p.sum()
    return p


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return np.nan
    ra = np.argsort(np.argsort(a[ok]))
    rb = np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1])


def train_difficulty(S):
    """Per training map failure rate of the suite's uniform policy (train_zs bench)."""
    runs = S.final.get(("uniform", "train_zs"))
    if not runs:
        rows = load_map_logs(os.path.join(S.root, "uniform", "train_zs"))
        runs = finals(rows) if rows else None
    if not runs:
        return None
    n = max(max(v) for v in runs.values()) + 1
    d = np.full(n, np.nan)
    acc = np.zeros(n)
    cnt = np.zeros(n)
    for v in runs.values():
        for i, st in v.items():
            acc[i] += 1 - st[0]
            cnt[i] += 1
    d[cnt > 0] = acc[cnt > 0] / cnt[cnt > 0]
    return d


def plot_buffers(S, max_rows):
    buf = load_buffers(S.suite, [m for m in S.methods if m != "uniform"])
    if not buf:
        print("no plr_state_*.npz yet; skip buffer plots")
        return
    targets = os.path.join(EXP_ROOT, S.suite, "goal_targets.npz")
    tmaps = np.unique(np.load(targets)["original_map_id"]) if os.path.isfile(targets) else np.array([], int)
    diff = train_difficulty(S)
    hard_train = np.flatnonzero(diff > 0) if diff is not None else np.array([], int)
    ms = list(buf)

    # dynamics over epochs
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.4))
    for m in ms:
        curves = {"ess": {}, "seen": {}, "tgt": {}, "hard": {}}
        for run, states in buf[m].items():
            for ep, sc, seen, w, t in states:
                p = weights_of(sc, seen, w, t)
                curves["ess"].setdefault(ep, []).append(1.0 / max((p ** 2).sum(), 1e-12) / len(p))
                curves["seen"].setdefault(ep, []).append(seen.mean())
                if tmaps.size:
                    curves["tgt"].setdefault(ep, []).append(p[tmaps[tmaps < len(p)]].sum() / (tmaps.size / len(p)))
                if hard_train.size:
                    h = hard_train[hard_train < len(p)]
                    curves["hard"].setdefault(ep, []).append(p[h].sum() / (h.size / len(p)))
        for ax, key in zip(axes, ["ess", "seen", "tgt", "hard"]):
            c = curves[key]
            eps = sorted(e for e in c if len(c[e]) == len(buf[m]))
            if eps:
                y = np.array([np.mean(c[e]) for e in eps])
                ax.plot(eps, y, color=COLORS.get(m), label=LABELS[m])
    titles = ["sampling ESS / N", "seen share", f"mass on hard targets / uniform (n={tmaps.size} maps)",
              f"mass on uniform-failed train maps / uniform (n={hard_train.size})"]
    for ax, t in zip(axes, titles):
        ax.set_title(t, fontsize=8)
        ax.set_xlabel("epoch")
    for ax in axes[2:]:
        ax.axhline(1.0, color="k", lw=0.6, ls="--")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(S.out, "buffer_dynamics.png"), dpi=140)
    plt.close(fig)

    # final buffer: seed-mean rank percentile and weights
    final_rank, final_w = {}, {}
    for m in ms:
        ranks, ws = [], []
        for states in buf[m].values():
            ep, sc, seen, w, t = states[-1]
            ranks.append(rank_pct(sc, seen))
            ws.append(weights_of(sc, seen, w, t))
        n = min(len(r) for r in ranks)
        final_rank[m] = np.nanmean(np.stack([r[:n] for r in ranks]), 0)
        final_w[m] = np.mean(np.stack([w[:n] for w in ws]), 0)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for m in ms:
        w = np.sort(final_w[m])[::-1]
        axes[0].plot(np.arange(1, len(w) + 1) / len(w), np.cumsum(w), color=COLORS.get(m), label=LABELS[m])
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.6, label="uniform")
    axes[0].set_xlabel("fraction of maps (highest weight first)")
    axes[0].set_ylabel("cumulative sampling mass")
    axes[0].set_title("sampling concentration (final)", fontsize=9)
    axes[0].legend(fontsize=7)
    k = len(ms)
    rho = np.array([[spearman(final_rank[a], final_rank[b]) for b in ms] for a in ms])
    top = {m: set(np.argsort(-np.nan_to_num(final_rank[m], nan=-1))[:TOP_K]) for m in ms}
    jac = np.array([[len(top[a] & top[b]) / len(top[a] | top[b]) for b in ms] for a in ms])
    for ax, mat, title, lo in [(axes[1], rho, "level-score Spearman ρ (final)", -1), (axes[2], jac, f"top-{TOP_K} overlap (Jaccard)", 0)]:
        im = ax.imshow(mat, cmap="coolwarm" if lo < 0 else "viridis", vmin=lo, vmax=1)
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(k))
        ax.set_yticks(range(k))
        ax.set_xticklabels([LABELS[m] for m in ms], rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels([LABELS[m] for m in ms], fontsize=7)
        ax.set_title(title, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(S.out, "buffer_final.png"), dpi=140)
    plt.close(fig)

    # same maps, each method's rank percentile: union of top maps, ordered by difficulty
    R = np.stack([final_rank[m] for m in ms], 1)
    cand = np.flatnonzero(np.nanmax(np.nan_to_num(R, nan=0), 1) >= 1 - TOP_K / max(1, R.shape[0]))
    cand = np.union1d(cand, tmaps[tmaps < R.shape[0]])
    if 0 < max_rows < len(cand):
        cand = cand[np.argsort(-np.nanstd(R[cand], 1))[:max_rows]]
    dc = None
    if diff is not None:
        dc = np.array([diff[c] if c < len(diff) else np.nan for c in cand])
        order = np.argsort(-np.nan_to_num(dc, nan=-1), kind="stable")
    else:
        order = np.argsort(-np.nanmean(R[cand], 1), kind="stable")
    cand = cand[order]
    ncol = len(ms) + (1 if dc is not None else 0) + 1
    fig, ax = plt.subplots(figsize=(1.0 * ncol + 2, 8))
    cols = [R[cand, i] for i in range(len(ms))]
    names = [LABELS[m] for m in ms]
    if dc is not None:
        cols.append(dc[order])
        names.append("uniform\ntrain fail")
    cols.append(np.isin(cand, tmaps).astype(float))
    names.append("hard\ntarget")
    im = ax.imshow(np.stack(cols, 1), aspect="auto", cmap="magma", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(f"training maps ({len(cand)}: union of top-{TOP_K} + hard targets)")
    ax.set_title("level-score rank percentile per method (1 = sampled most)", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(S.out, "buffer_levels.png"), dpi=140)
    plt.close(fig)

    if diff is None:
        print("no uniform train_zs eval; skip buffer_vs_difficulty.png "
              "(run: plr_suite.py eval --methods uniform --benches train_zs --stage final)")
        return
    fig, axes = plt.subplots(1, len(ms), figsize=(3.2 * len(ms), 3.2), squeeze=False, sharey=True)
    for ax, m in zip(axes[0], ms):
        r = final_rank[m][: len(diff)]
        d = diff[: len(r)]
        ok = np.isfinite(r) & np.isfinite(d)
        ax.scatter(d[ok] + np.random.default_rng(0).uniform(-0.01, 0.01, ok.sum()), r[ok], s=2, alpha=0.3,
                   color=COLORS.get(m))
        bins = np.linspace(0, 1, 6)
        idx = np.digitize(d[ok], bins[1:-1])
        ax.plot([(bins[i] + bins[i + 1]) / 2 for i in range(5)],
                [np.mean(r[ok][idx == i]) if (idx == i).any() else np.nan for i in range(5)], "k-o", ms=3)
        ax.set_title(f"{LABELS[m]}  ρ={spearman(r, d):.2f}", fontsize=9)
        ax.set_xlabel("uniform failure rate (train map)")
    axes[0, 0].set_ylabel("level-score rank percentile")
    fig.tight_layout()
    fig.savefig(os.path.join(S.out, "buffer_vs_difficulty.png"), dpi=140)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", default=os.environ.get("SUITE", "plrsuite"))
    p.add_argument("--methods", nargs="+", default=list(METHODS))
    p.add_argument("--benches", nargs="+", default=list(DEFAULT_BENCHES) + ["train_zs"])
    p.add_argument("--max-rows", type=int, default=0,
                   help="Cap heatmap rows (keeps highest cross-method variance); 0 = all")
    args = p.parse_args()
    S = Suite(args.suite, args.methods, args.benches)
    rows = summarize(S)
    plot_bench_scores(S, rows)
    plot_hard_track(S)
    plot_failures(S, args.max_rows)
    plot_buffers(S, args.max_rows)
    print(f"plots in {S.out}")


if __name__ == "__main__":
    main()
