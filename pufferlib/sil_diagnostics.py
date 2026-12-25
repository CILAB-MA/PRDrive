"""Passive per-map/slot diagnostics for Drive. Negative keys denote tracked cars."""

from collections import Counter
import numpy as np
import torch


def diversity(keys, actions=None):
    keys = np.asarray(keys)
    if not len(keys):
        return {"samples": 0, "vehicles": 0}
    _, counts = np.unique(keys, return_counts=True)
    p = counts / len(keys)
    out = dict(
        samples=len(keys),
        vehicles=len(p),
        effective_vehicles=float(np.exp(-p @ np.log(p))),
        top1_share=float(p.max()),
        top10_share=float(np.sort(p)[-10:].sum()),
    )
    if actions is not None:
        # exp(H(action | vehicle)), using the joint discrete action, not its marginals.
        pairs = np.column_stack([keys, actions.reshape(len(keys), -1)])
        q = np.unique(pairs, axis=0, return_counts=True)[1] / len(keys)
        out["effective_actions_per_vehicle"] = float(np.exp(-q @ np.log(q) + p @ np.log(p)))
    return out


def gradient_stats(losses, keys, params, limit=4):
    # First distinct IDs in the already randomized replay minibatch. No RNG draws.
    params = [p for p in params if p.requires_grad]
    ids = list(dict.fromkeys(keys.detach().cpu().tolist()))
    ids = [k for k in ids if k]
    ids.sort(key=lambda k: k > 0)
    vectors, hard = [], []
    for k in ids[:limit]:
        grad = torch.autograd.grad(losses[keys == k].mean(), params, retain_graph=True, allow_unused=True)
        v = torch.cat(
            [(torch.zeros_like(p) if g is None else g).detach().float().ravel() for p, g in zip(params, grad)]
        )
        norm = v.norm()
        if torch.isfinite(norm) and norm > 1e-10:
            vectors.append(v / norm)
            hard.append(k < 0)
    result = {"vehicles": len(vectors)}
    if len(vectors) >= 2:
        z = torch.stack(vectors)
        a, b = torch.triu_indices(len(z), len(z), 1)
        c = (z @ z.T).cpu()[a, b]
        h = torch.tensor(hard)
        for tag, values in [("", c), ("hard_", c[h[a] & h[b]])]:
            result[tag + "pairs"] = len(values)
            if len(values):
                result[tag + "cosine"] = float(values.mean())
                result[tag + "conflict_rate"] = float((values < 0).float().mean())
    return result


class DriveDiagnostics:
    def __init__(self, agents, template, capacity, interval):
        self.prev = np.zeros(agents, np.int64)
        self.ended = np.zeros(agents, bool)
        self.last = {}
        self.totals = Counter()
        self.keys = torch.zeros_like(template, dtype=torch.long)
        self.ring = torch.zeros(capacity, device=template.device, dtype=torch.long)
        self.interval = interval
        self.grad = {}
        self.draws = []

    def observe(self, sl, rows, step, ids, reward, done, trunc, threshold):
        # Returned reward belongs to the preceding observation, including across resampling.
        old = self.prev[sl]
        ended = self.ended[sl]
        r = np.asarray(reward).reshape(-1)
        t = np.asarray(trunc, bool).reshape(-1)
        goal = r >= threshold
        finish = np.asarray(done, bool).reshape(-1) | t | goal
        for j in np.flatnonzero(finish & ~ended & (old != 0)):
            k = int(old[j])
            for group in ("all", "hard") if k < 0 else ("all",):
                if self.last.get(k, False):
                    self.totals[group + "_after_success"] += 1
                    self.totals[group + "_retained"] += int(goal[j])
            self.last[k] = bool(goal[j])
        ended[:] = (ended | finish) & ~t & (old == ids)
        old[:] = ids
        self.keys[rows, step] = torch.as_tensor(ids, device=self.keys.device)

    def ingest(self, select, pick, ptr):
        ids = self.keys[select]
        if pick is not None:
            ids = ids[pick]
        self.ring[(torch.arange(len(ids), device=ids.device) + ptr) % len(self.ring)] = ids

    def replay(self, epoch, idx, mask, losses, policy):
        keys = self.ring[idx[mask]]
        self.draws.append(keys.detach())
        if epoch % self.interval == 0 and not self.grad and not torch.distributed.is_initialized():
            self.grad = gradient_stats(losses, keys, policy.parameters())

    def report(self, size, actions):
        out = {}
        for g in ("all", "hard"):
            n = self.totals[g + "_after_success"]
            out[f"retention/{g}_pairs"] = n
            if n:
                out[f"retention/{g}_success"] = self.totals[g + "_retained"] / n
        for k, v in self.grad.items():
            out["sil_gradient/" + k] = v
        self.grad = {}
        if size:
            buf = self.ring[:size].cpu().numpy()
            for tag, keys in [
                ("buffer", buf),
                ("replay", torch.cat(self.draws).cpu().numpy() if self.draws else np.array([])),
            ]:
                if not len(keys):
                    continue
                out[f"sil_{tag}/hard_share"] = float(np.mean(keys < 0))
                out[f"sil_{tag}/identified_share"] = float(np.mean(keys != 0))
                for group, keep in [("all", keys != 0), ("hard", keys < 0)]:
                    acts = None
                    if tag == "buffer" and keep.any():
                        acts = actions[:size].detach().cpu().numpy()[keep]
                    for k, v in diversity(keys[keep], acts).items():
                        out[f"sil_{tag}/{group}_{k}"] = v
        self.draws.clear()
        return out
