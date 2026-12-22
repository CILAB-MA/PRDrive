"""Self-imitation with the Jensen-Shannon divergence (Gangwani et al., ICLR 2019).

Reference: "Learning Self-Imitating Diverse Policies", arXiv:1805.10309,
official code github.com/tgangwani/SelfImitationDiverse.

A discriminator D(s, a) separates current rollouts (label 0) from a priority
replay of high-return segments (label 1). Its reward -log(1 - sigmoid(D))
drives a second advantage, computed with a separate critic, and the policy
gradient is mu * g_JS + (1 - mu) * g_env (Eq. 5 of the paper).

Enable with PUFFER_SIL_JS=1. Knobs (env vars):
    PUFFER_SIL_JS_MU            0.8     weight on the JS (self-imitation) gradient
    PUFFER_SIL_JS_CAPACITY      2048    replay size in segments (x rollout_horizon steps)
    PUFFER_SIL_JS_MIN_SIZE      64      segments in replay before JS is applied
    PUFFER_SIL_JS_PRIORITY      return  "return" (lambda-return at segment start) or "segment" (sum of rewards)
    PUFFER_SIL_JS_GOAL_ONLY     0       only admit segments that reach the goal (reward >= TAU)
    PUFFER_SIL_JS_TAU           0.5
    PUFFER_SIL_JS_HIDDEN        256
    PUFFER_SIL_JS_D_LR          1e-4
    PUFFER_SIL_JS_D_STEPS       8       discriminator updates per epoch
    PUFFER_SIL_JS_D_BATCH       4096    samples per side per discriminator update
    PUFFER_SIL_JS_D_ENT         1e-3    discriminator entropy bonus
    PUFFER_SIL_JS_V_LR          3e-4    JS critic learning rate
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _num(name, default):
    v = os.environ.get(name, "")
    return float(v) if v != "" else default


def _flag(name, default=False):
    v = os.environ.get(name, "")
    if v == "":
        return default
    return v.lower() in ("1", "true", "yes", "on")


def enabled():
    return _flag("PUFFER_SIL_JS")


class RunningNorm(nn.Module):
    def __init__(self, dim, clip=5.0):
        super().__init__()
        self.clip = clip
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, x.shape[-1]).float()
        n = x.shape[0]
        b_mean = x.mean(0)
        b_var = x.var(0, unbiased=False)
        delta = b_mean - self.mean
        total = self.count + n
        m2 = self.var * self.count + b_var * n + delta.pow(2) * self.count * n / total
        self.mean.add_(delta * n / total)
        self.var.copy_(m2 / total)
        self.count.copy_(total)

    def forward(self, x):
        return ((x - self.mean) / (self.var.sqrt() + 1e-8)).clamp(-self.clip, self.clip)


def _mlp(in_dim, hidden):
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
        nn.Linear(hidden, 1),
    )


class SegmentReplay:
    """Top-k segments by priority: the paper's trajectory priority queue on fixed-length segments."""

    def __init__(self, capacity, horizon, obs_shape, obs_dtype, act_shape, act_dtype, device):
        self.capacity = capacity
        self.obs = torch.zeros(capacity, horizon, *obs_shape, dtype=obs_dtype, device=device)
        self.act = torch.zeros(capacity, horizon, *act_shape, dtype=act_dtype, device=device)
        self.mask = torch.zeros(capacity, horizon, device=device)
        self.prio = torch.full((capacity,), -float("inf"), device=device)
        self.size = 0

    @torch.no_grad()
    def add(self, obs, act, mask, prio):
        cap = self.capacity
        if prio.numel() == 0:
            return 0
        if prio.numel() > cap:
            top = prio.topk(cap).indices
            obs, act, mask, prio = obs[top], act[top], mask[top], prio[top]
        # Candidates win ties, as newer trajectories do in the reference implementation.
        keep = torch.cat([self.prio, prio + 1e-6]).topk(cap).indices
        new = keep[keep >= cap] - cap
        if new.numel() == 0:
            return 0
        kept_old = torch.zeros(cap, dtype=torch.bool, device=prio.device)
        kept_old[keep[keep < cap]] = True
        free = (~kept_old).nonzero().squeeze(1)
        self.obs[free] = obs[new].to(self.obs.device, self.obs.dtype)
        self.act[free] = act[new].to(self.act.dtype)
        self.mask[free] = mask[new].to(self.mask.dtype)
        self.prio[free] = prio[new]
        self.size = int(torch.isfinite(self.prio).sum())
        return int(new.numel())

    def weights(self):
        """Per-step sampling weights: segment priority shifted to be non-negative, as in the paper."""
        w = self.prio.clone()
        live = torch.isfinite(w)
        w[~live] = 0.0
        if live.any():
            lo = w[live].min()
            if lo < 0:
                w[live] = w[live] - lo
            if w[live].sum() <= 0:
                w[live] = 1.0
        return (w[:, None] * self.mask).flatten()

    def sample(self, n):
        w = self.weights()
        idx = torch.multinomial(w, n, replacement=True)
        obs = self.obs.reshape(-1, *self.obs.shape[2:])[idx]
        act = self.act.reshape(-1, *self.act.shape[2:])[idx]
        return obs, act


class SelfImitationJS(nn.Module):
    def __init__(self, obs_space, atn_space, horizon, device, gamma, gae_lambda):
        super().__init__()
        self.device = device
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.mu = _num("PUFFER_SIL_JS_MU", 0.8)
        self.min_size = int(_num("PUFFER_SIL_JS_MIN_SIZE", 64))
        self.priority = os.environ.get("PUFFER_SIL_JS_PRIORITY", "return") or "return"
        if self.priority not in ("return", "segment"):
            raise ValueError(f"PUFFER_SIL_JS_PRIORITY must be return|segment, got {self.priority!r}")
        self.goal_only = _flag("PUFFER_SIL_JS_GOAL_ONLY")
        self.tau = _num("PUFFER_SIL_JS_TAU", 0.5)
        self.d_steps = int(_num("PUFFER_SIL_JS_D_STEPS", 8))
        self.d_batch = int(_num("PUFFER_SIL_JS_D_BATCH", 4096))
        self.d_ent = _num("PUFFER_SIL_JS_D_ENT", 1e-3)
        hidden = int(_num("PUFFER_SIL_JS_HIDDEN", 256))
        capacity = int(_num("PUFFER_SIL_JS_CAPACITY", 2048))

        self.obs_dim = int(np.prod(obs_space.shape))
        self.nvec = [int(n) for n in atn_space.nvec] if hasattr(atn_space, "nvec") else None
        act_dim = sum(self.nvec) if self.nvec is not None else int(np.prod(atn_space.shape))
        in_dim = self.obs_dim + act_dim

        self.d_norm = RunningNorm(in_dim)
        self.disc = _mlp(in_dim, hidden)
        self.v_norm = RunningNorm(self.obs_dim)
        self.critic = _mlp(self.obs_dim, hidden)
        self.to(device)
        self.d_opt = torch.optim.Adam(self.disc.parameters(), lr=_num("PUFFER_SIL_JS_D_LR", 1e-4), eps=1e-5)
        self.v_opt = torch.optim.Adam(self.critic.parameters(), lr=_num("PUFFER_SIL_JS_V_LR", 3e-4), eps=1e-5)

        from pufferlib.pytorch import numpy_to_torch_dtype_dict

        self.replay = SegmentReplay(
            capacity,
            horizon,
            obs_space.shape,
            numpy_to_torch_dtype_dict[obs_space.dtype],
            atn_space.shape,
            numpy_to_torch_dtype_dict[atn_space.dtype],
            device,
        )
        self.adv = None
        self.ret = None
        self.stats = {}
        print(
            "SIL-JS on"
            f"  mu={self.mu} capacity={capacity}x{horizon} min_size={self.min_size}"
            f"  priority={self.priority} goal_only={int(self.goal_only)} tau={self.tau}"
            f"  d_steps={self.d_steps} d_batch={self.d_batch} d_ent={self.d_ent} hidden={hidden}",
            flush=True,
        )

    @property
    def active(self):
        return self.replay.size >= self.min_size and self.adv is not None

    def _features(self, obs, act):
        obs = obs.reshape(obs.shape[0], -1).to(self.device).float()
        if self.nvec is not None:
            act = act.reshape(act.shape[0], -1).long()
            act = torch.cat(
                [F.one_hot(act[:, i].clamp(0, n - 1), n).float() for i, n in enumerate(self.nvec)], dim=-1
            )
        else:
            act = act.reshape(act.shape[0], -1).float()
        return torch.cat([obs, act], dim=-1)

    def _logits(self, obs, act):
        return self.disc(self.d_norm(self._features(obs, act))).squeeze(-1)

    def _value(self, obs):
        obs = obs.reshape(obs.shape[0], -1).to(self.device).float()
        return self.critic(self.v_norm(obs)).squeeze(-1)

    @torch.no_grad()
    def _chunked(self, fn, *tensors, chunk=65536):
        n = tensors[0].shape[0]
        return torch.cat([fn(*(t[i : i + chunk] for t in tensors)) for i in range(0, n, chunk)])

    @torch.no_grad()
    def prepare(self, observations, actions, rewards, terminals, masks, values, advantages, advantage_fn):
        """Admit good segments to the replay, then compute JS rewards, critic values and advantages."""
        with torch.autocast(device_type="cuda", enabled=False):
            seg_valid = masks.sum(dim=1) > 0
            if self.goal_only:
                seg_valid = seg_valid & (rewards >= self.tau).any(dim=1)
            if self.priority == "return":
                prio = (advantages + values)[:, 0]
            else:
                prio = (rewards * masks).sum(dim=1)
            sel = seg_valid.nonzero().squeeze(1)
            added = self.replay.add(observations[sel.to(observations.device)], actions[sel], masks[sel], prio[sel].float())

            self.stats = {
                "sil_js/replay_size": self.replay.size,
                "sil_js/replay_added": added,
                "sil_js/active": float(self.replay.size >= self.min_size),
            }
            if self.replay.size:
                live = torch.isfinite(self.replay.prio)
                self.stats["sil_js/replay_prio_mean"] = float(self.replay.prio[live].mean())
                self.stats["sil_js/replay_prio_min"] = float(self.replay.prio[live].min())
            if self.replay.size < self.min_size:
                self.adv = None
                return

            S, T = rewards.shape
            flat_obs = observations.reshape(S * T, *observations.shape[2:])
            flat_act = actions.reshape(S * T, *actions.shape[2:])
            self.v_norm.update(flat_obs[masks.flatten().to(flat_obs.device) > 0].to(self.device).float())
            js_rew = self._chunked(lambda o, a: F.softplus(self._logits(o, a)), flat_obs, flat_act)
            js_rew = js_rew.reshape(S, T) * masks
            js_val = self._chunked(self._value, flat_obs).reshape(S, T)
            adv = torch.zeros_like(js_val)
            adv = advantage_fn(js_val, js_rew, terminals, torch.ones_like(js_val), adv)
            self.adv = adv
            self.ret = adv + js_val
            valid = masks > 0
            self.stats["sil_js/reward_mean"] = float(js_rew[valid].mean())
            self.stats["sil_js/value_mean"] = float(js_val[valid].mean())

    def policy_loss(self, idx, ratio, masks, clip_coef):
        """Clipped PPO surrogate on the masked-normalized JS advantage."""
        adv = self.adv[idx]
        valid = adv[masks == 1]
        if valid.numel() > 1:
            adv = (adv - valid.mean()) / (valid.std() + 1e-8)
        adv = adv * masks
        loss1 = -adv * ratio
        loss2 = -adv * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
        return (torch.max(loss1, loss2) * masks).sum() / masks.sum().clamp(min=1)

    def critic_step(self, obs, idx, masks):
        with torch.autocast(device_type="cuda", enabled=False):
            B, T = masks.shape
            value = self._value(obs.reshape(B * T, -1)).reshape(B, T)
            loss = 0.5 * (((value - self.ret[idx]) ** 2) * masks).sum() / masks.sum().clamp(min=1)
            self.v_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
            self.v_opt.step()
        return float(loss.detach())

    def update_discriminator(self, observations, actions, masks):
        """BCE between rollout (0) and return-weighted replay (1): the variational JS bound of Eq. 2."""
        if self.replay.size < self.min_size:
            return self.stats
        with torch.autocast(device_type="cuda", enabled=False):
            S, T = masks.shape
            flat_obs = observations.reshape(S * T, *observations.shape[2:])
            flat_act = actions.reshape(S * T, *actions.shape[2:])
            live = masks.flatten().nonzero().squeeze(1)
            if live.numel() == 0:
                return self.stats
            totals = {"d_loss": 0.0, "d_entropy": 0.0, "d_policy_acc": 0.0, "d_expert_acc": 0.0}
            for _ in range(self.d_steps):
                pick = live[torch.randint(0, live.numel(), (self.d_batch,), device=live.device)]
                pol_x = self._features(flat_obs[pick.to(flat_obs.device)], flat_act[pick])
                exp_obs, exp_act = self.replay.sample(self.d_batch)
                exp_x = self._features(exp_obs, exp_act)
                self.d_norm.update(torch.cat([pol_x, exp_x]))
                pol_l = self.disc(self.d_norm(pol_x)).squeeze(-1)
                exp_l = self.disc(self.d_norm(exp_x)).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(
                    pol_l, torch.zeros_like(pol_l)
                ) + F.binary_cross_entropy_with_logits(exp_l, torch.ones_like(exp_l))
                logits = torch.cat([pol_l, exp_l])
                entropy = ((1.0 - torch.sigmoid(logits)) * logits - F.logsigmoid(logits)).mean()
                loss = loss - self.d_ent * entropy
                self.d_opt.zero_grad(set_to_none=True)
                loss.backward()
                self.d_opt.step()
                totals["d_loss"] += float(loss.detach())
                totals["d_entropy"] += float(entropy.detach())
                totals["d_policy_acc"] += float((pol_l < 0).float().mean())
                totals["d_expert_acc"] += float((exp_l > 0).float().mean())
            for k, v in totals.items():
                self.stats["sil_js/" + k] = v / self.d_steps
        return self.stats
