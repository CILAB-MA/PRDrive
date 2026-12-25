
import copy

import numpy as np

from pufferlib.ocean.benchmark.structure import (
    FAIL_CAR_EMA,
    MIN_OUTCOME_EPISODES,
    episode_live_mask,
)


class LevelSampler:
    def __init__(
        self,
        num_maps,
        strategy="prioritized",  # "prioritized" or "uniform"
        score_transform="rank",  # "rank" or "power". Rank is required for negative MaxMC scores.
        temperature=2.0,  # beta: rank/power temperature
        staleness_coef=0.3,  # mix weight on staleness vs score
        staleness_transform="power",
        staleness_temperature=1.0,
        rho=0.2,  # fraction of maps that must be seen before replay can start
        nu=0.5,  # once past rho, probability of replaying vs. sampling unseen
        alpha=1.0,  # score EMA rate: new = (1 - alpha) * old + alpha * latest
        eps=1e-3,  # power-transform smoothing so a never-updated score isn't exactly 0
        seed=None,
        score_aggregate="mean",  # how per-agent scores collapse to one map score
        gae_gamma=0.99,  # discount used by MaxMC
        max_controlled_agents=32,  # per-vehicle MaxMC R_max slots, matching Drive max_controlled_agents
        invert_scores=False,  # if True, rank low stored scores first (episode return)
        racgen_stagnation_penalty=0.05,  # subtracted once per car for each visit whose return did not rise
        lse_initial_beta=1.5,  # LSE sharpness at epoch 0. High beta tracks the worst car.
        lse_final_beta=50.0,  # LSE sharpness at the last epoch.
    ):
        self.num_maps = int(num_maps)
        self.strategy = strategy
        self.score_transform = score_transform
        self.temperature = float(temperature)
        self.staleness_coef = float(staleness_coef)
        self.staleness_transform = staleness_transform
        self.staleness_temperature = float(staleness_temperature)
        self.rho = float(rho)
        self.nu = float(nu)
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.score_aggregate = score_aggregate
        self.gae_gamma = float(gae_gamma)
        self.max_controlled_agents = int(max_controlled_agents)
        self.invert_scores = bool(invert_scores)
        self.racgen_stagnation_penalty = float(racgen_stagnation_penalty)
        self.lse_initial_beta = float(lse_initial_beta)
        self.lse_final_beta = float(lse_final_beta)
        self.epoch = 0
        self.total_epochs = 1
        self._rng = np.random.default_rng(seed)

        self.scores = np.zeros(self.num_maps, dtype=np.float64)
        self.staleness = np.zeros(self.num_maps, dtype=np.float64)
        self.seen = np.zeros(self.num_maps, dtype=bool)
        self.visits = np.zeros(self.num_maps, dtype=np.int64)

        # C caps controllable agents at MAX_AGENTS=32; training npy max is also 32.
        self.max_returns = np.zeros((self.num_maps, self.max_controlled_agents), dtype=np.float64)
        self.max_return_valid = np.zeros((self.num_maps, self.max_controlled_agents), dtype=bool)
        # Previous per-car discounted return, and how many visits in a row failed to beat it.
        self.racgen_return = np.zeros((self.num_maps, self.max_controlled_agents), dtype=np.float64)
        self.racgen_return_valid = np.zeros((self.num_maps, self.max_controlled_agents), dtype=bool)
        self.racgen_stall = np.zeros((self.num_maps, self.max_controlled_agents), dtype=np.int32)
        self._next_index = 0
        self._queue_snapshot = None
        self._pending_queue = None

    def set_progress(self, epoch, total_epochs):
        """Training update index and planned update count, for the beta schedule."""
        self.epoch = int(epoch)
        total = int(total_epochs)
        self.total_epochs = total if total > 0 else 1

    # ---- weighting -------------------------------------------------

    def _transform(self, transform, temperature, values):
        values = np.asarray(values, dtype=np.float64)
        if transform == "power":
            e = 0.0 if self.staleness_coef > 0 else self.eps
            return (values + e) ** (1.0 / temperature)
        order = np.flip(values.argsort())
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(order)) + 1
        return 1.0 / (ranks ** (1.0 / temperature))

    def sample_weights(self):
        score_values = np.array(self.scores, copy=True)
        if self.invert_scores:
            score_values = -score_values
        if self.score_transform == "rank":
            score_values[~self.seen] = -np.inf
        weights = self._transform(self.score_transform, self.temperature, score_values)
        weights = weights * self.seen
        total = weights.sum()
        if total > 0:
            weights = weights / total
        if self.staleness_coef > 0:
            staleness_weights = self._transform(
                self.staleness_transform, self.staleness_temperature, self.staleness
            )
            staleness_weights = staleness_weights * self.seen
            s_total = staleness_weights.sum()
            if s_total > 0:
                staleness_weights = staleness_weights / s_total
            weights = (1 - self.staleness_coef) * weights + self.staleness_coef * staleness_weights
        return weights

    def sample(self):
        if self.strategy == "sequential":
            map_id = int(self._next_index % self.num_maps)
            self._next_index += 1
        elif self.strategy == "uniform":
            map_id = int(self._rng.integers(self.num_maps))
        else:
            num_unseen = int((~self.seen).sum())
            proportion_seen = (self.num_maps - num_unseen) / self.num_maps
            if proportion_seen >= self.rho and (
                self._rng.random() > self.nu or proportion_seen >= 1.0
            ):
                weights = np.maximum(self.sample_weights(), 0.0)
                total = float(weights.sum())
                if total > 0 and np.isfinite(total):
                    map_id = int(self._rng.choice(self.num_maps, p=weights / total))
                else:
                    map_id = int(self._rng.integers(self.num_maps))
            else:
                map_id = int(self._rng.choice(np.flatnonzero(~self.seen)))
        self.staleness += 1
        self.staleness[map_id] = 0
        self.visits[map_id] += 1
        return map_id

    def _sampler_snapshot(self):
        return (
            copy.deepcopy(self._rng.bit_generator.state),
            int(self._next_index),
            self.staleness.copy(),
            self.visits.copy(),
        )

    def _restore_sampler(self, snapshot):
        state, nxt, staleness, visits = snapshot
        self._rng.bit_generator.state = state
        self._next_index = nxt
        self.staleness[:] = staleness
        self.visits[:] = visits

    def sample_queue(self, agent_counts, agent_budget, count_slack=4):
        """Maps for one batch, longer than the file's agent sum.

        C opens this list in order and stops when the live controllable count
        reaches the budget. The last map can run past that budget; C then
        log-replays the overflow cars. The file count is higher than the live
        count, so a queue that stops at the file sum runs out and C fills the
        rest with random maps. count_slack keeps the file sum going past the
        budget so the live count can reach it first.

        sample() runs for the whole list. commit_played_maps keeps the visit
        and staleness updates only for the prefix C actually opened.
        """
        agent_counts = np.asarray(agent_counts)
        budget = int(agent_budget)
        target = budget * max(1, int(count_slack))
        self._queue_snapshot = self._sampler_snapshot()
        chosen = []
        total = 0
        for _ in range(self.num_maps):
            map_id = self.sample()
            chosen.append(int(map_id))
            total += int(agent_counts[map_id])
            if total >= target:
                break
        self._pending_queue = np.asarray(chosen, dtype=np.int32)
        return self._pending_queue

    def commit_played_maps(self, map_ids):
        """Drop visit bookkeeping for queued maps C never opened."""
        snapshot = self._queue_snapshot
        queue = self._pending_queue
        if snapshot is None or queue is None:
            return
        used = np.asarray(map_ids, dtype=np.int64).reshape(-1)
        j = 0
        consumed = 0
        for i, mid in enumerate(queue.tolist()):
            if j < used.shape[0] and int(mid) == int(used[j]):
                j += 1
                consumed = i + 1
                if j == used.shape[0]:
                    break
        self._restore_sampler(snapshot)
        for _ in range(consumed):
            self.sample()
        self._queue_snapshot = None
        self._pending_queue = None

    # ---- feeding results back in --------------------------------------

    def update(self, map_id, score):
        """Record one map or a batch of (map_id, score) pairs after they were played."""
        map_ids = np.asarray(map_id, dtype=np.int64).reshape(-1)
        scores = np.asarray(score, dtype=np.float64).reshape(-1)
        if map_ids.shape[0] != scores.shape[0]:
            raise ValueError("map_id and score must have the same length")
        for mid, sc in zip(map_ids, scores):
            mid = int(mid)
            if not (0 <= mid < self.num_maps):
                raise ValueError(f"map_id {mid} out of range [0, {self.num_maps})")
            self.seen[mid] = True
            self.scores[mid] = (1 - self.alpha) * self.scores[mid] + self.alpha * float(sc)

    def score(
        self,
        map_id,
        score_function,
        rewards=None,
        values=None,
        dones=None,
        successes=None,
        unsafe=None,
    ):
        name = _score_key(score_function)
        map_id = int(map_id)
        if name == "max_mc": # should be rank score transform
            rewards = np.asarray(rewards)
            n_agents = 1 if rewards.ndim < 2 else int(rewards.shape[1])
            n_store = min(n_agents, self.max_returns.shape[1])
            prev = np.full(n_agents, -np.inf, dtype=np.float64)
            valid = self.max_return_valid[map_id, :n_store]
            prev[:n_store] = np.where(valid, self.max_returns[map_id, :n_store], -np.inf)
            agent_scores, new_max = compute_max_mc(
                rewards, values, dones, prev, gamma=self.gae_gamma
            )
            new_max = np.asarray(new_max, dtype=np.float64).reshape(-1)
            self.max_returns[map_id, :n_store] = new_max[:n_store]
            self.max_return_valid[map_id, :n_store] = True
            stored = np.asarray(agent_scores, dtype=np.float64).reshape(-1)[:n_store]
            reduced = self._reduce_scores(stored)
            self.update(map_id, reduced)
            return float(self.scores[map_id])
        elif name in ("learnability", "learnability_hard"):
            per_agent = compute_learnability(
                successes, dones, unsafe=unsafe if name == "learnability_hard" else None
            )
            reduced = self._reduce_scores(per_agent)
            self.update(map_id, reduced)
            return float(self.scores[map_id])
        elif name == "racgen":
            per_car = self._racgen_car_scores(
                map_id, discounted_returns(rewards, dones, gamma=self.gae_gamma)
            )
            reduced = self._reduce_scores(per_car)
            self.update(map_id, reduced)
            return float(self.scores[map_id])
        raise ValueError(f"Unknown score function: {score_function!r}")

    def score_repeats(self, map_id, score_function, repeats):
        """Score every copy of one map, then reduce across vehicles once.

        Each vehicle's value is its metric on all copies. Learnability uses one
        success rate over every episode in every copy, then p(1-p). MaxMC
        averages the per-copy vehicle scores, carrying the best return forward.
        RACGEN averages each vehicle's discounted return, then negates it so a
        worse return ranks first. A visit that does not beat that car's previous
        return also subtracts racgen_stagnation_penalty once for each such visit
        in a row. An improvement clears that count. Mean, CVaR, or LSE is applied once.
        """
        name = _score_key(score_function)
        map_id = int(map_id)
        if not repeats:
            self.update(map_id, 0.0)
            return float(self.scores[map_id])
        if name == "max_mc":
            per_car = self._mean_repeated_max_mc(map_id, repeats)
        elif name in ("learnability", "learnability_hard"):
            use_unsafe = name == "learnability_hard"
            per_car = _pooled_learnability(repeats, use_unsafe=use_unsafe)
        elif name == "racgen":
            per_car = self._racgen_car_scores(map_id, _mean_repeated_returns(repeats, self.gae_gamma))
        else:
            raise ValueError(f"Unknown score function: {score_function!r}")
        reduced = self._reduce_scores(per_car)
        self.update(map_id, reduced)
        return float(self.scores[map_id])

    def _reduce_scores(self, scores):
        return reduce_agent_scores(
            scores,
            self.score_aggregate,
            self.invert_scores,
            self.epoch,
            self.total_epochs,
            lse_initial_beta=self.lse_initial_beta,
            lse_final_beta=self.lse_final_beta,
        )

    def _racgen_car_scores(self, map_id, returns):
        """−return, minus a small penalty for each consecutive visit with no improvement.

        The first visit has no previous return, so it is only −return. A later
        visit with return <= the stored return increments that car's stall count.
        A strictly higher return sets the count back to zero.
        """
        returns = np.asarray(returns, dtype=np.float64).reshape(-1)
        scores = -returns
        n = min(int(returns.shape[0]), self.racgen_return.shape[1])
        if n == 0:
            return scores
        valid = self.racgen_return_valid[map_id, :n]
        stagnant = valid & (returns[:n] <= self.racgen_return[map_id, :n])
        self.racgen_stall[map_id, :n] = np.where(stagnant, self.racgen_stall[map_id, :n] + 1, 0).astype(np.int32)
        scores[:n] -= self.racgen_stagnation_penalty * self.racgen_stall[map_id, :n]
        self.racgen_return[map_id, :n] = returns[:n]
        self.racgen_return_valid[map_id, :n] = True
        return scores

    def _mean_repeated_max_mc(self, map_id, repeats):
        width = min(_agent_count(rewards) for rewards, _values, _dones in repeats)
        total = None
        counted = 0
        new_max = None
        for rewards, values, dones in repeats:
            rewards = np.asarray(rewards, dtype=np.float64)[:, :width]
            values = np.asarray(values, dtype=np.float64)[:, :width]
            dones = np.asarray(dones, dtype=np.float64)[:, :width]
            n_store = min(width, self.max_returns.shape[1])
            prev = np.full(width, -np.inf, dtype=np.float64)
            valid = self.max_return_valid[map_id, :n_store]
            prev[:n_store] = np.where(valid, self.max_returns[map_id, :n_store], -np.inf)
            if new_max is not None:
                prev[: new_max.shape[0]] = new_max
            agent_scores, new_max = compute_max_mc(
                rewards, values, dones, prev, gamma=self.gae_gamma
            )
            agent_scores = np.asarray(agent_scores, dtype=np.float64).reshape(-1)[:width]
            new_max = np.asarray(new_max, dtype=np.float64).reshape(-1)[:width]
            total = agent_scores if total is None else total + agent_scores
            counted += 1
        if new_max is not None:
            n_store = min(new_max.shape[0], self.max_returns.shape[1])
            self.max_returns[map_id, :n_store] = new_max[:n_store]
            self.max_return_valid[map_id, :n_store] = True
        if total is None or counted == 0:
            return np.zeros(0, dtype=np.float64)
        return total / counted


def reduce_agent_scores(
    scores, aggregate, invert_scores, epoch, total_epochs, lse_initial_beta=1.5, lse_final_beta=50.0
):
    """Collapse per-vehicle scores. High scores rank first unless invert_scores."""
    stored = np.asarray(scores, dtype=np.float64).reshape(-1)
    if stored.size == 0:
        return 0.0
    if aggregate == "top":
        return float(stored.min() if invert_scores else stored.max())
    if aggregate == "mean":
        return float(stored.mean())
    if aggregate == "cvar":
        alpha = 0.1
        k = max(1, int(np.ceil(alpha * stored.size)))
        ordered = np.sort(stored)
        # Hard tail: high score → upper; inverted return → lower.
        return float(ordered[:k].mean() if invert_scores else ordered[-k:].mean())
    if aggregate == "lse_beta":
        beta = beta_scheduler(
            epoch, total_epochs, initial_beta=lse_initial_beta, final_beta=lse_final_beta
        )
        return aggregate_lse_beta(stored, beta)
    raise ValueError(f"Unknown score aggregate: {aggregate!r}")

def aggregate_lse_beta(scores, beta):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return 0.0
    if abs(beta) < 1e-8:
        return float(scores.mean())
    x = beta * scores
    x_max = np.max(x)
    return float((x_max + np.log(np.exp(x - x_max).mean())) / beta)

def beta_scheduler(epoch, total_epochs, initial_beta=1.5, final_beta=50.0, scheduling="exponential"):
    """Map training progress to the LSE beta.

    exponential is 1 - exp(-5t). It leaves the initial beta quickly and sits
    near final_beta for the rest of training. linear and cosine still arrive
    at final_beta only at the last epoch.
    """
    total = float(total_epochs) if total_epochs else 1.0
    t = float(epoch) / total
    span = float(final_beta) - float(initial_beta)
    if scheduling == "linear":
        return float(initial_beta) + span * t
    if scheduling == "cosine":
        return float(initial_beta) + span * (1.0 - np.cos(np.pi * t)) / 2.0
    if scheduling == "exponential":
        return float(initial_beta) + span * (1.0 - np.exp(-5.0 * t))
    raise ValueError(f"Unknown scheduling: {scheduling!r}")

def _split_sampler_state(state):
    if isinstance(state, dict):
        return (
            state["scores"],
            state["seen"],
            state.get("fail_ema"),
            state.get("coll_ema"),
            state.get("hit_ema"),
            state.get("outcome_n"),
        )
    scores, seen = state[0], state[1]
    if len(state) >= 6:
        return scores, seen, state[2], state[3], state[4], state[5]
    if len(state) >= 5:
        return scores, seen, state[2], state[3], None, state[4]
    return scores, seen, None, None, None, None


def merge_sampler_states(states):
    states = list(states)
    if not states:
        return None
    first = _split_sampler_state(states[0])
    num_maps = int(np.asarray(first[0]).shape[0])
    score_sum = np.zeros(num_maps, dtype=np.float64)
    seen_count = np.zeros(num_maps, dtype=np.float64)
    visit_sum = np.zeros(num_maps, dtype=np.int64)
    have_visits = False
    fail_sum = coll_sum = hit_sum = n_sum = None
    n_agents = None
    for state in states:
        scores, seen, fail_ema, coll_ema, hit_ema, outcome_n = _split_sampler_state(state)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        seen = np.asarray(seen, dtype=bool).reshape(-1)
        if scores.shape[0] != num_maps or seen.shape[0] != num_maps:
            raise ValueError("all sampler states must have the same num_maps")
        score_sum += np.where(seen, scores, 0.0)
        seen_count += seen.astype(np.float64)
        if isinstance(state, dict) and state.get("visits") is not None:
            visits = np.asarray(state["visits"], dtype=np.int64).reshape(-1)
            if visits.shape[0] != num_maps:
                raise ValueError("all sampler states must have the same num_maps")
            visit_sum += visits
            have_visits = True
        if fail_ema is None or coll_ema is None or outcome_n is None:
            continue
        fail_ema = np.asarray(fail_ema, dtype=np.float64)
        coll_ema = np.asarray(coll_ema, dtype=np.float64)
        outcome_n = np.asarray(outcome_n, dtype=np.float64)
        if hit_ema is None:
            hit_ema = np.zeros_like(fail_ema)
        else:
            hit_ema = np.asarray(hit_ema, dtype=np.float64)
        if fail_ema.shape != coll_ema.shape or fail_ema.shape != outcome_n.shape or fail_ema.shape != hit_ema.shape:
            raise ValueError("fail_ema, coll_ema, hit_ema, and outcome_n must match")
        if fail_sum is None:
            n_agents = fail_ema.shape[1] if fail_ema.ndim == 2 else 1
            fail_sum = np.zeros((num_maps, n_agents), dtype=np.float64)
            coll_sum = np.zeros_like(fail_sum)
            hit_sum = np.zeros_like(fail_sum)
            n_sum = np.zeros_like(fail_sum)
        fail_sum += fail_ema * outcome_n
        coll_sum += coll_ema * outcome_n
        hit_sum += hit_ema * outcome_n
        n_sum += outcome_n
    merged_seen = seen_count > 0
    merged_scores = np.zeros(num_maps, dtype=np.float64)
    np.divide(score_sum, seen_count, out=merged_scores, where=merged_seen)
    if fail_sum is None:
        if not have_visits:
            return merged_scores, merged_seen
        return {"scores": merged_scores, "seen": merged_seen, "visits": visit_sum}
    merged_fail = np.zeros_like(fail_sum)
    merged_coll = np.zeros_like(coll_sum)
    merged_hit = np.zeros_like(hit_sum)
    np.divide(fail_sum, n_sum, out=merged_fail, where=n_sum > 0)
    np.divide(coll_sum, n_sum, out=merged_coll, where=n_sum > 0)
    np.divide(hit_sum, n_sum, out=merged_hit, where=n_sum > 0)
    merged = {
        "scores": merged_scores,
        "seen": merged_seen,
        "fail_ema": merged_fail,
        "coll_ema": merged_coll,
        "hit_ema": merged_hit,
        "outcome_n": n_sum,
    }
    if have_visits:
        merged["visits"] = visit_sum
    return merged


def score_replay_weights(
    scores, seen, score_transform="rank", temperature=2.0, eps=1e-3, invert_scores=False
):
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    seen = np.asarray(seen, dtype=bool).reshape(-1)
    sampler = LevelSampler(
        num_maps=int(scores.shape[0]),
        score_transform=score_transform,
        temperature=temperature,
        staleness_coef=0.0,
        eps=eps,
        invert_scores=invert_scores,
    )
    sampler.scores = np.array(scores, copy=True)
    sampler.seen = np.array(seen, copy=True)
    return sampler.sample_weights()


def formula_replay_weights(
    scores,
    seen,
    temperature=2.0,
    staleness_coef=0.0,
    score_transform="rank",
    eps=1e-3,
    invert_scores=False,
):
    """Rank weights mixed with a uniform draw over seen maps.

    Live staleness is a per-worker clock and is not what this mixes in.
    ``staleness_coef`` here is the uniform-replay share used when comparing
    a checkpoint's current top maps to cumulative visits.
    """
    rank_weights = score_replay_weights(
        scores,
        seen,
        score_transform=score_transform,
        temperature=temperature,
        eps=eps,
        invert_scores=invert_scores,
    )
    rho = float(staleness_coef)
    seen = np.asarray(seen, dtype=bool).reshape(-1)
    if rho <= 0.0 or not seen.any():
        return rank_weights
    uniform = seen.astype(np.float64)
    uniform /= uniform.sum()
    return (1.0 - rho) * rank_weights + rho * uniform


def _rankdata(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.shape[0], dtype=np.float64)
    sorted_vals = values[order]
    start = 0
    while start < sorted_vals.shape[0]:
        stop = start + 1
        while stop < sorted_vals.shape[0] and sorted_vals[stop] == sorted_vals[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * ((start + 1) + stop)
        start = stop
    return ranks


def _spearman(x, y):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.shape[0] < 3 or x.shape[0] != y.shape[0]:
        return float("nan")
    rx = _rankdata(x)
    ry = _rankdata(y)
    if float(rx.std()) == 0.0 or float(ry.std()) == 0.0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _gini(values):
    x = np.sort(np.asarray(values, dtype=np.float64).reshape(-1))
    total = float(x.sum()) if x.size else 0.0
    if x.size == 0 or total <= 0.0:
        return float("nan")
    index = np.arange(1, x.size + 1, dtype=np.float64)
    return float((2.0 * np.sum(index * x) / (x.size * total)) - (x.size + 1) / x.size)


def _top_ids(scores, seen, k, invert_scores=False):
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    seen = np.asarray(seen, dtype=bool).reshape(-1)
    ids = np.flatnonzero(seen[: min(scores.shape[0], seen.shape[0])])
    if ids.size == 0:
        return ids
    k = min(max(int(k), 1), int(ids.size))
    values = scores[ids]
    if invert_scores:
        values = -values
    order = np.argsort(values, kind="mergesort")
    return ids[order[-k:]]


def _mass(weights, ids):
    if weights is None or ids.size == 0:
        return float("nan")
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if ids.max() >= weights.shape[0]:
        return float("nan")
    total = float(weights.sum())
    if total <= 0.0 or not np.isfinite(total):
        return float("nan")
    return float(weights[ids].sum() / total)


def _visit_share(visits, ids):
    if visits is None or ids.size == 0:
        return float("nan")
    visits = np.asarray(visits, dtype=np.float64).reshape(-1)
    total = float(visits.sum())
    if total <= 0.0 or ids.max() >= visits.shape[0]:
        return float("nan")
    return float(visits[ids].sum() / total)


def _fail_masks(fail_ema, outcome_n, n_maps):
    if fail_ema is None or outcome_n is None:
        return None, None
    fail = np.asarray(fail_ema, dtype=np.float64)
    outcome = np.asarray(outcome_n, dtype=np.float64)
    if fail.ndim != 2 or fail.shape != outcome.shape or fail.shape[0] != n_maps:
        return None, None
    valid = outcome >= float(MIN_OUTCOME_EPISODES)
    bad = (fail > float(FAIL_CAR_EMA)) & valid
    labeled = valid.sum(axis=1) > 0
    n_bad = bad.sum(axis=1)
    return labeled & (n_bad == 1), labeled & (n_bad >= 2)


def sampling_track_stats(
    scores,
    seen,
    visits=None,
    sample_weights=None,
    temperature=2.0,
    staleness_coef=0.0,
    invert_scores=False,
    score_transform="rank",
    fail_ema=None,
    outcome_n=None,
    k=200,
):
    """Current-score sampling mass against cumulative map draws.

    ``formula_*`` rebuilds rank weights and mixes ``staleness_coef`` as a
    uniform draw over seen maps. ``live_*`` uses the workers' actual
    ``sample_weights`` when a checkpoint stored them. ``visit_*`` is the
    share of draws recorded since the visit counter started.
    """
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    seen = np.asarray(seen, dtype=bool).reshape(-1)
    n_maps = int(scores.shape[0])
    formula = formula_replay_weights(
        scores,
        seen,
        temperature=temperature,
        staleness_coef=staleness_coef,
        score_transform=score_transform,
        invert_scores=invert_scores,
    )
    top = _top_ids(scores, seen, k, invert_scores=invert_scores)
    lf, gs = _fail_masks(fail_ema, outcome_n, n_maps)
    lf_ids = np.flatnonzero(lf) if lf is not None else np.asarray([], dtype=np.int64)
    gs_ids = np.flatnonzero(gs) if gs is not None else np.asarray([], dtype=np.int64)
    visit_values = None if visits is None else np.asarray(visits, dtype=np.float64).reshape(-1)
    spearman = float("nan")
    gini = float("nan")
    if visit_values is not None and visit_values.shape[0] == n_maps:
        support = seen[:n_maps] & np.isfinite(scores)
        if int(support.sum()) >= 3 and float(visit_values[support].sum()) > 0.0:
            spearman = _spearman(scores[support], visit_values[support])
            gini = _gini(visit_values[support])
    top_lf = float("nan")
    if lf is not None and top.size:
        top_lf = float(lf[top].mean())
    n_visits = float(visit_values.sum()) if visit_values is not None else float("nan")
    return {
        "formula_top200": _mass(formula, top),
        "live_top200": _mass(sample_weights, top),
        "visit_top200": _visit_share(visit_values, top),
        "formula_lf": _mass(formula, lf_ids),
        "live_lf": _mass(sample_weights, lf_ids),
        "visit_lf": _visit_share(visit_values, lf_ids),
        "formula_gs": _mass(formula, gs_ids),
        "visit_gs": _visit_share(visit_values, gs_ids),
        "score_visit_spearman": spearman,
        "visit_gini": gini,
        "top200_lf_share": top_lf,
        "n_visits": n_visits,
        "n_lf": float(lf_ids.size) if lf is not None else float("nan"),
        "n_seen": float(seen.sum()),
    }


# CL4AD 10K: β is rank temperature, ρ is staleness coefficient.
# Appendix E.3: MaxMC 10K uses β=4; 1K/80K use β=2.
PLR_SCORE_HYPERS = {
    "max_mc": (2.0, 0.3),
    "learnability": (2.0, 0.1),
    "learnability_hard": (2.0, 0.1),
    "return": (2.0, 0.3),
    # One failing car's collision EMA. β=1 so that tail is actually replayed.
    "localized_coll": (1.0, 0.1),
    # RACGEN: replay the lower tail of discounted returns. β=1 so that tail is sampled.
    "racgen": (1.0, 0.1),
}


def _score_key(score_function):
    name = str(score_function).strip().lower().replace("-", "_")
    if name in ("maxmc", "max_mc"):
        return "max_mc"
    if name in ("learn_hard", "learnability_hard"):
        return "learnability_hard"
    if name in ("learn", "learnability"):
        return "learnability"
    if name in ("return", "episode_return"):
        return "return"
    if name in ("localized_coll", "coll_ema", "one_car_coll"):
        return "localized_coll"
    if name in ("racgen", "risk", "risk_return"):
        return "racgen"
    return name


def plr_hypers_for_score(map_score, temperature=None, staleness_coef=None):
    """CL4AD 10K (β, ρ) for a map score. Explicit values win over the preset."""
    beta, rho = PLR_SCORE_HYPERS.get(_score_key(map_score), (2.0, 0.3))
    if temperature is not None:
        beta = float(temperature)
    if staleness_coef is not None:
        rho = float(staleness_coef)
    return beta, rho


def discounted_returns(rewards, dones, gamma=0.99):
    """Per-vehicle mean discounted return. An open tail counts as one episode."""
    rewards = np.asarray(rewards, dtype=np.float64)
    dones = np.asarray(dones, dtype=np.float64)
    if rewards.ndim == 1:
        rewards = rewards[:, None]
        dones = dones[:, None]
    if rewards.shape != dones.shape:
        raise ValueError("rewards and dones must have the same shape")
    if rewards.size == 0:
        return np.zeros(0, dtype=np.float64)
    live, finish = episode_live_mask(dones)
    _, agents = rewards.shape
    partial = np.zeros(agents, dtype=np.float64)
    discount = np.ones(agents, dtype=np.float64)
    steps = np.zeros(agents, dtype=np.float64)
    total = np.zeros(agents, dtype=np.float64)
    counted = np.zeros(agents, dtype=np.float64)
    gamma = float(gamma)
    for t in range(rewards.shape[0]):
        partial = np.where(live[t], partial + discount * rewards[t], partial)
        discount = np.where(live[t], discount * gamma, discount)
        steps = np.where(live[t], steps + 1.0, steps)
        total = np.where(finish[t], total + partial, total)
        counted = np.where(finish[t], counted + 1.0, counted)
        partial = np.where(finish[t], 0.0, partial)
        discount = np.where(finish[t], 1.0, discount)
        steps = np.where(finish[t], 0.0, steps)
    open_tail = steps > 0
    total = np.where(open_tail, total + partial, total)
    counted = np.where(open_tail, counted + 1.0, counted)
    counted = np.maximum(counted, 1.0)
    return total / counted


def _mean_repeated_returns(repeats, gamma):
    width = min(_agent_count(rewards) for rewards, _dones in repeats)
    total = None
    counted = 0
    for rewards, dones in repeats:
        rewards = np.asarray(rewards, dtype=np.float64)[:, :width]
        dones = np.asarray(dones, dtype=np.float64)[:, :width]
        returns = discounted_returns(rewards, dones, gamma=gamma)
        total = returns if total is None else total + returns
        counted += 1
    if total is None or counted == 0:
        return np.zeros(0, dtype=np.float64)
    return total / counted


def compute_max_mc(rewards, values, dones, max_return, gamma=0.99):
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    dones = np.asarray(dones, dtype=np.float64)
    if rewards.ndim == 1:
        rewards = rewards[:, None]
        values = values[:, None]
        dones = dones[:, None]
    if rewards.shape != values.shape or rewards.shape != dones.shape:
        raise ValueError("rewards, values, and dones must have the same shape")
    if rewards.size == 0:
        prev = np.asarray(max_return, dtype=np.float64).reshape(-1)
        return np.zeros(0, dtype=np.float64), prev

    timesteps, agents = rewards.shape
    live, finish = episode_live_mask(dones)
    prev = np.asarray(max_return, dtype=np.float64).reshape(-1)
    if prev.shape[0] != agents:
        padded = np.full(agents, -np.inf, dtype=np.float64)
        n = min(agents, prev.shape[0])
        padded[:n] = prev[:n]
        prev = padded
    gamma = float(gamma)
    partial_return = np.zeros(agents, dtype=np.float64)
    discount = np.ones(agents, dtype=np.float64)
    max_ep_return = np.full(agents, -np.inf, dtype=np.float64)
    for t in range(timesteps):
        partial_return = np.where(live[t], partial_return + discount * rewards[t], partial_return)
        discount = np.where(live[t], discount * gamma, discount)
        max_ep_return = np.where(finish[t], np.maximum(max_ep_return, partial_return), max_ep_return)
        partial_return = np.where(finish[t], 0.0, partial_return)
        discount = np.where(finish[t], 1.0, discount)
    max_ep_return = np.where(np.isfinite(max_ep_return), max_ep_return, partial_return)
    agent_max = np.maximum(prev, max_ep_return)

    partial_gap = np.zeros(agents, dtype=np.float64)
    partial_steps = np.zeros(agents, dtype=np.float64)
    sum_ep_gap = np.zeros(agents, dtype=np.float64)
    n_episodes = np.zeros(agents, dtype=np.float64)
    for t in range(timesteps):
        partial_gap = np.where(live[t], partial_gap + (agent_max - values[t]), partial_gap)
        partial_steps = np.where(live[t], partial_steps + 1.0, partial_steps)
        sum_ep_gap = np.where(
            finish[t], sum_ep_gap + partial_gap / np.maximum(partial_steps, 1.0), sum_ep_gap
        )
        n_episodes = np.where(finish[t], n_episodes + 1.0, n_episodes)
        partial_gap = np.where(finish[t], 0.0, partial_gap)
        partial_steps = np.where(finish[t], 0.0, partial_steps)
    open_tail = partial_steps > 0
    tail_gap = np.divide(partial_gap, partial_steps, out=np.zeros_like(partial_gap), where=open_tail)
    sum_ep_gap = np.where(open_tail, sum_ep_gap + tail_gap, sum_ep_gap)
    n_episodes = np.where(open_tail, n_episodes + 1.0, n_episodes)
    n_episodes = np.maximum(n_episodes, 1.0)
    return sum_ep_gap / n_episodes, agent_max


def _as_agent_matrix(successes, dones=None, unsafe=None):
    successes = np.asarray(successes, dtype=np.float64)
    if successes.size == 0:
        empty = np.zeros((0, 0), dtype=np.float64)
        return empty, empty, None
    if successes.ndim == 1:
        successes = successes[:, None]
    if dones is None:
        return successes, None, None
    dones = np.asarray(dones, dtype=np.float64)
    if dones.ndim == 1:
        dones = dones[:, None]
    if successes.shape != dones.shape:
        raise ValueError("successes and dones must have the same shape")
    if unsafe is not None:
        unsafe = np.asarray(unsafe, dtype=np.float64)
        if unsafe.ndim == 1:
            unsafe = unsafe[:, None]
        if unsafe.shape != successes.shape:
            raise ValueError("unsafe must have the same shape as successes")
    return successes, dones, unsafe


def learnability_counts(successes, dones=None, unsafe=None):
    """Per-vehicle success counts and episode counts, including an open tail."""
    successes, dones, unsafe = _as_agent_matrix(successes, dones, unsafe)
    if successes.size == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    if dones is None:
        hit = float((successes.reshape(-1) > 0).any())
        return np.asarray([hit], dtype=np.float64), np.ones(1, dtype=np.float64)

    _timesteps, agents = successes.shape
    live, finish = episode_live_mask(dones)
    partial_hit = np.zeros(agents, dtype=np.float64)
    partial_unsafe = np.zeros(agents, dtype=np.float64)
    partial_steps = np.zeros(agents, dtype=np.float64)
    n_success = np.zeros(agents, dtype=np.float64)
    n_episodes = np.zeros(agents, dtype=np.float64)
    for t in range(successes.shape[0]):
        step_goal = (successes[t] > 0).astype(np.float64)
        partial_hit = np.where(live[t], np.maximum(partial_hit, step_goal), partial_hit)
        if unsafe is not None:
            step_unsafe = (unsafe[t] > 0).astype(np.float64)
            partial_unsafe = np.where(live[t], np.maximum(partial_unsafe, step_unsafe), partial_unsafe)
        partial_steps = np.where(live[t], partial_steps + 1.0, partial_steps)
        ep_ok = partial_hit if unsafe is None else partial_hit * (1.0 - partial_unsafe)
        n_success = np.where(finish[t], n_success + ep_ok, n_success)
        n_episodes = np.where(finish[t], n_episodes + 1.0, n_episodes)
        partial_hit = np.where(finish[t], 0.0, partial_hit)
        partial_unsafe = np.where(finish[t], 0.0, partial_unsafe)
        partial_steps = np.where(finish[t], 0.0, partial_steps)
    open_tail = partial_steps > 0
    ep_ok = partial_hit if unsafe is None else partial_hit * (1.0 - partial_unsafe)
    n_success += np.where(open_tail, ep_ok, 0.0)
    n_episodes += open_tail.astype(np.float64)
    return n_success, n_episodes


def _agent_count(values):
    values = np.asarray(values)
    if values.ndim < 2:
        return 1
    return int(values.shape[1])


def _fit_width(values, width):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    return values[:, :width]


def _pooled_learnability(repeats, use_unsafe):
    width = min(_agent_count(successes) for successes, _dones, _unsafe in repeats)
    n_success = np.zeros(width, dtype=np.float64)
    n_episodes = np.zeros(width, dtype=np.float64)
    for successes, dones, unsafe in repeats:
        counted_s, counted_n = learnability_counts(
            _fit_width(successes, width),
            _fit_width(dones, width),
            unsafe=_fit_width(unsafe, width) if use_unsafe and unsafe is not None else None,
        )
        n_success += counted_s[:width]
        n_episodes += counted_n[:width]
    p = n_success / np.maximum(n_episodes, 1.0)
    return p * (1.0 - p)


def compute_learnability(successes, dones=None, unsafe=None):
    successes = np.asarray(successes, dtype=np.float64)
    if successes.size == 0:
        return np.zeros(0, dtype=np.float64)
    if dones is None:
        p = float((successes.reshape(-1) > 0).astype(np.float64).mean())
        return np.asarray([p * (1.0 - p)], dtype=np.float64)
    n_success, n_episodes = learnability_counts(successes, dones, unsafe)
    n_episodes = np.maximum(n_episodes, 1.0)
    p = n_success / n_episodes
    return p * (1.0 - p)
