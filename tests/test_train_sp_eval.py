"""Live PLR hard-score tail SP eval scalars (no C rollout required)."""

import os
import tempfile

import numpy as np

from pufferlib.ocean.benchmark.evaluator import (
    Evaluator,
    analyze_scenario_results,
    collect_train_plr_state,
    load_plr_state,
    save_plr_state,
    score_tail_map_ids,
    structure_scalars,
    unpack_plr_state,
)
from pufferlib.ocean.benchmark.structure import (
    EVAL_N_EPISODES,
    MIN_OUTCOME_EPISODES,
    classify_structure,
    failed_cars,
)


def _counts_dir(counts):
    path = tempfile.mkdtemp()
    np.save(os.path.join(path, "controllable_counts.npy"), np.asarray(counts, dtype=np.int32))
    return path


def test_failed_cars_is_binary_count():
    assert np.isclose(failed_cars({"n": 10, "score": 0.9}), 1.0)
    assert failed_cars({"n": 10, "score": 1.0}) == 0.0
    assert failed_cars({"n": 8, "score": 0.5}) == 4.0


def test_classify_structure_is_count_not_mean():
    # one car fails, rest cover the mean
    assert classify_structure({"n": 10, "score": 0.9, "episode_return": 0.9}) == "localized_failure"
    # two or more complete fails is spread → globally_suboptimal
    assert classify_structure({"n": 10, "score": 0.8, "episode_return": 0.8}) == "globally_suboptimal"
    assert classify_structure({"n": 10, "score": 0.7, "episode_return": 0.7}) == "globally_suboptimal"
    assert classify_structure({"n": 10, "score": 0.0}) == "globally_suboptimal"
    assert classify_structure({"n": 10, "score": 1.0, "episode_return": 1.0}) == "solved"
    # no complete fail is solved even if mean return is below 1
    assert classify_structure({"n": 10, "score": 1.0, "episode_return": 0.9}) == "solved"
    # return < 0 is many_fail even if only one car failed
    assert classify_structure({"n": 2, "score": 0.5, "episode_return": -0.5}) == "many_fail"
    assert classify_structure({"n": 4, "score": 0.5, "episode_return": -1.0}) == "many_fail"
    # return == 0 stays on the 1-vs-2+ split
    assert classify_structure({"n": 2, "score": 0.5, "episode_return": 0.0}) == "localized_failure"
    # A lucky all-success eval is not solved if training fail EMA still has a leftover car.
    assert (
        classify_structure(
            {"n": 5, "score": 1.0, "episode_return": 1.0},
            fail_ema=[0.0, 0.8, 0.0, 0.0, 0.0],
            outcome_n=[8, 8, 8, 8, 8],
        )
        == "localized_failure"
    )
    assert (
        classify_structure(
            {"n": 5, "score": 1.0, "episode_return": 1.0},
            fail_ema=[0.8, 0.8, 0.0, 0.0, 0.0],
            outcome_n=[8, 8, 8, 8, 8],
        )
        == "globally_suboptimal"
    )
    # Too few visits falls back to the single-roll log.
    assert (
        classify_structure(
            {"n": 5, "score": 1.0, "episode_return": 1.0},
            fail_ema=[0.8, 0.0, 0.0, 0.0, 0.0],
            outcome_n=[1, 1, 1, 1, 1],
        )
        == "solved"
    )
    # Eval jsonl / CSV store the vectors on the log itself.
    assert (
        classify_structure(
            {
                "n": 5,
                "score": 1.0,
                "episode_return": 1.0,
                "fail_ema": [0.0, 1.0, 0.0, 0.0, 0.0],
                "outcome_n": [4, 4, 4, 4, 4],
            }
        )
        == "localized_failure"
    )
    assert (
        classify_structure(
            {
                "n": 5,
                "score": 1.0,
                "episode_return": 1.0,
                "fail_ema": "[0.0, 1.0, 0.0, 0.0, 0.0]",
                "outcome_n": "[4, 4, 4, 4, 4]",
            }
        )
        == "localized_failure"
    )


def test_eval_stacked_rolls_same_car_is_localized():
    from pufferlib.ocean.benchmark.structure import FailTracker

    rewards = np.array([[-1.0, 1.0], [0.0, 0.0], [-1.0, 1.0], [0.0, 0.0]])
    dones = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0]])
    tracker = FailTracker(1, max_controlled_agents=2, alpha=1.0)
    tracker.update(0, rewards=rewards, dones=dones)
    assert np.allclose(tracker.outcome_n[0, :2], [2, 2])
    assert tracker.fail_ema[0, 0] > 0.05
    assert tracker.fail_ema[0, 1] <= 0.05
    assert (
        classify_structure(
            {"n": 2, "score": 0.5, "episode_return": 0.0},
            fail_ema=tracker.fail_ema[0],
            outcome_n=tracker.outcome_n[0],
        )
        == "localized_failure"
    )


def test_eval_stacked_rolls_rotating_cars_is_globally_suboptimal():
    from pufferlib.ocean.benchmark.structure import FailTracker

    rewards = np.array([[-1.0, 1.0], [0.0, 0.0], [1.0, -1.0], [0.0, 0.0]])
    dones = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0]])
    tracker = FailTracker(1, max_controlled_agents=2, alpha=1.0)
    tracker.update(0, rewards=rewards, dones=dones)
    assert np.allclose(tracker.outcome_n[0, :2], [2, 2])
    assert tracker.fail_ema[0, 0] > 0.05
    assert tracker.fail_ema[0, 1] > 0.05
    assert (
        classify_structure(
            {"n": 2, "score": 0.5, "episode_return": 0.0},
            fail_ema=tracker.fail_ema[0],
            outcome_n=tracker.outcome_n[0],
        )
        == "globally_suboptimal"
    )


def test_eval_n_episodes_covers_min_outcome_visits():
    assert EVAL_N_EPISODES >= MIN_OUTCOME_EPISODES


def test_score_tail_picks_lowest_seen():
    scores = np.array([5.0, 1.0, 9.0, 0.0, 3.0])
    seen = np.array([True, True, True, False, True])
    ids = score_tail_map_ids((scores, seen), k=2, map_dir="/tmp/missing", num_maps=5, tail="low")
    assert ids.tolist() == [1, 4]


def test_score_tail_picks_highest_seen():
    scores = np.array([5.0, 1.0, 9.0, 0.0, 3.0])
    seen = np.array([True, True, True, False, True])
    ids = score_tail_map_ids((scores, seen), k=2, map_dir="/tmp/missing", num_maps=5, tail="high")
    assert ids.tolist() == [0, 2]


def test_score_tail_skips_empty_maps():
    map_dir = _counts_dir([8, 0, 8])
    scores = np.array([0.0, 1.0, 2.0])
    seen = np.array([True, True, True])
    ids = score_tail_map_ids((scores, seen), k=2, map_dir=map_dir, num_maps=3, tail="low")
    assert ids.tolist() == [0, 2]


def test_score_tail_caps_at_seen():
    scores = np.array([3.0, 1.0])
    seen = np.array([True, True])
    ids = score_tail_map_ids((scores, seen), k=200, map_dir="/tmp/missing", num_maps=2, tail="low")
    assert ids.tolist() == [1, 0]


def test_score_tail_falls_back_if_unseen():
    scores = np.zeros(4)
    seen = np.zeros(4, dtype=bool)
    ids = score_tail_map_ids((scores, seen), k=3, map_dir="/tmp/missing", num_maps=10)
    assert ids.tolist() == [0, 1, 2]


def test_score_tail_map_ids_falls_back_to_file_order():
    ids = score_tail_map_ids(None, k=3, map_dir="/tmp/missing", num_maps=10)
    assert ids.tolist() == [0, 1, 2]


def test_score_tail_map_ids_defaults_to_high_for_max_mc():
    scores = np.array([5.0, 1.0, 9.0, 3.0])
    seen = np.ones(4, dtype=bool)
    for map_score in ("max_mc", "learnability", "learnability_hard"):
        ids = score_tail_map_ids((scores, seen), k=2, map_dir="/tmp/missing", num_maps=4, map_score=map_score)
        assert sorted(ids.tolist()) == [0, 2]


def test_score_tail_map_ids_defaults_to_low_for_return():
    scores = np.array([5.0, 1.0, 9.0, 3.0])
    seen = np.ones(4, dtype=bool)
    ids = score_tail_map_ids((scores, seen), k=2, map_dir="/tmp/missing", num_maps=4, map_score="return")
    assert sorted(ids.tolist()) == [1, 3]


def test_score_tail_file_order_skips_empty():
    map_dir = _counts_dir([8, 0, 8, 8])
    ids = score_tail_map_ids(None, k=2, map_dir=map_dir, num_maps=4)
    assert ids.tolist() == [0, 2]


def test_tail_rank_scalars_cutoff():
    ev = Evaluator.__new__(Evaluator)
    ev.train_sp_queue = np.array([1, 4], dtype=np.int32)
    ev.self_play_stats = [
        {"n": 1, "score": 1.0, "collisions_per_agent": 0.0, "collision_rate": 0.0}
    ]
    ev.human_replay_stats = None
    ev.configs = {"env": {"map_score": "max_mc"}, "eval": {"score_tail_k": 2}}
    ev.train_map_dir = "/tmp/missing"
    ev.train_num_maps = 5
    scores = np.array([5.0, 1.0, 9.0, 0.0, 3.0])
    seen = np.ones(5, dtype=bool)
    stats = ev.collect_stats(plr_state=(scores, seen))
    assert stats["analyze/lowk/k"] == 2
    assert stats["analyze/lowk/plr_mean"] == 0.5
    assert stats["analyze/lowk/plr_min"] == 0.0
    assert stats["analyze/lowk/plr_max"] == 1.0
    assert stats["analyze/lowk/seen_n"] == 5
    assert stats["analyze/highk/k"] == 2
    assert stats["analyze/highk/plr_mean"] == 7.0
    assert stats["analyze/highk/plr_min"] == 5.0
    assert stats["analyze/highk/plr_max"] == 9.0
    assert stats["analyze/highk/seen_n"] == 5


def test_structure_scalars_failed_share():
    logs = [
        {"map_id": 0, "n": 10, "score": 1.0, "episode_return": 1.0},
        {"map_id": 1, "n": 10, "score": 0.9, "episode_return": 0.9},
        {"map_id": 2, "n": 10, "score": 0.5, "episode_return": 0.5},
    ]
    stats, cats = structure_scalars(logs)
    assert cats == {0: "solved", 1: "localized_failure", 2: "globally_suboptimal"}
    assert stats["analyze/structure/localized_failure_n"] == 1
    assert stats["analyze/structure/globally_suboptimal_n"] == 1
    assert np.isclose(stats["analyze/structure/localized_failure_share"], 1 / 3)
    assert np.isclose(stats["analyze/structure/globally_suboptimal_share"], 1 / 3)
    assert "analyze/structure/localized_failure_mean_failed" not in stats
    assert "analyze/structure/localized_failure_failed_share" not in stats


def test_analyze_scenario_results_globally_suboptimal_vs_localized():
    logs = [
        {"map_id": 0, "n": 10, "score": 0.8, "collision_rate": 0.2, "episode_return": 0.8},
        {"map_id": 1, "n": 10, "score": 0.9, "collision_rate": 0.1, "episode_return": 0.9},
    ]
    stats = analyze_scenario_results(logs)
    assert stats["analyze/structure/globally_suboptimal_n"] == 1
    assert stats["analyze/structure/localized_failure_n"] == 1
    assert "analyze/structure/globally_suboptimal_failed_cars" not in stats
    assert "analyze/structure/globally_suboptimal_mean_collision" not in stats


def test_structure_dnf_is_fail_without_crash_or_offroad():
    logs = [
        {"map_id": 0, "n": 10, "score": 1.0, "collision_rate": 0.0, "offroad_rate": 0.0, "episode_return": 1.0},
        {"map_id": 1, "n": 10, "score": 0.9, "collision_rate": 0.0, "offroad_rate": 0.0, "episode_return": 0.9},
        {"map_id": 2, "n": 10, "score": 0.8, "collision_rate": 0.2, "offroad_rate": 0.0, "episode_return": 0.8},
    ]
    stats, _ = structure_scalars(logs)
    assert "analyze/structure/dnf_n" not in stats
    assert stats["analyze/structure/localized_failure_n"] == 1


def test_analyze_scenario_results_downweight_localized():
    logs = [
        {"map_id": 0, "n": 10, "score": 1.0, "episode_return": 1.0},
        {"map_id": 1, "n": 10, "score": 0.9, "episode_return": 0.9},
        {"map_id": 2, "n": 10, "score": 0.8, "episode_return": 0.8},
    ]
    scores = np.array([0.0, 1.0, 10.0])
    seen = np.array([True, True, True])
    stats = analyze_scenario_results(logs, plr_state=(scores, seen))
    assert stats["analyze/structure/plr_mean_localized_failure"] == 1.0
    assert stats["analyze/structure/plr_mean_globally_suboptimal"] == 10.0
    assert stats["analyze/structure/plr_weight_globally_suboptimal"] > stats["analyze/structure/plr_weight_localized_failure"]
    assert np.isclose(
        stats["analyze/structure/plr_weight_solved"]
        + stats["analyze/structure/plr_weight_localized_failure"]
        + stats["analyze/structure/plr_weight_globally_suboptimal"],
        1.0,
    )


def test_analyze_scenario_results_lf_structural_vs_oneoff():
    logs = [
        {"map_id": 0, "n": 10, "score": 0.9, "collision_rate": 0.1, "episode_return": 0.9},
        {"map_id": 1, "n": 10, "score": 0.9, "collision_rate": 0.0, "episode_return": 0.9},
        {"map_id": 2, "n": 10, "score": 1.0, "collision_rate": 0.0, "episode_return": 1.0},
    ]
    fail = np.zeros((3, 4))
    coll = np.zeros((3, 4))
    hits = np.zeros((3, 4))
    visits = np.ones((3, 4)) * 5.0
    fail[0, 0] = 1.0
    coll[0, 0] = 1.0
    hits[0, 0] = 4.0
    fail[1, :] = 0.25
    stats = analyze_scenario_results(
        logs,
        plr_state={
            "scores": np.array([1.0, 2.0, 3.0]),
            "seen": np.ones(3, dtype=bool),
            "fail_ema": fail,
            "coll_ema": coll,
            "hit_ema": hits,
            "outcome_n": visits,
        },
    )
    # One-roll logs look like two LF maps, but fail EMA says map 1 is spread (GS).
    assert stats["analyze/structure/localized_failure_n"] == 1
    assert stats["analyze/structure/globally_suboptimal_n"] == 1
    assert stats["analyze/structure/lf_outcomes_n"] == 1
    assert np.isclose(stats["analyze/structure/lf_structural_share"], 1.0)
    assert np.isclose(stats["analyze/structure/lf_oneoff_share"], 0.0)
    assert np.isclose(stats["analyze/structure/lf_fail_is_collision"], 1.0)
    assert np.isclose(stats["analyze/structure/lf_fail_is_dnf"], 0.0)
    assert stats["analyze/structure/lf_mean_top1"] > 0.5
    assert np.isclose(stats["analyze/structure/lf_worst_hits"], 4.0)
    assert np.isclose(stats["analyze/structure/lf_multi_hit_share"], 1.0)


def test_structure_scalars_fail_ema_overrides_lucky_eval():
    logs = [
        {"map_id": 0, "n": 5, "score": 1.0, "episode_return": 1.0},
        {"map_id": 1, "n": 5, "score": 1.0, "episode_return": 1.0},
    ]
    fail = np.zeros((2, 5))
    visits = np.ones((2, 5)) * 8.0
    fail[0, 1] = 0.8
    fail[1, 0] = 0.9
    fail[1, 2] = 0.7
    stats, cats = structure_scalars(
        logs,
        plr_state={
            "scores": np.array([1.0, 2.0]),
            "seen": np.ones(2, dtype=bool),
            "fail_ema": fail,
            "coll_ema": np.zeros((2, 5)),
            "hit_ema": np.zeros((2, 5)),
            "outcome_n": visits,
        },
    )
    assert cats == {0: "localized_failure", 1: "globally_suboptimal"}
    assert stats["analyze/structure/solved_n"] == 0
    assert stats["analyze/structure/localized_failure_n"] == 1
    assert stats["analyze/structure/globally_suboptimal_n"] == 1


def test_collect_train_plr_state_prefers_worker_snapshots():
    class _Sampler:
        def __init__(self):
            self.scores = np.array([99.0, 99.0])
            self.seen = np.array([True, True])
            self.temperature = 1.0
            self.staleness_coef = 0.1
            self.score_aggregate = "cvar"
            self.score_transform = "rank"
            self.invert_scores = False

    class _Env:
        level_sampler = _Sampler()

    class _Vec:
        envs = [_Env()]

    worker_states = {
        1: (np.array([2.0, 0.0]), np.array([True, False])),
        2: (np.array([4.0, 8.0]), np.array([True, True])),
    }
    state = collect_train_plr_state(_Vec(), worker_states)
    packed = unpack_plr_state(state)
    assert packed["seen"].tolist() == [True, True]
    assert np.allclose(packed["scores"], [3.0, 8.0])


def test_save_load_plr_state_roundtrip():
    scores = np.array([0.1, 0.9, 0.0])
    seen = np.array([True, True, False])
    path = os.path.join(tempfile.mkdtemp(), "plr_state.npz")
    assert save_plr_state(path, (scores, seen), epoch=500, global_step=123) == path
    loaded_scores, loaded_seen, epoch, step = load_plr_state(path)
    assert np.allclose(loaded_scores, scores)
    assert loaded_seen.tolist() == [True, True, False]
    assert epoch == 500
    assert step == 123


def test_save_plr_state_writes_sampling_hparams():
    path = os.path.join(tempfile.mkdtemp(), "plr_state.npz")
    save_plr_state(
        path,
        {
            "scores": np.array([1.0, 2.0]),
            "seen": np.array([True, False]),
            "temperature": 1.0,
            "staleness_coef": 0.1,
            "score_aggregate": "cvar",
            "score_transform": "rank",
            "invert_scores": False,
        },
        epoch=10,
        global_step=20,
    )
    with np.load(path) as data:
        assert float(data["temperature"]) == 1.0
        assert float(data["staleness_coef"]) == 0.1
        assert str(data["score_aggregate"]) == "cvar" or data["score_aggregate"].item() == "cvar"


def test_evaluator_collect_stats_joins_plr_on_live_tail():
    configs = {
        "eval": {
            "backend": "PufferEnv",
            "map_dir": "/tmp/missing_val",
            "num_eval_agents": 4,
            "score_tail_k": 200,
            "render_select_mode": "first",
            "render_self_play_eval": False,
            "render_human_replay_eval": False,
        },
        "env": {"map_dir": "/tmp/missing_train", "num_maps": 8, "lambda_value": 0.0},
        "train": {"device": "cpu"},
    }
    evaluator = Evaluator(configs, map_id_queue=np.array([2, 3], dtype=np.int32))
    assert evaluator.train_sp_queue.tolist() == [2, 3]
    evaluator.self_play_stats = [
        {
            "map_id": 2,
            "n": 8,
            "score": 0.9,
            "collision_rate": 0.1,
            "collisions_per_agent": 0.1,
            "episode_return": 0.85,
        },
        {
            "map_id": 3,
            "n": 8,
            "score": 1.0,
            "collision_rate": 0.0,
            "collisions_per_agent": 0.0,
            "episode_return": 1.0,
        },
    ]
    scores = np.zeros(8)
    seen = np.zeros(8, dtype=bool)
    scores[2] = 1.0
    scores[3] = 5.0
    seen[2] = True
    seen[3] = True
    stats = evaluator.collect_stats(plr_state=(scores, seen))
    assert stats["eval/sp_score"] == 0.95
    assert stats["analyze/lowk/k"] == 2
    assert stats["analyze/structure/localized_failure_n"] == 1
    assert stats["analyze/structure/solved_n"] == 1
    assert stats["analyze/structure/plr_mean_localized_failure"] == 1.0
    assert stats["analyze/structure/plr_mean_solved"] == 5.0
    assert "analyze/return/rate" in stats
    assert "analyze/success/localized_failure_n" not in stats


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\n{len(tests)} tests passed")
