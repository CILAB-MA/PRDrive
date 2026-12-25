"""Pooling must not turn per-seed localized fails into many-fail."""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "analysis"))
from three_lens import pool_scenes


def _row(score, ep_ret, n=10.0):
    return {
        "mode": "self_play",
        "map_id": 1,
        "scenario_id": "a",
        "n": n,
        "score": score,
        "collision_rate": 1.0 - score,
        "at_fault_collision_rate": 0.0,
        "offroad_rate": 0.0,
        "episode_return": ep_ret,
        "completion_rate": score,
        "collisions_per_agent": 1.0 - score,
        "rear_collision_rate": 0.0,
        "category": "localized_failure" if score == 0.9 else "solved",
    }


def test_pool_scenes_three_localized_stays_localized():
    raw = pd.DataFrame([_row(0.9, 0.9) for _ in range(3)])
    pooled = pool_scenes(raw)
    assert len(pooled) == 1
    assert pooled.loc[0, "n"] == 10.0
    assert pooled.loc[0, "n_sum"] == 30.0
    assert pooled.loc[0, "category"] == "localized_failure"
    assert abs(pooled.loc[0, "failed_cars"] - 1.0) < 1e-6


def test_pool_scenes_one_of_three_fails_stays_solved():
    raw = pd.DataFrame([_row(0.9, 0.9), _row(1.0, 1.0), _row(1.0, 1.0)])
    pooled = pool_scenes(raw)
    assert pooled.loc[0, "category"] == "solved"
    assert abs(pooled.loc[0, "failed_cars"] - 1.0 / 3.0) < 1e-6


def test_pool_scenes_return_below_zero_is_many_fail():
    raw = pd.DataFrame([_row(0.5, -0.5, n=2.0) for _ in range(3)])
    pooled = pool_scenes(raw)
    assert pooled.loc[0, "category"] == "many_fail"


if __name__ == "__main__":
    test_pool_scenes_three_localized_stays_localized()
    test_pool_scenes_one_of_three_fails_stays_solved()
    test_pool_scenes_return_below_zero_is_many_fail()
    print("PASS")
