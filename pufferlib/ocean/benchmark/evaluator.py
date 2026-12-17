"""WOSAC evaluation class for PufferDrive."""

import copy
import csv
import torch
import numpy as np
import pandas as pd
from typing import Dict
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tqdm import tqdm
import configparser
import os
import pufferlib

# WOSAC eval
from pufferlib.ocean.benchmark import metrics
from pufferlib.ocean.benchmark import estimators
from pufferlib.ocean.drive.level_sampler import (
    merge_sampler_states,
    sampling_track_stats,
    score_replay_weights,
)
from pufferlib.ocean.benchmark.structure import (
    FAIL_COLLISION_EMA,
    FAIL_MULTI_HIT,
    FAIL_STRUCTURAL_TOP1,
    MIN_OUTCOME_EPISODES,
    STRUCTURE_CATEGORIES,
    classify_structure,
    fail_top1_share,
    fail_worst_stat,
)


_METRIC_FIELD_NAMES = [
    "linear_speed",
    "linear_acceleration",
    "angular_speed",
    "angular_acceleration",
    "distance_to_nearest_object",
    "time_to_collision",
    "collision_indication",
    "distance_to_road_edge",
    "offroad_indication",
]


class WOSACEvaluator:
    """Evaluates policys on the Waymo Open Sim Agent Challenge (WOSAC) in PufferDrive. Info and links in the readme."""

    def __init__(self, config: Dict):
        self.config = config
        self.num_steps = 91  # Hardcoded for WOSAC (9.1s at 10Hz)
        self.init_steps = config.get("eval", {}).get("wosac_init_steps", 0)
        self.sim_steps = self.num_steps - self.init_steps
        self.num_rollouts = config.get("eval", {}).get("wosac_num_rollouts", 32)
        self.filter_out_post_done = config.get("eval", {}).get("wosac_filter_out_post_done", True)
        self.device = config.get("train", {}).get("device", "cuda")
        self.eval_mode = config.get("eval", {}).get("wosac_eval_mode", "policy")

        wosac_metrics_path = os.path.join(os.path.dirname(__file__), "wosac.ini")
        self.metrics_config = configparser.ConfigParser()
        self.metrics_config.read(wosac_metrics_path)
        self.mode = "rl"

    def evaluate(self, args, vecenv, policy=None, drop_scene_duplicates=False):
        """Run full WOSAC evaluation with batched iteration over target scenarios.

        Args:
            args: Configuration dictionary
            vecenv: Vectorized environment
            policy: Policy to evaluate
            drop_scene_duplicates: Whether to drop duplicate scenarios

        Returns:
            DataFrame: Full results aggregated by scenario.
        """
        num_target_maps = args["eval"]["wosac_target_scenarios"]
        max_batches = args["eval"].get("wosac_max_batches", 100)

        files_sampled = set()
        combined_results = []

        batch_idx = 0
        while batch_idx < max_batches:
            print(batch_idx)
            print(f"\nProcessing batch {batch_idx + 1}/{max_batches}...")
            # Resample maps for each batch (except first)
            if batch_idx > 0:
                vecenv.driver_env.resample_maps()
                print(f"Resample")

            # Obtain ground truth trajectories
            gt_trajectories = self.collect_ground_truth_trajectories(vecenv)

            # Collect simulated trajectories
            if policy is not None and self.eval_mode == "policy":
                simulated_trajectories = self.collect_simulated_trajectories(args, vecenv, policy)
            elif self.eval_mode == "ground_truth":
                # Create fake simulated trajectories by repeating ground truth
                simulated_trajectories = gt_trajectories.copy()
                for key in ["x", "y", "heading", "id"]:
                    simulated_trajectories[key] = np.repeat(
                        gt_trajectories[key], args["eval"]["wosac_num_rollouts"], axis=1
                    )
                simulated_trajectories["id"] = simulated_trajectories["id"][..., np.newaxis]
                simulated_trajectories["dones"] = np.zeros_like(simulated_trajectories["x"])
            else:
                raise ValueError(f"Policy is None or unknown evaluation mode: {self.eval_mode}")

            # Compute metrics for this batch
            agent_state = vecenv.driver_env.get_global_agent_state()
            road_edge_polylines = vecenv.driver_env.get_road_edge_polylines()
            batch_results = self.compute_metrics(
                gt_trajectories,
                simulated_trajectories,
                agent_state,
                road_edge_polylines,
                aggregate_results=False,
            )

            # Optional: sanity check on first batch
            if args["eval"].get("wosac_sanity_check", False) and batch_idx == 0:
                self._quick_sanity_check(gt_trajectories, simulated_trajectories)

            # Track coverage
            files_sampled.update(str(s) for s in gt_trajectories["scenario_id"])
            combined_results.append(batch_results)

            # Update progress
            coverage = len(files_sampled) / num_target_maps
            print(f"Coverage {coverage * 100:.2f}%")
            batch_idx += 1

            # Stop if we've covered all target scenarios
            if len(files_sampled) >= num_target_maps:
                break

            # Combine batch results into single dataframe
            df_combined = pd.concat(combined_results)

            # Optionally drop duplicate scenarios (keep first occurrence)
            if drop_scene_duplicates:
                initial_count = len(df_combined)
                df_combined = df_combined[~df_combined.index.duplicated(keep="first")]
                dropped = initial_count - len(df_combined)
                if dropped > 0:
                    print(f"\nDropped {dropped} duplicate scenarios.")

        print(f"\nCollected {len(df_combined)} agent records from {batch_idx} batches")

        return df_combined

    def _compute_metametric(self, metrics: pd.Series) -> float:
        metametric = 0.0
        for field_name in _METRIC_FIELD_NAMES:
            likelihood_field_name = "likelihood_" + field_name
            weight = self.metrics_config.getfloat(field_name, "metametric_weight")
            metric_score = metrics[likelihood_field_name]
            metametric += weight * metric_score
        return metametric

    def _get_histogram_params(self, metric_name: str):
        return (
            self.metrics_config.getfloat(metric_name, "histogram.min_val"),
            self.metrics_config.getfloat(metric_name, "histogram.max_val"),
            self.metrics_config.getint(metric_name, "histogram.num_bins"),
            self.metrics_config.getfloat(metric_name, "histogram.additive_smoothing_pseudocount"),
            self.metrics_config.getboolean(metric_name, "independent_timesteps"),
        )

    def collect_ground_truth_trajectories(self, puffer_env):
        """Collect ground truth data for evaluation.
        Returns:
            trajectories: dict with keys 'x', 'y', 'z', 'heading', 'id'
                        each of shape (num_agents, 1, num_steps) for trajectory data
        """
        return puffer_env.get_ground_truth_trajectories()

    def collect_simulated_trajectories(self, args, puffer_env, policy=None, actions=None):
        """Roll out policy in env and collect trajectories.
        Args:
            args: configuration dictionary
            puffer_env: PufferDrive environment
            policy: policy to evaluate (if None, actions must be provided)
            actions: actions to step the agent (if policy is None). Currently only works with discrete actions and the
                classic dynamics model. Shape: [time, num_agents, 1]

        Returns:
            trajectories: dict with keys 'x', 'y', 'z', 'heading' each of shape
                (num_agents, num_rollouts, num_steps)
        """

        driver = puffer_env.driver_env
        num_agents = puffer_env.observation_space.shape[0]
        device = args["train"]["device"]

        trajectories = {
            "x": np.zeros((num_agents, self.num_rollouts, self.sim_steps), dtype=np.float32),
            "y": np.zeros((num_agents, self.num_rollouts, self.sim_steps), dtype=np.float32),
            "z": np.zeros((num_agents, self.num_rollouts, self.sim_steps), dtype=np.float32),
            "heading": np.zeros((num_agents, self.num_rollouts, self.sim_steps), dtype=np.float32),
            "id": np.zeros((num_agents, self.num_rollouts, self.sim_steps), dtype=np.int32),
            "dones": np.zeros((num_agents, self.num_rollouts, self.sim_steps), dtype=np.bool_),
        }

        for rollout_idx in range(self.num_rollouts):
            print(f"\rCollecting rollout {rollout_idx + 1}/{self.num_rollouts}...", end="", flush=True)

            obs, info = puffer_env.reset()
            truncations = np.zeros((num_agents,), dtype=bool)
            state = {}

            if args["train"]["use_rnn"] and policy is not None:
                state = dict(
                    lstm_h=torch.zeros(num_agents, policy.hidden_size, device=device),
                    lstm_c=torch.zeros(num_agents, policy.hidden_size, device=device),
                )

            for time_idx in range(self.sim_steps):
                # Get global state
                agent_state = driver.get_global_agent_state()
                trajectories["x"][:, rollout_idx, time_idx] = agent_state["x"]
                trajectories["y"][:, rollout_idx, time_idx] = agent_state["y"]
                trajectories["z"][:, rollout_idx, time_idx] = agent_state["z"]
                trajectories["heading"][:, rollout_idx, time_idx] = agent_state["heading"]
                trajectories["id"][:, rollout_idx, time_idx] = agent_state["id"]
                trajectories["dones"][:, rollout_idx, time_idx] = truncations

                # Step policy
                if policy is None and actions is not None:
                    human_act_time_index = self.init_steps + time_idx
                    action_np = actions[human_act_time_index, :].copy()

                    # Replace invalid actions (-1) with "do nothing" action
                    # For discrete actions: use action 45 (accel=0, steer=0)
                    # For continuous actions: use [0.0, 0.0]
                    invalid_mask = action_np == -1.0

                    if puffer_env.action_space.__class__.__name__ == "MultiDiscrete":
                        # Discrete action space
                        action_np[invalid_mask] = 45  # Do nothing action

                elif policy is not None:
                    if self.mode == "bc_policy":
                        with torch.no_grad():
                            ob_tensor = torch.as_tensor(obs).to(device)
                            pred_action = policy(ob_tensor, deterministic=True)
                            action_np = pred_action.cpu().numpy().reshape(puffer_env.action_space.shape)
                    else:
                        with torch.no_grad():
                            ob_tensor = torch.as_tensor(obs).to(device)
                            logits, value = policy.forward_eval(ob_tensor, state)
                            action, logprob, _ = pufferlib.pytorch.sample_logits(logits)
                            action_np = action.cpu().numpy().reshape(puffer_env.action_space.shape)

                if isinstance(logits, torch.distributions.Normal):
                    action_np = np.clip(action_np, puffer_env.action_space.low, puffer_env.action_space.high)

                obs, rewards, terminals, truncations, infos = puffer_env.step(action_np)

        return trajectories

    def collect_wosac_random_baseline(self, puffer_env):
        """
        Random Baseline from Wosac 2023 paper
        """
        driver = puffer_env.driver_env
        num_agents = puffer_env.observation_space.shape[0]

        trajectories = {
            "x": np.zeros((num_agents, self.num_rollouts, self.sim_steps), dtype=np.float32),
            "y": np.zeros((num_agents, self.num_rollouts, self.sim_steps), dtype=np.float32),
            "heading": np.zeros((num_agents, self.num_rollouts, self.sim_steps), dtype=np.float32),
            "id": np.zeros((num_agents, self.num_rollouts, self.sim_steps), dtype=np.int32),
            "dones": np.zeros((num_agents, self.num_rollouts, self.sim_steps), dtype=np.bool_),
        }

        for rollout_idx in range(self.num_rollouts):
            obs, info = puffer_env.reset()

            # Do Initialization
            agent_state = driver.get_global_agent_state()
            trajectories["x"][:, rollout_idx, 0] = agent_state["x"]
            trajectories["y"][:, rollout_idx, 0] = agent_state["y"]
            trajectories["heading"][:, rollout_idx, 0] = agent_state["heading"]
            trajectories["id"][:, rollout_idx, 0] = agent_state["id"]

            # Update using Gaussian:
            samples = np.random.normal(loc=1, scale=0.1, size=(num_agents, self.sim_steps, 3))
            for time_idx in range(1, self.sim_steps):
                dx, dy, d_heading = samples[:, time_idx, 0], samples[:, time_idx, 1], samples[:, time_idx, 2]
                x, y, heading = (
                    trajectories["x"][:, rollout_idx, time_idx - 1],
                    trajectories["y"][:, rollout_idx, time_idx - 1],
                    trajectories["heading"][:, rollout_idx, time_idx - 1],
                )

                cos_h = np.cos(heading)
                sin_h = np.sin(heading)

                x += dx * cos_h - dy * sin_h
                y += dx * sin_h + dy * cos_h
                heading += d_heading

                trajectories["x"][:, rollout_idx, time_idx] = x
                trajectories["y"][:, rollout_idx, time_idx] = y
                trajectories["heading"][:, rollout_idx, time_idx] = heading

        return trajectories

    def compute_metrics(
        self,
        ground_truth_trajectories: Dict,
        simulated_trajectories: Dict,
        agent_state: Dict,
        road_edge_polylines: Dict,
        aggregate_results: bool = False,
    ) -> Dict:
        """Compute realism metrics comparing simulated and ground truth trajectories.

        Args:
            ground_truth_trajectories: Dict with keys ['x', 'y', 'z', 'heading', 'id', 'scenario_id', 'valid']
            simulated_trajectories: Dict with keys ['x', 'y', 'z', 'heading', 'id']
            agent_state: Dict with length and width of agents.
            road_edge_polylines: Dict with keys ['x', 'y', 'lengths', 'scenario_id']

        Note: z-position currently not used.

        Returns:
            Dictionary with scores per scenario_id
        """
        # Ensure the id order matches exactly for simulated and ground truth
        assert np.array_equal(simulated_trajectories["id"][:, 0:1, 0], ground_truth_trajectories["id"]), (
            "Agent IDs don't match between simulated and ground truth trajectories"
        )

        eval_mask = ground_truth_trajectories["is_track_to_predict"][:, 0]

        # Extract trajectories
        sim_x = simulated_trajectories["x"]
        sim_y = simulated_trajectories["y"]
        sim_heading = simulated_trajectories["heading"]
        sim_dones = simulated_trajectories["dones"]
        ref_x = ground_truth_trajectories["x"]
        ref_y = ground_truth_trajectories["y"]
        ref_heading = ground_truth_trajectories["heading"]
        ref_valid = ground_truth_trajectories["valid"]
        agent_length = agent_state["length"]
        agent_width = agent_state["width"]
        is_vehicle = ground_truth_trajectories["is_vehicle"]
        scenario_ids = ground_truth_trajectories["scenario_id"]

        last_scenario_id = str(scenario_ids[-1][0])

        # We evaluate the metrics only for the Tracks to Predict.
        eval_sim_x = sim_x[eval_mask]
        eval_sim_y = sim_y[eval_mask]
        eval_sim_heading = sim_heading[eval_mask]
        eval_ref_x = ref_x[eval_mask]
        eval_ref_y = ref_y[eval_mask]
        eval_dones = sim_dones[eval_mask]
        eval_ref_heading = ref_heading[eval_mask]
        eval_ref_valid = ref_valid[eval_mask]
        eval_agent_length = agent_length[eval_mask]
        eval_agent_width = agent_width[eval_mask]
        eval_scenario_ids = scenario_ids[eval_mask]
        eval_is_vehicle = is_vehicle[eval_mask]

        # Compute features
        # Kinematics-related features
        sim_linear_speed, sim_linear_accel, sim_angular_speed, sim_angular_accel = metrics.compute_kinematic_features(
            eval_sim_x, eval_sim_y, eval_sim_heading
        )

        ref_linear_speed, ref_linear_accel, ref_angular_speed, ref_angular_accel = metrics.compute_kinematic_features(
            eval_ref_x, eval_ref_y, eval_ref_heading
        )

        # Get the log speed (linear and angular) validity. Since this is computed by
        # a delta between steps i-1 and i+1, we verify that both of these are
        # valid (logical and).
        speed_validity, acceleration_validity = metrics.compute_kinematic_validity(ref_valid[eval_mask])

        # Interaction-related features
        sim_signed_distances, sim_collision_per_step, sim_time_to_collision = metrics.compute_interaction_features(
            sim_x, sim_y, sim_heading, scenario_ids, agent_length, agent_width, eval_mask, device=self.device
        )

        ref_signed_distances, ref_collision_per_step, ref_time_to_collision = metrics.compute_interaction_features(
            ref_x,
            ref_y,
            ref_heading,
            scenario_ids,
            agent_length,
            agent_width,
            eval_mask,
            device=self.device,
            valid=ref_valid,
        )

        # Map-based features
        sim_distance_to_road_edge, sim_offroad_per_step = metrics.compute_map_features(
            eval_sim_x,
            eval_sim_y,
            eval_sim_heading,
            eval_scenario_ids,
            eval_agent_length,
            eval_agent_width,
            road_edge_polylines,
            device=self.device,
        )

        ref_distance_to_road_edge, ref_offroad_per_step = metrics.compute_map_features(
            eval_ref_x,
            eval_ref_y,
            eval_ref_heading,
            eval_scenario_ids,
            eval_agent_length,
            eval_agent_width,
            road_edge_polylines,
            device=self.device,
            valid=eval_ref_valid,
        )

        # Compute realism metrics
        # Average Displacement Error (ADE) and minADE
        # Note: This metric is not included in the scoring meta-metric, as per WOSAC rules.
        ade, min_ade = metrics.compute_displacement_error(
            eval_sim_x, eval_sim_y, eval_ref_x, eval_ref_y, eval_ref_valid
        )

        # Log-likelihood metrics
        # Kinematic features log-likelihoods
        min_val, max_val, num_bins, additive_smoothing, independent_timesteps = self._get_histogram_params(
            "linear_speed"
        )
        linear_speed_log_likelihood = estimators.log_likelihood_estimate_timeseries(
            log_values=ref_linear_speed,
            sim_values=sim_linear_speed,
            treat_timesteps_independently=independent_timesteps,
            min_val=min_val,
            max_val=max_val,
            num_bins=num_bins,
            additive_smoothing=additive_smoothing,
            sanity_check=False,
        )

        min_val, max_val, num_bins, additive_smoothing, independent_timesteps = self._get_histogram_params(
            "linear_acceleration"
        )
        linear_accel_log_likelihood = estimators.log_likelihood_estimate_timeseries(
            log_values=ref_linear_accel,
            sim_values=sim_linear_accel,
            treat_timesteps_independently=independent_timesteps,
            min_val=min_val,
            max_val=max_val,
            num_bins=num_bins,
            additive_smoothing=additive_smoothing,
            sanity_check=False,
        )

        min_val, max_val, num_bins, additive_smoothing, independent_timesteps = self._get_histogram_params(
            "angular_speed"
        )
        angular_speed_log_likelihood = estimators.log_likelihood_estimate_timeseries(
            log_values=ref_angular_speed,
            sim_values=sim_angular_speed,
            treat_timesteps_independently=independent_timesteps,
            min_val=min_val,
            max_val=max_val,
            num_bins=num_bins,
            additive_smoothing=additive_smoothing,
            sanity_check=False,
        )

        min_val, max_val, num_bins, additive_smoothing, independent_timesteps = self._get_histogram_params(
            "angular_acceleration"
        )
        angular_accel_log_likelihood = estimators.log_likelihood_estimate_timeseries(
            log_values=ref_angular_accel,
            sim_values=sim_angular_accel,
            treat_timesteps_independently=independent_timesteps,
            min_val=min_val,
            max_val=max_val,
            num_bins=num_bins,
            additive_smoothing=additive_smoothing,
            sanity_check=False,
        )

        min_val, max_val, num_bins, additive_smoothing, independent_timesteps = self._get_histogram_params(
            "distance_to_nearest_object"
        )
        distance_to_nearest_object_log_likelihood = estimators.log_likelihood_estimate_timeseries(
            log_values=ref_signed_distances,
            sim_values=sim_signed_distances,
            treat_timesteps_independently=independent_timesteps,
            min_val=min_val,
            max_val=max_val,
            num_bins=num_bins,
            additive_smoothing=additive_smoothing,
            sanity_check=False,
        )

        min_val, max_val, num_bins, additive_smoothing, independent_timesteps = self._get_histogram_params(
            "time_to_collision"
        )
        time_to_collision_log_likelihood = estimators.log_likelihood_estimate_timeseries(
            log_values=ref_time_to_collision,
            sim_values=sim_time_to_collision,
            treat_timesteps_independently=independent_timesteps,
            min_val=min_val,
            max_val=max_val,
            num_bins=num_bins,
            additive_smoothing=additive_smoothing,
            sanity_check=False,
        )

        # Map-based features log-likelihoods
        min_val, max_val, num_bins, additive_smoothing, independent_timesteps = self._get_histogram_params(
            "distance_to_road_edge"
        )
        distance_to_road_edge_log_likelihood = estimators.log_likelihood_estimate_timeseries(
            log_values=ref_distance_to_road_edge,
            sim_values=sim_distance_to_road_edge,
            treat_timesteps_independently=independent_timesteps,
            min_val=min_val,
            max_val=max_val,
            num_bins=num_bins,
            additive_smoothing=additive_smoothing,
            sanity_check=False,
        )

        speed_log_likelihood = metrics._reduce_average_with_validity(
            linear_speed_log_likelihood,
            speed_validity[:, 0, :],
            axis=1,
        )

        accel_log_likelihood = metrics._reduce_average_with_validity(
            linear_accel_log_likelihood,
            acceleration_validity[:, 0, :],
            axis=1,
        )

        angular_speed_log_likelihood = metrics._reduce_average_with_validity(
            angular_speed_log_likelihood,
            speed_validity[:, 0, :],
            axis=1,
        )

        angular_accel_log_likelihood = metrics._reduce_average_with_validity(
            angular_accel_log_likelihood,
            acceleration_validity[:, 0, :],
            axis=1,
        )

        distance_to_nearest_object_log_likelihood = metrics._reduce_average_with_validity(
            distance_to_nearest_object_log_likelihood,
            eval_ref_valid[:, 0, :],
            axis=1,
        )

        # TTC is computed only for vehicles
        ttc_valid = eval_ref_valid & eval_is_vehicle[..., None]
        time_to_collision_log_likelihood = metrics._reduce_average_with_validity(
            time_to_collision_log_likelihood,
            ttc_valid[:, 0, :],
            axis=1,
        )

        distance_to_road_edge_log_likelihood = metrics._reduce_average_with_validity(
            distance_to_road_edge_log_likelihood,
            eval_ref_valid[:, 0, :],
            axis=1,
        )

        # Collision likelihood is computed by aggregating in time. For invalid objects
        # in the logged scenario, we need to filter possible collisions in simulation.
        # `sim_collision_indication` shape: (n_samples, n_objects).

        # Combine validity masks: only count events when ref is valid and agent is not done
        if self.filter_out_post_done:
            active_mask = eval_ref_valid & ~eval_dones  # (n_agents, n_rollouts, n_steps)
        else:
            active_mask = eval_ref_valid  # (n_agents, 1, n_steps)

        # Diagnostic: show average number of active timesteps per rollout
        active_timesteps_per_rollout = np.sum(active_mask, axis=2)  # (n_agents, n_rollouts)
        avg_active_timesteps = np.mean(active_timesteps_per_rollout)

        sim_collision_indication = np.any(np.where(active_mask, sim_collision_per_step, False), axis=2)
        ref_collision_indication = np.any(np.where(active_mask, ref_collision_per_step, False), axis=2)

        sim_num_collisions = np.mean(sim_collision_indication, axis=1)
        ref_num_collisions = np.mean(ref_collision_indication, axis=1)

        collision_log_likelihood = estimators.log_likelihood_estimate_scenario_level(
            log_values=ref_collision_indication[:, 0],
            sim_values=sim_collision_indication,
            min_val=0.0,
            max_val=1.0,
            num_bins=2,
            use_bernoulli=True,
        )

        # Offroad likelihood (same pattern as collision)
        sim_offroad_indication = np.any(np.where(active_mask, sim_offroad_per_step, False), axis=2)
        ref_offroad_indication = np.any(np.where(active_mask, ref_offroad_per_step, False), axis=2)

        sim_num_offroad = np.mean(sim_offroad_indication, axis=1)
        ref_num_offroad = np.mean(ref_offroad_indication, axis=1)

        offroad_log_likelihood = estimators.log_likelihood_estimate_scenario_level(
            log_values=ref_offroad_indication[:, 0],
            sim_values=sim_offroad_indication,
            min_val=0.0,
            max_val=1.0,
            num_bins=2,
            use_bernoulli=True,
        )

        # Get agent IDs
        eval_agent_ids = ground_truth_trajectories["id"][eval_mask]

        df = pd.DataFrame(
            {
                "agent_id": eval_agent_ids.flatten(),
                "scenario_id": eval_scenario_ids.flatten(),
                "num_collisions_sim": sim_num_collisions.flatten(),
                "num_collisions_ref": ref_num_collisions.flatten(),
                "num_offroad_sim": sim_num_offroad.flatten(),
                "num_offroad_ref": ref_num_offroad.flatten(),
                "ade": ade,
                "min_ade": min_ade,
                "likelihood_linear_speed": speed_log_likelihood,
                "likelihood_linear_acceleration": accel_log_likelihood,
                "likelihood_angular_speed": angular_speed_log_likelihood,
                "likelihood_angular_acceleration": angular_accel_log_likelihood,
                "likelihood_distance_to_nearest_object": distance_to_nearest_object_log_likelihood,
                "likelihood_time_to_collision": time_to_collision_log_likelihood,
                "likelihood_collision_indication": collision_log_likelihood,
                "likelihood_distance_to_road_edge": distance_to_road_edge_log_likelihood,
                "likelihood_offroad_indication": offroad_log_likelihood,
            }
        )

        # Aggregate along agent dimenision: Obtain one score per scenario
        df_scene_level = df.groupby("scenario_id", as_index=True).mean().drop(columns=["agent_id"]).dropna()

        # Exponentiate the averaged log-likelihoods to get final likelihoods
        likelihood_columns = [col for col in df_scene_level.columns if col.startswith("likelihood_")]
        df_scene_level[likelihood_columns] = np.exp(df_scene_level[likelihood_columns])

        df_scene_level["realism_meta_score"] = df_scene_level.apply(self._compute_metametric, axis=1)
        df_scene_level["num_agents_per_scene"] = df.groupby("scenario_id").size()
        df_scene_level = df_scene_level.round(3)

        # Get group summary metrics
        kinematic_metrics = np.mean(
            [
                df_scene_level["likelihood_linear_speed"],
                df_scene_level["likelihood_linear_acceleration"],
                df_scene_level["likelihood_angular_speed"],
                df_scene_level["likelihood_angular_acceleration"],
            ]
        )

        interactive_metrics = np.mean(
            [
                df_scene_level["likelihood_collision_indication"],
                df_scene_level["likelihood_distance_to_nearest_object"],
                df_scene_level["likelihood_time_to_collision"],
            ]
        )

        map_metrics = np.mean(
            [
                df_scene_level["likelihood_distance_to_road_edge"],
                df_scene_level["likelihood_offroad_indication"],
            ]
        )

        df_scene_level["kinematic_metrics"] = kinematic_metrics
        df_scene_level["interactive_metrics"] = interactive_metrics
        df_scene_level["map_based_metrics"] = map_metrics

        # Safety: drop the last scenario (potentially incomplete) from the scene-level results
        if last_scenario_id in df_scene_level.index:
            df_scene_level = df_scene_level.drop(last_scenario_id)

        if aggregate_results:
            # Aggregate over scenarios
            aggregate_metrics = df_scene_level.mean().to_dict()
            aggregate_metrics["total_num_agents"] = df_scene_level["num_agents_per_scene"].sum()
            aggregate_metrics["realism_score_std"] = df_scene_level["realism_meta_score"].std()
            return aggregate_metrics
        else:
            return df_scene_level

    def _quick_sanity_check(self, gt_trajectories, simulated_trajectories, agent_idx=None, max_agents_to_plot=10):
        if agent_idx is None:
            agent_indices = range(np.clip(simulated_trajectories["x"].shape[0], 1, max_agents_to_plot))

        else:
            agent_indices = [agent_idx]

        for agent_idx in agent_indices:
            valid_mask = gt_trajectories["valid"][agent_idx, 0, :] == 1
            invalid_mask = ~valid_mask

            last_valid_idx = np.where(valid_mask)[0][-1] if valid_mask.any() else 0
            goal_x = gt_trajectories["x"][agent_idx, 0, last_valid_idx]
            goal_y = gt_trajectories["y"][agent_idx, 0, last_valid_idx]
            goal_radius = 2.0  # Note: Hardcoded here; ideally pass from config

            fig, axs = plt.subplots(1, 3, figsize=(12, 4))

            axs[0].set_title(f"Simulated rollouts (x, y) for agent id: {simulated_trajectories['id'][agent_idx, 0][0]}")

            for i in range(self.num_rollouts):
                # Sample random color for each rollout
                color = plt.cm.tab20(i % 20)
                axs[0].scatter(
                    simulated_trajectories["x"][agent_idx, i, :],
                    simulated_trajectories["y"][agent_idx, i, :],
                    alpha=0.1,
                    color=color,
                )

            axs[1].set_title(
                f"Simulated rollouts (x, y) and GT; agent id: {simulated_trajectories['id'][agent_idx, 0][0]}"
            )

            axs[1].scatter(
                simulated_trajectories["x"][agent_idx, :, valid_mask],
                simulated_trajectories["y"][agent_idx, :, valid_mask],
                color="b",
                alpha=0.1,
                zorder=4,
            )

            axs[1].scatter(
                gt_trajectories["x"][agent_idx, 0, valid_mask],
                gt_trajectories["y"][agent_idx, 0, valid_mask],
                color="g",
                label="Ground truth",
                alpha=0.5,
            )

            axs[1].scatter(
                gt_trajectories["x"][agent_idx, 0, 0],
                gt_trajectories["y"][agent_idx, 0, 0],
                color="darkgreen",
                marker="*",
                s=200,
                label="Log start",
                zorder=5,
                alpha=0.5,
            )
            axs[1].scatter(
                simulated_trajectories["x"][agent_idx, :, 0],
                simulated_trajectories["y"][agent_idx, :, 0],
                color="darkblue",
                marker="*",
                s=200,
                label="Agent start",
                zorder=5,
                alpha=0.5,
            )

            circle = plt.Circle(
                (goal_x, goal_y),
                goal_radius,
                color="g",
                fill=False,
                linewidth=2,
                linestyle="--",
                label=f"Goal radius ({goal_radius}m)",
                zorder=0,
            )
            axs[1].add_patch(circle)

            axs[1].set_xlabel("x")
            axs[1].set_ylabel("y")
            axs[1].legend()
            axs[1].set_aspect("equal", adjustable="datalim")

            axs[2].set_title(f"Heading timeseries for agent ID: {simulated_trajectories['id'][agent_idx, 0][0]}")
            time_steps = list(range(self.sim_steps))
            for r in range(self.num_rollouts):
                axs[2].plot(
                    time_steps,
                    simulated_trajectories["heading"][agent_idx, r, :],
                    color="b",
                    alpha=0.1,
                    label="Simulated" if r == 0 else "",
                )
            axs[2].plot(time_steps, gt_trajectories["heading"][agent_idx, 0, :], color="g", label="Ground truth")

            if invalid_mask.any():
                invalid_timesteps = np.where(invalid_mask)[0]
                axs[2].scatter(
                    invalid_timesteps,
                    gt_trajectories["heading"][agent_idx, 0, invalid_mask],
                    color="r",
                    marker="^",
                    s=100,
                    label="Invalid",
                    zorder=6,
                    edgecolors="darkred",
                    linewidths=1,
                )

            axs[2].set_xlabel("Time step")
            axs[2].legend()

            plt.tight_layout()

            plt.savefig(f"trajectory_comparison_agent_{agent_idx}.png")


def load_controllable_counts(map_dir, num_maps):
    path = os.path.join(str(map_dir), "controllable_counts.npy")
    if not os.path.isfile(path):
        return None
    counts = np.asarray(np.load(path))
    return np.asarray(counts[: min(int(num_maps), len(counts))], dtype=np.int32)


def structure_scalars(logs, prefix="analyze/structure", plr_state=None):
    populated = [
        log
        for log in logs or []
        if log and float(log.get("n", 0) or 0) > 0 and "score" in log and "_plr_scores" not in log
    ]
    packed = unpack_plr_state(plr_state) if plr_state is not None else None
    fail_all = None if packed is None else packed.get("fail_ema")
    n_all = None if packed is None else packed.get("outcome_n")
    if fail_all is not None:
        fail_all = np.asarray(fail_all)
        n_all = None if n_all is None else np.asarray(n_all)
    map_categories = {}
    counts = {cat: 0 for cat in STRUCTURE_CATEGORIES}
    for log in populated:
        fail_row = n_row = None
        mid = log.get("map_id")
        if fail_all is not None and n_all is not None and mid is not None:
            idx = int(mid)
            if 0 <= idx < fail_all.shape[0] and idx < n_all.shape[0]:
                fail_row = fail_all[idx]
                n_row = n_all[idx]
        cat = classify_structure(log, fail_ema=fail_row, outcome_n=n_row)
        counts[cat] += 1
        if "map_id" in log:
            map_categories[int(log["map_id"])] = cat

    n_scen = float(len(populated))
    stats = {f"{prefix}/{cat}_n": float(counts[cat]) for cat in STRUCTURE_CATEGORIES}
    stats[f"{prefix}/maps"] = n_scen
    if n_scen:
        for cat in STRUCTURE_CATEGORIES:
            stats[f"{prefix}/{cat}_share"] = float(counts[cat] / n_scen)
    return stats, map_categories


PLR_HPARAM_KEYS = (
    "temperature",
    "staleness_coef",
    "score_aggregate",
    "score_transform",
    "invert_scores",
)


def sampler_hparams(sampler):
    if sampler is None:
        return {}
    return {
        "temperature": float(sampler.temperature),
        "staleness_coef": float(sampler.staleness_coef),
        "score_aggregate": str(sampler.score_aggregate),
        "score_transform": str(sampler.score_transform),
        "invert_scores": bool(sampler.invert_scores),
    }


def unpack_plr_state(plr_state):
    """Accept (scores, seen), an outcomes tuple, or a dict."""
    if plr_state is None:
        return None
    if isinstance(plr_state, dict):
        packed = {
            "scores": plr_state.get("scores"),
            "seen": plr_state.get("seen"),
            "fail_ema": plr_state.get("fail_ema"),
            "coll_ema": plr_state.get("coll_ema"),
            "hit_ema": plr_state.get("hit_ema"),
            "outcome_n": plr_state.get("outcome_n"),
        }
        for key in PLR_HPARAM_KEYS:
            if key in plr_state and plr_state[key] is not None:
                packed[key] = plr_state[key]
        for key in ("visits", "sample_weights"):
            if key in plr_state and plr_state[key] is not None:
                packed[key] = plr_state[key]
        return packed
    scores, seen = plr_state[0], plr_state[1]
    fail = coll = hits = n = None
    if len(plr_state) >= 6:
        fail, coll, hits, n = plr_state[2], plr_state[3], plr_state[4], plr_state[5]
    elif len(plr_state) >= 5:
        fail, coll, n = plr_state[2], plr_state[3], plr_state[4]
    return {
        "scores": scores,
        "seen": seen,
        "fail_ema": fail,
        "coll_ema": coll,
        "hit_ema": hits,
        "outcome_n": n,
    }


def analyze_scenario_results(logs, plr_state=None, prefix="analyze", map_score="max_mc"):
    """Structure split plus window means, keyed for wandb ``analyze/`` panels."""
    populated = [
        log
        for log in logs or []
        if log and float(log.get("n", 0) or 0) > 0 and "score" in log and "_plr_scores" not in log
    ]
    stats = {f"{prefix}/maps": float(len(populated))}
    struct_stats, map_categories = structure_scalars(
        populated, prefix=f"{prefix}/structure", plr_state=plr_state
    )
    stats.update(struct_stats)
    for lens, key, invert in (
        ("success", "score", False),
        ("failure", "collision_rate", True),
        ("return", "episode_return", False),
    ):
        rates, ns = [], []
        for log in populated:
            if key not in log:
                continue
            value = float(log[key])
            rates.append((1.0 - value) if invert else value)
            ns.append(float(log["n"]))
        if ns:
            nsum = float(sum(ns))
            stats[f"{prefix}/{lens}/rate"] = float(sum(r * n for r, n in zip(rates, ns)) / nsum)
    if plr_state is None or not map_categories:
        return stats
    packed = unpack_plr_state(plr_state)
    scores = np.asarray(packed["scores"], dtype=np.float64).reshape(-1)
    seen = np.asarray(packed["seen"], dtype=bool).reshape(-1)
    ids = np.fromiter(map_categories.keys(), dtype=np.int64)
    ids = ids[(ids >= 0) & (ids < scores.shape[0])]
    if ids.size == 0:
        return stats
    struct = f"{prefix}/structure"
    cats = np.array([map_categories[int(i)] for i in ids])
    window_seen = seen[ids]
    score_name = str(map_score or "max_mc").lower().replace("-", "_")
    weights = score_replay_weights(
        scores, seen, invert_scores=score_name in ("return", "episode_return")
    )
    denom_ids = ids[window_seen]
    denom = float(weights[denom_ids].sum()) if denom_ids.size else 0.0
    for cat in STRUCTURE_CATEGORIES:
        mask = (cats == cat) & window_seen
        stats[f"{struct}/plr_mean_{cat}"] = float(scores[ids[mask]].mean()) if mask.any() else 0.0
        stats[f"{struct}/plr_weight_{cat}"] = (
            float(weights[ids[mask]].sum() / denom) if denom > 0 and mask.any() else 0.0
        )
    fail_ema = packed.get("fail_ema")
    coll_ema = packed.get("coll_ema")
    outcome_n = packed.get("outcome_n")
    if fail_ema is None or coll_ema is None or outcome_n is None:
        return stats
    fail_ema = np.asarray(fail_ema, dtype=np.float64)
    coll_ema = np.asarray(coll_ema, dtype=np.float64)
    outcome_n = np.asarray(outcome_n, dtype=np.float64)
    hit_ema = packed.get("hit_ema")
    hit_ema = np.zeros_like(fail_ema) if hit_ema is None else np.asarray(hit_ema, dtype=np.float64)
    if fail_ema.ndim != 2 or fail_ema.shape != coll_ema.shape or fail_ema.shape != outcome_n.shape:
        return stats
    if hit_ema.shape != fail_ema.shape:
        hit_ema = np.zeros_like(fail_ema)
    n_maps = fail_ema.shape[0]
    structural = oneoff = crash = dnf = multi = 0
    top1s = []
    worst_hits = []
    for map_id, cat in zip(ids, cats):
        if cat != "localized_failure":
            continue
        idx = int(map_id)
        if idx < 0 or idx >= n_maps:
            continue
        top1 = fail_top1_share(fail_ema[idx], outcome_n[idx], min_episodes=MIN_OUTCOME_EPISODES)
        if top1 is None:
            continue
        top1s.append(top1)
        if top1 >= FAIL_STRUCTURAL_TOP1:
            structural += 1
        else:
            oneoff += 1
        worst_coll = fail_worst_stat(
            fail_ema[idx], coll_ema[idx], outcome_n[idx], min_episodes=MIN_OUTCOME_EPISODES
        )
        if worst_coll is None:
            continue
        if worst_coll >= FAIL_COLLISION_EMA:
            crash += 1
        else:
            dnf += 1
        hits = fail_worst_stat(
            fail_ema[idx], hit_ema[idx], outcome_n[idx], min_episodes=MIN_OUTCOME_EPISODES
        )
        if hits is None:
            continue
        worst_hits.append(hits)
        if hits >= FAIL_MULTI_HIT:
            multi += 1
    n_out = float(len(top1s))
    n_mode = float(crash + dnf)
    n_hit = float(len(worst_hits))
    stats[f"{struct}/lf_outcomes_n"] = n_out
    stats[f"{struct}/lf_structural_share"] = float(structural / n_out) if n_out else 0.0
    stats[f"{struct}/lf_oneoff_share"] = float(oneoff / n_out) if n_out else 0.0
    stats[f"{struct}/lf_mean_top1"] = float(np.mean(top1s)) if top1s else 0.0
    stats[f"{struct}/lf_fail_is_collision"] = float(crash / n_mode) if n_mode else 0.0
    stats[f"{struct}/lf_fail_is_dnf"] = float(dnf / n_mode) if n_mode else 0.0
    stats[f"{struct}/lf_worst_hits"] = float(np.mean(worst_hits)) if worst_hits else 0.0
    stats[f"{struct}/lf_multi_hit_share"] = float(multi / n_hit) if n_hit else 0.0
    return stats


def score_tail_map_ids(plr_state, k, map_dir, num_maps, tail=None, map_score="max_mc"):
    """Live hard-k training maps from the current sampler state.

    Defaults to the hard end of the stored score: high MaxMC/learnability
    (/learnability_hard), low episode-return. Rank transform is not applied.
    Falls back to file-order maps if nothing has been seen yet.
    """
    k = int(k) if k is not None else 200
    num_maps = int(num_maps)
    counts = load_controllable_counts(map_dir, num_maps)
    if tail is None:
        name = str(map_score or "max_mc").lower().replace("-", "_")
        tail = "low" if name in ("return", "episode_return") else "high"
    if plr_state is not None:
        packed = unpack_plr_state(plr_state)
        scores = np.asarray(packed["scores"], dtype=np.float64).reshape(-1)
        seen = np.asarray(packed["seen"], dtype=bool).reshape(-1)
        ids = np.flatnonzero(seen[: min(scores.shape[0], seen.shape[0])])
        if counts is not None:
            counts = np.asarray(counts)
            ids = ids[ids < len(counts)]
            ids = ids[np.asarray(counts[ids]) > 0]
        if ids.size:
            k = min(max(k, 1), int(ids.size))
            order = np.argsort(scores[ids], kind="mergesort")
            picked = ids[order[-k:] if tail == "high" else order[:k]]
            return np.asarray(picked, dtype=np.int32)
    chosen = []
    for map_id in range(max(num_maps, 1)):
        n = 1 if counts is None or map_id >= len(counts) else int(counts[map_id])
        if n <= 0:
            continue
        chosen.append(map_id)
        if len(chosen) >= max(k, 1):
            break
    return np.asarray(chosen or [0], dtype=np.int32)


def save_plr_state(path, plr_state, epoch=None, global_step=None):
    if plr_state is None:
        return None
    packed = unpack_plr_state(plr_state)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    payload = {
        "scores": np.asarray(packed["scores"], dtype=np.float64),
        "seen": np.asarray(packed["seen"], dtype=bool),
        "epoch": np.int64(-1 if epoch is None else epoch),
        "global_step": np.int64(-1 if global_step is None else global_step),
    }
    if packed.get("fail_ema") is not None:
        payload["fail_ema"] = np.asarray(packed["fail_ema"], dtype=np.float64)
        payload["coll_ema"] = np.asarray(packed["coll_ema"], dtype=np.float64)
        payload["outcome_n"] = np.asarray(packed["outcome_n"], dtype=np.float64)
        if packed.get("hit_ema") is not None:
            payload["hit_ema"] = np.asarray(packed["hit_ema"], dtype=np.float64)
    if packed.get("temperature") is not None:
        payload["temperature"] = np.float64(packed["temperature"])
        payload["staleness_coef"] = np.float64(packed["staleness_coef"])
        payload["score_aggregate"] = np.asarray(str(packed["score_aggregate"]))
        payload["score_transform"] = np.asarray(str(packed.get("score_transform", "rank")))
        payload["invert_scores"] = np.bool_(packed.get("invert_scores", False))
    if packed.get("visits") is not None:
        payload["visits"] = np.asarray(packed["visits"], dtype=np.int64)
    if packed.get("sample_weights") is not None:
        payload["sample_weights"] = np.asarray(packed["sample_weights"], dtype=np.float64)
    np.savez_compressed(path, **payload)
    return path


SAMPLING_TRACK_COLUMNS = (
    "epoch",
    "global_step",
    "temperature",
    "staleness_coef",
    "formula_top200",
    "live_top200",
    "visit_top200",
    "formula_lf",
    "live_lf",
    "visit_lf",
    "formula_gs",
    "visit_gs",
    "score_visit_spearman",
    "visit_gini",
    "top200_lf_share",
    "n_visits",
    "n_lf",
    "n_seen",
)


def _sampling_track_from_packed(packed, k=200):
    if packed is None or packed.get("scores") is None or packed.get("seen") is None:
        return None
    temperature = packed.get("temperature", 2.0)
    staleness = packed.get("staleness_coef", 0.0)
    return sampling_track_stats(
        packed["scores"],
        packed["seen"],
        visits=packed.get("visits"),
        sample_weights=packed.get("sample_weights"),
        temperature=2.0 if temperature is None else float(temperature),
        staleness_coef=0.0 if staleness is None else float(staleness),
        invert_scores=bool(packed.get("invert_scores", False)),
        score_transform=str(packed.get("score_transform", "rank")),
        fail_ema=packed.get("fail_ema"),
        outcome_n=packed.get("outcome_n"),
        k=k,
    )


def append_sampling_track(out_dir, plr_state, epoch=None, global_step=None, k=200):
    """Append one checkpoint row and return wandb keys for the same numbers."""
    packed = unpack_plr_state(plr_state)
    stats = _sampling_track_from_packed(packed, k=k)
    if stats is None:
        return None
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "sampling_track.csv")
    if _track_epoch_written(path, epoch):
        return None
    row = {
        "epoch": "" if epoch is None else int(epoch),
        "global_step": "" if global_step is None else int(global_step),
        "temperature": "" if packed.get("temperature") is None else float(packed["temperature"]),
        "staleness_coef": "" if packed.get("staleness_coef") is None else float(packed["staleness_coef"]),
    }
    row.update(stats)
    write_header = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SAMPLING_TRACK_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({key: _track_cell(row[key]) for key in SAMPLING_TRACK_COLUMNS})
    _print_sampling_track(epoch, stats)
    logged = {}
    for key, value in stats.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(number):
            logged[f"sampling/{key}"] = number
    return logged


def _track_epoch_written(path, epoch):
    if epoch is None or not os.path.exists(path):
        return False
    with open(path) as handle:
        lines = handle.readlines()
    if len(lines) < 2:
        return False
    return lines[-1].split(",", 1)[0] == str(int(epoch))


def _track_cell(value):
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    if not np.isfinite(number):
        return ""
    return number


def _print_sampling_track(epoch, stats):
    def pct(key):
        value = stats.get(key, float("nan"))
        if not isinstance(value, float) or not np.isfinite(value):
            return "—"
        return f"{100.0 * value:.1f}%"

    def num(key):
        value = stats.get(key, float("nan"))
        if not isinstance(value, float) or not np.isfinite(value):
            return "—"
        return f"{value:.2f}"

    print(
        f"[sampling] epoch={epoch} "
        f"식 top200={pct('formula_top200')} "
        f"live top200={pct('live_top200')} "
        f"방문 top200={pct('visit_top200')} "
        f"식 LF={pct('formula_lf')} "
        f"방문 LF={pct('visit_lf')} "
        f"spearman={num('score_visit_spearman')} "
        f"gini={num('visit_gini')}"
    )


def load_plr_state(path):
    with np.load(path) as data:
        scores = np.asarray(data["scores"], dtype=np.float64)
        seen = np.asarray(data["seen"], dtype=bool)
        epoch = int(data["epoch"]) if "epoch" in data else None
        global_step = int(data["global_step"]) if "global_step" in data else None
    return scores, seen, epoch, global_step


def collect_train_plr_state(vecenv, worker_states=None):
    hparams = {}
    if worker_states:
        for state in worker_states.values():
            if isinstance(state, dict):
                hparams = {k: state[k] for k in PLR_HPARAM_KEYS if k in state}
                if hparams:
                    break
        merged = merge_sampler_states(worker_states.values())
        if merged is None:
            return None
        out = merged if isinstance(merged, dict) else {"scores": merged[0], "seen": merged[1]}
        out.update(hparams)
        weights = _mean_worker_weights(worker_states.values())
        if weights is not None:
            out["sample_weights"] = weights
        return out
    states = []
    envs = getattr(vecenv, "envs", None)
    if envs:
        candidates = [env for env in envs if getattr(env, "level_sampler", None) is not None]
    elif not hasattr(vecenv, "processes"):
        driver = getattr(vecenv, "driver_env", None)
        candidates = [driver] if getattr(driver, "level_sampler", None) is not None else []
    else:
        candidates = []
    for env in candidates:
        sampler = env.level_sampler
        state = {
            "scores": sampler.scores,
            "seen": sampler.seen,
            "visits": sampler.visits,
            "sample_weights": sampler.sample_weights(),
        }
        state.update(sampler_hparams(sampler))
        tracker = getattr(env, "fail_tracker", None)
        if tracker is not None:
            state.update(tracker.state_dict())
        states.append(state)
    if not states:
        return None
    merged = merge_sampler_states(states)
    if merged is None:
        return None
    out = merged if isinstance(merged, dict) else {"scores": merged[0], "seen": merged[1]}
    out.update(sampler_hparams(candidates[0].level_sampler))
    weights = _mean_worker_weights(states)
    if weights is not None:
        out["sample_weights"] = weights
    return out


def _mean_worker_weights(states):
    rows = []
    for state in states:
        if not isinstance(state, dict):
            continue
        weights = state.get("sample_weights")
        if weights is None:
            continue
        rows.append(np.asarray(weights, dtype=np.float64).reshape(-1))
    if not rows:
        return None
    return np.mean(np.stack(rows, axis=0), axis=0)


class Evaluator:
    """Evaluates policies in self_play or human_replay mode, with optional rendering.

    Initializes the eval envs needed based on eval config flags:
    - human_replay_eval: creates sp_env + hr_env
    - render_eval: creates sp_env (if not already created)

    Self-play eval rolls the current hard-k training maps by the live PLR
    score (high MaxMC/learnability; k matches human-replay's 200
    validation maps) and labels them from the training fail EMA, not the
    single eval roll. Human-replay eval stays on ``eval.map_dir``.
    """

    RENDER_FIRST = "first"
    RENDER_RANDOM = "random"
    RENDER_WORST_SCORE = "worst_score"
    RENDER_WORST_COLLISION = "worst_collision"

    def __init__(self, configs, logger=None, map_id_queue=None):
        self.configs = configs
        self.logger = logger
        # Match the training C horizon so timeout maps still call add_log.
        self.sim_steps = int(configs["env"].get("episode_length") or 110)
        self.self_play_stats = None
        self.human_replay_stats = None
        self.sp_env = None
        self.hr_env = None
        self.render_env_idx = 0  # Which of the vecenvs to use for rendering
        self.inference_lambda_values = [0.0, 0.01, 0.05, 0.2]
        self.lambda_sweep_results = {}  # {lambda_val: collision_rate}
        self.train_sp_queue = None
        self.train_num_maps = int(configs["env"]["num_maps"])
        self.train_map_dir = configs["env"]["map_dir"]
        self.map_id_queue = None if map_id_queue is None else np.asarray(map_id_queue, dtype=np.int32)

        self._unpack_eval_configs(configs)

    def _unpack_eval_configs(self, configs):
        eval_config = copy.deepcopy(configs)
        # Create separate evaluation environments based on specified configs
        eval_config["env"]["termination_mode"] = 1  # Important to ensure correct statistics
        backend = eval_config["eval"].get("backend", "PufferEnv")
        eval_config["env"]["map_dir"] = eval_config["eval"]["map_dir"]
        eval_config["env"]["num_maps"] = 200  # Interactive validation set
        eval_config["env"]["num_agents"] = eval_config["eval"]["num_eval_agents"]
        eval_config["env"]["episode_length"] = int(self.sim_steps)
        eval_config["vec"] = dict(backend=backend, num_envs=1)
        eval_config["env"]["fix_lambdas"] = True
        eval_config["env"]["fix_rewards"] = True  # Fix to the ini file ones for all agents
        eval_config["env"]["async_resets"] = False  # Important
        eval_config["env"]["lambda_value"] = configs["env"]["lambda_value"]
        eval_config["env"]["obs_partner_noise_speed"] = 0.0
        eval_config["env"]["obs_partner_noise_pos"] = 0.0
        eval_config["env"]["map_sampling_strategy"] = "uniform"

        self.hr_eval_config = copy.deepcopy(eval_config)
        self.hr_eval_config["env"]["control_mode"] = "control_sdc_only"
        self.hr_eval_config["env"]["goal_behavior"] = 0  # Remove and terminate at goal
        self.sp_eval_config = copy.deepcopy(eval_config)
        self.sp_eval_config["env"]["control_mode"] = "control_agents"
        # SP eval uses the training pool. HR stays on val.
        self.sp_eval_config["env"]["map_dir"] = self.train_map_dir
        self.sp_eval_config["env"]["num_maps"] = self.train_num_maps
        k = int(self.configs["eval"].get("score_tail_k", 200))
        if self.map_id_queue is not None and len(self.map_id_queue) > 0:
            queue = np.ascontiguousarray(self.map_id_queue, dtype=np.int32)
        else:
            queue = score_tail_map_ids(None, k, self.train_map_dir, self.train_num_maps)
        queue = np.asarray(queue, dtype=np.int32)
        counts = load_controllable_counts(self.train_map_dir, self.train_num_maps)
        n_agents = 0
        for map_id in queue:
            if counts is None or not (0 <= int(map_id) < len(counts)):
                n_agents += 1
            else:
                n_agents += max(int(counts[int(map_id)]), 1)
        n_agents = max(n_agents, 1)
        self.sp_eval_config["env"]["map_id_queue"] = queue
        self.sp_eval_config["env"]["num_agents"] = int(n_agents)
        self.train_sp_queue = queue
        self.train_sp_queue_agents = n_agents
        self.render_select_mode = self.configs["eval"]["render_select_mode"]
        self.render_sp_rollout = self.configs["eval"]["render_self_play_eval"]
        self.render_hr_rollout = self.configs["eval"]["render_human_replay_eval"]

    def select_render_env(self, env_logs):
        """Select which environment to render based on per-env rollout statistics.
        Args:
            env_logs: List of dicts, one per environment. Each dict contains
                aggregated agent statistics (score, collision_rate, offroad_rate, etc.)
                with 'n' being the number of controlled agents in that env.
                Empty dicts indicate no data was collected for that env.

        Returns:
            int: Index of the environment to render.
        """
        mode = self.render_select_mode
        if mode == self.RENDER_FIRST:
            return 0
        if mode == self.RENDER_RANDOM:
            return np.random.randint(len(env_logs))

        populated = [(i, log) for i, log in enumerate(env_logs) if log]

        if not populated:
            return 0

        if mode == self.RENDER_WORST_SCORE:
            return min(populated, key=lambda x: x[1].get("score", 1.0))[0]
        elif mode == self.RENDER_WORST_COLLISION:
            return max(populated, key=lambda x: x[1].get("collision_rate", 0.0))[0]
        # Add other modes based on desiderata here
        return 0

    def rollout(self, policy, mode="self_play", view_mode=None):
        from pufferlib.ocean.drive.drive import RenderView

        if view_mode is None:
            view_mode = RenderView.FULL_SIM_STATE

        env = self.hr_env if mode == "human_replay" else self.sp_env
        render_eval = self.render_sp_rollout if mode == "self_play" else self.render_hr_rollout
        driver = env.driver_env

        needs_stats_first = render_eval and self.render_select_mode not in (self.RENDER_FIRST, self.RENDER_RANDOM)

        if needs_stats_first:
            env_logs = self._run_rollout(policy, env, per_env_logs=True)
            render_env_idx = self.select_render_env(env_logs)

        else:
            render_env_idx = self.select_render_env([{}] * driver.num_envs)

        env_statistics = self._run_rollout(
            policy,
            env,
            mode,
            render_env_idx if render_eval else None,
            per_env_logs=True,
            view_mode=view_mode,
        )

        env_statistics = self._attach_map_ids(driver, env_statistics)

        if mode == "self_play":
            self.self_play_stats = env_statistics
            if self.self_play_stats and self.self_play_stats[0]:
                self.self_play_stats[0]["render_env_idx"] = render_env_idx
        elif mode == "human_replay":
            self.human_replay_stats = env_statistics
            if self.human_replay_stats and self.human_replay_stats[0]:
                self.human_replay_stats[0]["render_env_idx"] = render_env_idx

    def _attach_map_ids(self, driver, logs):
        if not logs:
            return logs
        map_ids = getattr(driver, "map_ids", None)
        for i, log in enumerate(logs):
            if not log:
                continue
            if map_ids is not None and i < len(map_ids):
                log["map_id"] = int(map_ids[i])
        return logs

    def _run_rollout(self, policy, env, mode, render_env_idx=None, per_env_logs=False, view_mode=None):
        """Run a single rollout. If render_env_idx is not None, render that env."""
        from pufferlib.ocean.drive.drive import RenderView

        if view_mode is None:
            view_mode = RenderView.FULL_SIM_STATE

        driver = env.driver_env
        num_agents = env.observation_space.shape[0]
        device = self.configs["train"]["device"]

        # Reset environment
        obs, info = env.reset()
        terminals = np.zeros((num_agents, 1), dtype=bool)

        # Initialize RNN state if needed
        state = {}
        if self.configs["train"]["use_rnn"]:
            state = dict(
                lstm_h=torch.zeros(num_agents, policy.hidden_size, device=device),
                lstm_c=torch.zeros(num_agents, policy.hidden_size, device=device),
            )

        info_list = []
        for time_idx in range(self.sim_steps):
            if mode == "human_replay" and not terminals[render_env_idx]:
                driver.render(view_mode=view_mode, env_idx=render_env_idx)
            elif mode == "self_play" and render_env_idx is not None:
                driver.render(view_mode=view_mode, env_idx=render_env_idx)

            # Get action from policy
            with torch.no_grad():
                ob_tensor = torch.as_tensor(obs).to(device)
                logits, value = policy.forward_eval(ob_tensor, state)
                action, logprob, _ = pufferlib.pytorch.sample_logits(logits)
                action_np = action.cpu().numpy().reshape(env.action_space.shape)

            # Clip continuous actions to valid range
            if isinstance(logits, torch.distributions.Normal):
                action_np = np.clip(action_np, env.action_space.low, env.action_space.high)

            # Step environment
            obs, rewards, terminals, truncated, info_list = env.step(action_np, per_env_logs=per_env_logs)

            if truncated.all():
                break

        return info_list

    def run_lambda_sweep(self, policy, load_env_fn_from_config):
        """Run human replay rollouts across inference lambda values and collect stats.

        Args:
            policy: The policy to evaluate.
            load_env_fn_from_config: Callable(config) that creates a new hr_env.
        """
        self.lambda_sweep_results = {}
        for lam in self.inference_lambda_values:
            config = copy.deepcopy(self.hr_eval_config)
            config["env"]["fix_lambdas"] = True
            config["env"]["lambda_value"] = lam

            self.hr_env = load_env_fn_from_config(config)
            self.rollout(policy, mode="human_replay")
            self.hr_env.close()

            if self.human_replay_stats is not None:
                self.lambda_sweep_results[lam] = {
                    "collision_rate": self.human_replay_stats.get("collision_rate", 0.0),
                    "score": self.human_replay_stats.get("score", 0.0),
                }
            else:
                self.lambda_sweep_results[lam] = {"collision_rate": 0.0, "score": 0.0}

    def log_lambda_sweep(self, epoch):
        """Log the lambda sweep results as scalar metrics and a seaborn swarmplot to wandb."""
        if not (self.logger and hasattr(self.logger, "wandb") and self.logger.wandb):
            return
        if not self.lambda_sweep_results:
            return
        import wandb

        df = pd.DataFrame(self.lambda_sweep_results).T
        df.index.name = "lambda"

        fig, ax = plt.subplots(1, 1, figsize=(4, 4), dpi=150)
        ax.set_title(f"Effect of λ (regularization strength) \n Epoch {epoch}")
        sns.lineplot(data=df, x="lambda", y="collision_rate", marker="s", color="tab:blue", ax=ax)
        ax.set_ylabel("Human-replay collision rate", color="tab:blue")
        ax.tick_params(axis="y", labelcolor="tab:blue")
        ax.set_xlabel(r"$λ$")
        ax.set_ylim(0, 0.5)

        ax2 = ax.twinx()
        sns.lineplot(data=df, x="lambda", y="score", marker="o", color="tab:orange", ax=ax2)
        ax2.set_ylabel("Score", color="tab:orange")
        ax2.tick_params(axis="y", labelcolor="tab:orange")
        ax2.set_ylim(0, 1)

        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        self.logger.wandb.log({"eval/lambda_effect": wandb.Image(fig)})
        plt.close(fig)

    def run_collision_reward_sweep(self, policy, load_env_fn_from_config):
        """Run human replay rollouts across collision reward values and collect stats.

        Args:
            policy: The policy to evaluate.
            load_env_fn_from_config: Callable(config) that creates a new hr_env.
        """
        self.collision_reward_sweep_results = {}
        self.inference_collision_reward_values = [0.1, 0.0, -0.1, -0.3]

        for reward_val in self.inference_collision_reward_values:
            config = copy.deepcopy(self.hr_eval_config)
            config["env"]["fix_rewards"] = True
            config["env"]["reward_vehicle_collision"] = reward_val

            self.hr_env = load_env_fn_from_config(config)
            self.rollout(policy, mode="human_replay")
            self.hr_env.close()

            if self.human_replay_stats is not None:
                self.collision_reward_sweep_results[reward_val] = {
                    "collision_rate": self.human_replay_stats["collision_rate"],
                    "score": self.human_replay_stats.get("score", 0.0),
                }
            else:
                self.collision_reward_sweep_results[reward_val] = {"collision_rate": 0.0, "score": 0.0}

    def log_collision_reward_sweep(self, epoch):
        """Log the collision reward sweep results as a plot to wandb."""
        if not (self.logger and hasattr(self.logger, "wandb") and self.logger.wandb):
            return
        if not self.collision_reward_sweep_results:
            return
        import wandb

        df = pd.DataFrame(self.collision_reward_sweep_results).T
        df.index.name = "collision_reward"

        fig, ax = plt.subplots(1, 1, figsize=(4, 4), dpi=150)
        ax.set_title(f"Effect of collision penalty conditioning\nEpoch {epoch}")
        sns.lineplot(data=df, x="collision_reward", y="collision_rate", marker="s", color="tab:purple", ax=ax)
        ax.set_ylabel("Human-replay collision rate", color="tab:purple")
        ax.tick_params(axis="y")
        ax.set_xlabel("Collision penalty (conditioning value)")
        ax.set_ylim(0, 1.0)

        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        self.logger.wandb.log({"eval/collision_reward_effect": wandb.Image(fig)})
        plt.close(fig)

    def log_videos(self, eval_mode, epoch):
        """Log all mp4s in local path to wandb after env close has flushed ffmpeg pipes."""
        import os
        import glob

        if not (self.logger and hasattr(self.logger, "wandb") and self.logger.wandb):
            # Still clean up even if not logging
            for p in glob.glob("*.mp4"):
                os.remove(p)
            return

        import wandb

        video_files = glob.glob("*.mp4")
        if not video_files:
            print("Warning: no render videos found in local path")
            return

        render_mode = self.render_select_mode
        for p in video_files:
            scenario_id = os.path.splitext(os.path.basename(p))[0]
            caption = f"scene_{scenario_id}_epoch_{epoch}_select_{render_mode}"
            self.logger.wandb.log({f"render/{eval_mode}": wandb.Video(p, format="mp4", caption=caption)})

        # Clean up
        for p in video_files:
            os.remove(p)

    def collect_stats(self, plr_state=None):
        stats = {}

        if self.human_replay_stats is not None:
            populated = [log for log in self.human_replay_stats if log and log.get("n", 0) > 0]
            if populated:
                collisions_per_agent = np.array([log["collisions_per_agent"] for log in populated])
                did_collide = np.array([log["collision_rate"] for log in populated])
                stats["eval/hr_mean_collisions_per_agent"] = float(np.mean(collisions_per_agent))
                stats["eval/hr_mean_did_collide"] = float(np.mean(did_collide))
                stats["eval/hr_score"] = float(np.mean([log["score"] for log in populated]))

        if self.self_play_stats is not None:
            populated = [log for log in self.self_play_stats if log and log.get("n", 0) > 0]
            if populated:
                collisions_per_agent = np.array([log["collisions_per_agent"] for log in populated])
                did_collide = np.array([log["collision_rate"] for log in populated])
                stats["eval/sp_mean_collisions_per_agent"] = float(np.mean(collisions_per_agent))
                stats["eval/sp_mean_did_collide"] = float(np.mean(did_collide))
                stats["eval/sp_score"] = float(np.mean([log["score"] for log in populated]))
                stats["eval/sp_num_agents"] = float(np.mean([log["n"] for log in populated]))
            map_score = self.configs.get("env", {}).get("map_score", "max_mc")
            if plr_state is not None:
                packed = unpack_plr_state(plr_state)
                scores = np.asarray(packed["scores"], dtype=np.float64).reshape(-1)
                seen = np.asarray(packed["seen"], dtype=bool).reshape(-1)
                k = int(self.configs.get("eval", {}).get("score_tail_k", 200))
                for tail, prefix in (("low", "analyze/lowk"), ("high", "analyze/highk")):
                    ids = np.asarray(
                        score_tail_map_ids(
                            plr_state,
                            k,
                            self.train_map_dir,
                            self.train_num_maps,
                            tail=tail,
                            map_score=map_score,
                        ),
                        dtype=np.int64,
                    )
                    stats[f"{prefix}/k"] = float(ids.size)
                    stats[f"{prefix}/seen_n"] = float(seen.sum())
                    ids = ids[(ids >= 0) & (ids < scores.shape[0])]
                    if ids.size:
                        selected = scores[ids]
                        stats[f"{prefix}/plr_mean"] = float(selected.mean())
                        stats[f"{prefix}/plr_min"] = float(selected.min())
                        stats[f"{prefix}/plr_max"] = float(selected.max())
            stats.update(
                analyze_scenario_results(
                    self.self_play_stats,
                    plr_state=plr_state,
                    map_score=map_score,
                )
            )

        return stats
