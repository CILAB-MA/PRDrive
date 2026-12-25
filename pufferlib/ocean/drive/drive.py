import numpy as np
import gymnasium
import json
import struct
import os

import torch
import pufferlib
import math
from enum import IntEnum
from pufferlib.ocean.drive import binding
from pufferlib.ocean.drive.level_sampler import LevelSampler, plr_hypers_for_score
from pufferlib.ocean.benchmark.structure import FailTracker, localized_collision_score
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use("Agg")  # non-interactive backend


def _load_resume_plr(env, path, n_workers):
    """Copy a merged PLR file into this worker.

    Visits and episode counts are split across workers so a later merge
    adds back to the saved totals. Scores and fail rates are copied as they are.
    """
    n_workers = max(1, int(n_workers))
    with np.load(path) as data:
        scores = np.asarray(data["scores"], dtype=np.float64)
        seen = np.asarray(data["seen"], dtype=bool)
        visits = np.asarray(data["visits"], dtype=np.int64) if "visits" in data.files else None
        fail = np.asarray(data["fail_ema"], dtype=np.float64) if "fail_ema" in data.files else None
        coll = np.asarray(data["coll_ema"], dtype=np.float64) if "coll_ema" in data.files else None
        hit = np.asarray(data["hit_ema"], dtype=np.float64) if "hit_ema" in data.files else None
        outcome = np.asarray(data["outcome_n"], dtype=np.float64) if "outcome_n" in data.files else None
    sampler = env.level_sampler
    if scores.shape[0] != sampler.num_maps or seen.shape[0] != sampler.num_maps:
        raise ValueError(f"resume PLR has {scores.shape[0]} maps, sampler has {sampler.num_maps}")
    sampler.scores[:] = scores
    sampler.seen[:] = seen
    if visits is not None and visits.shape[0] == sampler.num_maps:
        sampler.visits[:] = visits // n_workers
    tracker = getattr(env, "fail_tracker", None)
    if tracker is None or fail is None or coll is None or hit is None or outcome is None:
        return
    width = min(int(fail.shape[1]), tracker.fail_ema.shape[1])
    tracker.fail_ema[:, :width] = fail[:, :width]
    tracker.coll_ema[:, :width] = coll[:, :width]
    tracker.hit_ema[:, :width] = hit[:, :width]
    tracker.outcome_n[:, :width] = outcome[:, :width] / n_workers


class RenderView(IntEnum):
    FULL_SIM_STATE = 0  # Orthographic top-down, fully observable simulator state
    BEV_AGENT_OBS = 1  # Orthographic top-down, only show what the selected agent can observe
    AGENT_PERSP = 2  # Third-person perspective following selected agent
    SENSOR_NOISE = 3  # Agent view, including perception noise


class RegMode(IntEnum):
    NONE = 0
    LOG_PROB_DIRECT = 1
    KL_ANCHOR = 2


DYNAMICS_MODEL_MAP = {"classic": 0, "jerk": 1, "delta_local": 2}
# Steps stored per agent in map binaries. 91 = WOMD (9.1 s at 10 Hz); longer for e.g. full nuPlan scenes.
DEFAULT_TRAJECTORY_LENGTH = 91
CONTROLLER_MAP = {
    "static": 0,
    "policy": 1,
    "replay": 2,
    "idm": 3,
    "corridor_idm": 4,
}


class Drive(pufferlib.PufferEnv):
    def __init__(
        self,
        render_mode=RenderView.FULL_SIM_STATE,
        report_interval=1,
        width=1280,
        height=1024,
        human_agent_idx=0,
        reward_vehicle_collision=-0.5,
        reward_offroad_collision=-0.5,
        reward_goal=1.0,
        reward_goal_progress=0.0,
        reward_route_progress=0.0,
        early_collision_end=-1,
        reward_goal_progress_hard_only=False,  # if True, dense progress only on fail_cars slots
        reward_goal_progress_gate_collision=False,  # if True, skip progress on vehicle-collision steps
        goal_behavior=0,
        goal_target_distance=10.0,
        goal_radius=2.0,
        goal_speed=20.0,
        collision_behavior=0,
        offroad_behavior=0,
        dt=0.1,
        episode_length=None,
        termination_mode=None,
        resample_frequency=91,
        num_maps=100,
        num_agents=512,
        action_type="discrete",
        dynamics_model="classic",
        buf=None,
        seed=1,
        init_steps=0,
        init_mode="create_all_valid",
        control_mode="control_vehicles",
        sdc_controller="policy",
        non_sdc_controller="policy",
        non_vehicle_controller="auto",
        max_controlled_agents=32,
        map_dir="resources/drive/binaries/training",
        ini_file_path="pufferlib/config/ocean/drive.ini",
        reg_mode="None",
        anchor_cpt_path=None,
        uses_memory=False,
        memory_size=0,
        fix_rewards=False,
        fix_lambdas=True,
        lambda_value=0.0,
        obs_partner_noise_speed=0.0,
        obs_partner_noise_pos=0.0,
        async_resets=True,
        # PLR args
        map_sampling_strategy="uniform",  # "uniform", "prioritized", or "sequential"
        map_score="return",  # "return", "max_mc", "learnability", "learnability_hard", "localized_coll", "racgen"
        plr_temperature=None,  # rank β; None uses the CL4AD preset for map_score
        plr_staleness_coef=None,  # staleness ρ; None uses the CL4AD preset for map_score
        score_aggregate="mean",  # per-vehicle collapse: mean, top, cvar, or lse_beta
        lse_initial_beta=1.5,  # epoch 0. The default rises from 1.5 toward 50.
        lse_final_beta=50.0,
        eval_map_log_path=None,  # eval only: save per-map logs (see _dump_map_logs)
        map_id_queue=None,  # optional explicit map ids for eval; C still stops at the agent budget
        track_car_outcomes=False,  # uniform only: record per-car fail/collision without PLR
        fail_cars_path=None,  # optional fail_cars.npz for hard-slot agent mask
    ):
        # env
        self.dt = dt
        self.render_mode = render_mode
        self.num_maps = num_maps
        self.report_interval = report_interval
        self.eval_map_log_path = eval_map_log_path
        self._explicit_map_id_queue = (
            None if map_id_queue is None else np.ascontiguousarray(map_id_queue, dtype=np.int32)
        )
        self._excluded_masks = {}
        exclusion_file = os.getenv("DRIVE_EXCLUSIONS")
        manifest = os.path.join(map_dir, "drive_manifest.json")
        self._prepared = os.path.isfile(manifest)
        if self._prepared:
            if exclusion_file:
                raise ValueError("Unset DRIVE_EXCLUSIONS for a prepared dataset")
            with open(manifest) as src:
                prepared = json.load(src)
            cfg = prepared["settings"]
            if (num_maps != prepared["num_maps"] or init_steps != 0 or
                    control_mode != "control_agents" or init_mode != "create_all_valid" or
                    goal_behavior != 0 or dynamics_model != cfg["dynamics_model"] or
                    episode_length != cfg["episode_length"] or dt != cfg["dt"] or
                    goal_radius != cfg["goal_radius"] or early_collision_end != cfg["early_collision_end"]):
                raise ValueError(f"Training settings must match {manifest}: {cfg}, "
                                 f"num_maps={prepared['num_maps']}, control_agents, create_all_valid, init_steps=0")
            self._excluded_masks = {int(k): v for k,v in prepared["masks"].items()}
        elif exclusion_file:
            if not (dynamics_model == "delta_local" and episode_length == 110 and
                    dt == 0.1 and goal_radius == 2.5 and init_steps == 0 and early_collision_end == 5):
                raise ValueError("Drive exclusion settings do not match delta_local training")
            with open(exclusion_file) as src:
                exclusion = json.load(src)
            if os.path.realpath(map_dir) != exclusion["map_dir"] or num_maps != exclusion["num_maps"]:
                raise ValueError("Exclusion file does not match the training pool")
            self._excluded_masks = {int(k): v for k, v in exclusion["masks"].items()}
        self.mix_rate = float(os.getenv("DRIVE_HARD_FRACTION", "0")) if exclusion_file else 0.0
        if not 0 <= self.mix_rate <= 1:
            raise ValueError("DRIVE_HARD_FRACTION must be in [0, 1]")
        self._hard_slots_by_map = None
        self.n_hard_cars = 0
        fail_cars_path = fail_cars_path or os.environ.get("FAIL_CARS_PATH", "") or None
        if self.mix_rate:
            with np.load(fail_cars_path) as targets:
                self.mix_ids = np.unique(targets["original_map_id"]).astype(np.int32)
            if not self.mix_ids.size:
                raise ValueError("No hard maps after exclusions")
            self.mix_rng = np.random.default_rng(seed)
        if self._prepared:
            self._hard_slots_by_map = {int(k): set(v) for k,v in prepared["tracked"].items()}
            self.n_hard_cars = prepared["tracked_agents"]
        elif fail_cars_path and os.path.isfile(fail_cars_path):
            data = np.load(fail_cars_path)
            slots = {}
            # The original pool has no replicated local IDs.
            ids = (data["original_map_id"][:, None] if os.getenv("DRIVE_METRICS_ONLY") == "1"
                   else data["local_copies"])
            for copies, slot in zip(ids, data["car_slot"]):
                for mid in copies:
                    slots.setdefault(int(mid), set()).add(int(slot))
            self._hard_slots_by_map = slots
            self.n_hard_cars = int(len(data["car_slot"]))
            print(f"fail cars mask on  n={self.n_hard_cars} path={fail_cars_path}", flush=True)

        # Which map gets loaded next: "uniform" leaves it to C's rand() (unchanged
        # default behavior); "prioritized" hands C a PLR-ordered candidate queue
        # instead (see binding.c: my_shared's map_id_queue).
        self.map_sampling_strategy = map_sampling_strategy
        self.map_score = map_score
        if map_score not in (
            "return",
            "max_mc",
            "learnability",
            "learnability_hard",
            "localized_coll",
            "racgen",
        ):
            raise ValueError(
                "map_score must be 'return', 'max_mc', 'learnability', "
                "'learnability_hard', 'localized_coll', or 'racgen'. "
                f"Got: {map_score!r}"
            )
        self.plr_temperature, self.plr_staleness_coef = plr_hypers_for_score(
            map_score, temperature=plr_temperature, staleness_coef=plr_staleness_coef
        )
        if map_sampling_strategy == "uniform":
            self.level_sampler = None
            self.fail_tracker = None
        elif map_sampling_strategy in ("prioritized", "sequential"):
            self.level_sampler = LevelSampler(
                num_maps=num_maps,
                seed=seed,
                strategy=map_sampling_strategy,
                temperature=self.plr_temperature,
                staleness_coef=self.plr_staleness_coef,
                max_controlled_agents=max_controlled_agents,
                invert_scores=map_score in ("return", "episode_return"),
                score_aggregate=score_aggregate,
                lse_initial_beta=lse_initial_beta,
                lse_final_beta=lse_final_beta,
            )
            self.fail_tracker = FailTracker(num_maps, max_controlled_agents)
        else:
            raise ValueError(
                f"map_sampling_strategy must be 'uniform', 'prioritized', or 'sequential'. Got: {map_sampling_strategy!r}"
            )
        self.controllable_counts = self._load_controllable_counts(map_dir, num_maps)
        self._plr_value_buf = None
        self._pending_values = None
        self._plr_rewards = None
        self._plr_values = None
        self._plr_dones = None
        self._plr_successes = None
        self._plr_unsafe = None
        if self.level_sampler is not None:
            if self.map_score == "max_mc":
                self._plr_value_buf = buf.get("values") if isinstance(buf, dict) and "values" in buf else None
                self._plr_rewards = []
                self._plr_values = []
                self._plr_dones = []
            elif self.map_score in ("learnability", "learnability_hard", "localized_coll"):
                self._plr_successes = []
                self._plr_dones = []
                self._plr_unsafe = []
            elif self.map_score == "racgen":
                self._plr_rewards = []
                self._plr_dones = []
        self.track_car_outcomes = bool(track_car_outcomes)
        if self.track_car_outcomes and self.fail_tracker is None:
            self.fail_tracker = FailTracker(num_maps, max_controlled_agents)
            self._plr_rewards = []
            self._plr_dones = []
        resume_plr = os.environ.get("PUFFER_RESUME_PLR", "")
        if resume_plr and self.level_sampler is not None:
            _load_resume_plr(self, resume_plr, os.environ.get("PUFFER_RESUME_WORKERS", "1"))
        self._train_progress = buf.get("train_progress") if isinstance(buf, dict) else None
        self.reward_vehicle_collision = reward_vehicle_collision
        self.reward_offroad_collision = reward_offroad_collision
        self.reward_goal = reward_goal
        self.reward_goal_progress = float(reward_goal_progress)
        self.reward_goal_progress_hard_only = bool(reward_goal_progress_hard_only)
        self.reward_goal_progress_gate_collision = bool(reward_goal_progress_gate_collision)
        # When hard-only: keep coef here, pass 0 into C, add progress in Python for hard slots.
        self._goal_progress_coef = float(reward_goal_progress)
        self._c_reward_goal_progress = (
            0.0 if self.reward_goal_progress_hard_only else self.reward_goal_progress
        )
        self._prev_goal_dist = None
        if self.reward_goal_progress_hard_only and self._goal_progress_coef != 0.0:
            print(
                f"goal progress hard-only on  coef={self._goal_progress_coef}"
                f" gate_coll={int(self.reward_goal_progress_gate_collision)}",
                flush=True,
            )
        self.goal_radius = goal_radius
        self.goal_speed = goal_speed
        self.goal_behavior = goal_behavior
        self.goal_target_distance = goal_target_distance
        self.collision_behavior = collision_behavior
        self.offroad_behavior = offroad_behavior
        self.human_agent_idx = human_agent_idx
        self.episode_length = episode_length
        self.termination_mode = termination_mode
        self.resample_frequency = resample_frequency
        self.dynamics_model = dynamics_model
        self.ini_file_path = ini_file_path
        self.uses_memory = uses_memory
        self.memory_size = memory_size
        self.total_num_samples = 0
        self.max_controlled_agents = max_controlled_agents
        self.anchor_cpt_path = anchor_cpt_path
        self.fix_rewards = fix_rewards
        self.fix_lambdas = fix_lambdas
        self.lambda_value = lambda_value
        self.obs_partner_noise_speed = obs_partner_noise_speed
        self.obs_partner_noise_pos = obs_partner_noise_pos
        self._dynamics_model_flag = DYNAMICS_MODEL_MAP[dynamics_model]
        self.async_resets = bool(async_resets)

        # Observation space calculation
        self.ego_features = binding.EGO_FEATURES_JERK if dynamics_model == "jerk" else binding.EGO_FEATURES

        # Extract observation shapes from constants
        # These need to be defined in C, since they determine the shape of the arrays
        self.max_road_objects = binding.MAX_ROAD_SEGMENT_OBSERVATIONS
        self.max_partner_objects = binding.MAX_AGENTS - 1
        self.partner_features = binding.PARTNER_FEATURES
        self.road_features = binding.ROAD_FEATURES

        self.num_obs = (
            self.ego_features
            + self.max_partner_objects * self.partner_features
            + self.max_road_objects * self.road_features
        )
        self.single_observation_space = gymnasium.spaces.Box(low=-1, high=1, shape=(self.num_obs,), dtype=np.float32)

        self.init_steps = init_steps
        if not -1 <= early_collision_end <= 90:
            raise ValueError("early_collision_end must be -1 (disabled) or 0..90")
        self.early_steps = int(early_collision_end) + 1
        self.reward_route_progress = float(reward_route_progress)
        self.init_mode_str = init_mode
        self.control_mode_str = control_mode
        self.sdc_controller_str = sdc_controller
        self.non_sdc_controller_str = non_sdc_controller
        self.non_vehicle_controller_str = non_vehicle_controller
        self.map_dir = map_dir
        str_to_reg_mode = {
            "None": RegMode.NONE,
            "log_prob_direct": RegMode.LOG_PROB_DIRECT,
            "kl_anchor": RegMode.KL_ANCHOR,
        }
        self.reg_mode = str_to_reg_mode.get(str(reg_mode).strip('"'))

        if self.control_mode_str == "control_vehicles":
            self.control_mode = 0
        elif self.control_mode_str == "control_agents":
            self.control_mode = 1
        elif self.control_mode_str == "control_wosac":
            self.control_mode = 2
        elif self.control_mode_str == "control_sdc_only":
            self.control_mode = 3
        elif self.control_mode_str == "control_mixed_play":
            self.control_mode = 4
        elif self.control_mode_str == "inferred_expert_actions":
            self.control_mode = 5
        elif self.control_mode_str == "expert_replay":
            self.control_mode = 6
        else:
            raise ValueError(
                f"control_mode must be one of 'control_vehicles', 'control_wosac', 'control_agents' or 'control_mixed_play'. Got: {self.control_mode_str}"
            )
        if self.init_mode_str == "create_all_valid":
            self.init_mode = 0
        elif self.init_mode_str == "create_only_controlled":
            self.init_mode = 1
        else:
            raise ValueError(
                f"init_mode must be one of 'create_all_valid' or 'create_only_controlled'. Got: {self.init_mode_str}"
            )

        controller_options = "'static', 'policy', 'replay', 'idm', or 'corridor_idm'"
        if self.sdc_controller_str not in CONTROLLER_MAP:
            raise ValueError(f"sdc_controller must be one of {controller_options}. Got: {self.sdc_controller_str}")
        if self.non_sdc_controller_str not in CONTROLLER_MAP:
            raise ValueError(
                f"non_sdc_controller must be one of {controller_options}. Got: {self.non_sdc_controller_str}"
            )
        if self.non_vehicle_controller_str != "auto" and self.non_vehicle_controller_str not in CONTROLLER_MAP:
            raise ValueError(
                f"non_vehicle_controller must be 'auto' or one of {controller_options}. Got: {self.non_vehicle_controller_str}"
            )
        self.sdc_controller = CONTROLLER_MAP[self.sdc_controller_str]
        self.non_sdc_controller = CONTROLLER_MAP[self.non_sdc_controller_str]
        if self.non_vehicle_controller_str == "auto":
            if self.non_sdc_controller_str in ("idm", "corridor_idm"):
                self.non_vehicle_controller_str = "replay"
            else:
                self.non_vehicle_controller_str = self.non_sdc_controller_str
        self.non_vehicle_controller = CONTROLLER_MAP[self.non_vehicle_controller_str]

        if action_type == "discrete":
            if dynamics_model == "classic":
                # Joint action space (assume dependence)
                self.joint_action_space_size = binding.NUM_ACCEL_BINS * binding.NUM_STEER_BINS
                self.single_action_space = gymnasium.spaces.MultiDiscrete([self.joint_action_space_size])
                # Multi discrete (assume independence)
                # self.single_action_space = gymnasium.spaces.MultiDiscrete([7, 13])
            elif dynamics_model == "delta_local":
                self.single_action_space = gymnasium.spaces.MultiDiscrete(
                    [binding.NUM_DX_BINS, binding.NUM_DY_BINS, binding.NUM_YAW_BINS]
                )
            elif dynamics_model == "jerk":
                # Joint action space (assume dependence) - 4 longitudinal × 3 lateral = 12
                self.single_action_space = gymnasium.spaces.MultiDiscrete([4 * 3])
            else:
                raise ValueError(f"dynamics_model must be 'classic', 'delta_local' or 'jerk'. Got: {dynamics_model}")
        elif action_type == "continuous":
            self.single_action_space = gymnasium.spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)
        else:
            raise ValueError(f"action_space must be 'discrete' or 'continuous'. Got: {action_type}")

        self._action_type_flag = 0 if action_type == "discrete" else 1

        # Check if resources directory exists. Names match C `%03d`: map_000.bin, map_1000.bin.
        binary_path = f"{map_dir}/map_000.bin"
        if not os.path.exists(binary_path):
            raise FileNotFoundError(
                f"Required directory {binary_path} not found. Please ensure the Drive maps are downloaded and installed correctly per docs."
            )

        # Check maps availability
        available_maps = len([name for name in os.listdir(map_dir) if name.endswith(".bin")])
        if num_maps > available_maps:
            raise ValueError(
                f"num_maps ({num_maps}) exceeds available maps in directory ({available_maps}). Please reduce num_maps or add more maps to resources/drive/binaries."
            )

        # Iterate through all maps to count total agents that can be initialized for each map
        self._map_load_idx = 0
        self.map_load_log = []
        map_id_queue = self._build_map_id_queue(num_agents)
        agent_offsets, map_ids, num_envs = binding.shared(
            seed=seed,
            map_dir=map_dir,
            map_id_queue=map_id_queue,
            excluded_masks=self._excluded_masks, check_reachability=bool(os.getenv("DRIVE_EXCLUSIONS")),
            early_steps=self.early_steps,
            num_agents=num_agents,
            num_maps=num_maps,
            init_mode=self.init_mode,
            control_mode=self.control_mode,
            sdc_controller=self.sdc_controller,
            non_sdc_controller=self.non_sdc_controller,
            non_vehicle_controller=self.non_vehicle_controller,
            init_steps=self.init_steps,
            goal_behavior=self.goal_behavior,
            goal_target_distance=self.goal_target_distance,
            max_controlled_agents=self.max_controlled_agents,
        )
        self._commit_played_maps(map_ids)

        self.num_agents = agent_offsets[-1]
        self.agent_offsets = agent_offsets
        self.map_ids = map_ids
        self.num_envs = num_envs
        super().__init__(buf=buf)
        self.env_ids = []
        self.original_slots = []
        for i in range(num_envs):
            cur = agent_offsets[i]
            nxt = agent_offsets[i + 1]
            self.original_slots.append([])
            env_id = binding.env_init(
                self.observations[cur:nxt],
                self.actions[cur:nxt],
                self.rewards[cur:nxt],
                self.terminals[cur:nxt],
                self.truncations[cur:nxt],
                seed,
                action_type=self._action_type_flag,
                human_agent_idx=human_agent_idx,
                reward_vehicle_collision=reward_vehicle_collision,
                reward_offroad_collision=reward_offroad_collision,
                reward_goal=reward_goal,
                reward_goal_progress=self._c_reward_goal_progress,
                obs_partner_noise_pos=self.obs_partner_noise_pos,
                obs_partner_noise_speed=self.obs_partner_noise_speed,
                goal_radius=goal_radius,
                goal_speed=goal_speed,
                goal_behavior=self.goal_behavior,
                goal_target_distance=self.goal_target_distance,
                collision_behavior=self.collision_behavior,
                offroad_behavior=self.offroad_behavior,
                dt=dt,
                episode_length=(int(episode_length) if episode_length is not None else None),
                termination_mode=(int(self.termination_mode) if self.termination_mode is not None else 0),
                map_id=map_ids[i],
                max_agents=nxt - cur,
                early_steps=self.early_steps,
                reward_route_progress=self.reward_route_progress,
                original_slots=self.original_slots[-1],
                excluded_masks=self._excluded_masks, check_reachability=bool(os.getenv("DRIVE_EXCLUSIONS")),
                failed_slots=(self._hard_slots_by_map or {}).get(int(map_ids[i]), set()),
                ini_file=self.ini_file_path,
                init_steps=init_steps,
                init_mode=self.init_mode,
                control_mode=self.control_mode,
                sdc_controller=self.sdc_controller,
                non_sdc_controller=self.non_sdc_controller,
                non_vehicle_controller=self.non_vehicle_controller,
                map_dir=map_dir,
                max_controlled_agents=self.max_controlled_agents,
                render_mode=render_mode,
                lambda_value=lambda_value,
                fix_lambdas=self.fix_lambdas,
                fix_reward=self.fix_rewards,
                async_resets=self.async_resets,
                dynamics_model=self._dynamics_model_flag,
                her_ego_xy=self.her_ego_xy[cur:nxt],
                her_ego_heading=self.her_ego_heading[cur:nxt],
                her_goal_xy=self.her_goal_xy[cur:nxt],
            )
            self.env_ids.append(env_id)

        # Approximation to check if we should ever resample or not
        self.needs_resampling = self.num_maps > (self.num_agents / 2)
        self._resample_count = 0
        self.seed = seed

        self.c_envs = binding.vectorize(*self.env_ids)

        # Per-agent lambda value for conditioning
        self.lambda_obs_idx = binding.LAMBDA_CONDITIONING_IDX
        self.reward_veh_obs_idx = binding.REWARD_COLLISION_IDX
        self.reward_offroad_obs_idx = binding.REWARD_OFFROAD_COLLISION_IDX
        self.reward_goal_obs_idx = binding.REWARD_GOAL_IDX

        # Per-agent lambda value for conditioning
        self.lambda_obs_idx = binding.LAMBDA_CONDITIONING_IDX
        self.reward_veh_obs_idx = binding.REWARD_COLLISION_IDX
        self.reward_offroad_obs_idx = binding.REWARD_OFFROAD_COLLISION_IDX
        self.reward_goal_obs_idx = binding.REWARD_GOAL_IDX
        self._refresh_hard_agent_mask()

    def _refresh_hard_agent_mask(self):
        """Mark agents that match fail_cars.npz (map pool id, controlled slot)."""
        hard = getattr(self, "hard_agents", None)
        if hard is None:
            return
        keys = getattr(self, "drive_keys", None)
        if keys is not None:
            keys.fill(0)
            for i, mid in enumerate(self.map_ids):
                tracked = (self._hard_slots_by_map or {}).get(int(mid), ())
                start, end = self.agent_offsets[i:i+2]
                keys[start:end] = [
                    (1 + (int(mid) << 32) + int(slot)) * (-1 if slot in tracked else 1)
                    for slot in self.original_slots[i]
                ]
        hard[:] = 0
        if self._prepared or os.getenv("DRIVE_METRICS_ONLY") == "1":
            return
        slots_by_map = self._hard_slots_by_map
        if not slots_by_map:
            return
        for env_idx, map_id in enumerate(self.map_ids):
            hard_slots = slots_by_map.get(int(map_id))
            if not hard_slots:
                continue
            start = int(self.agent_offsets[env_idx])
            end = int(self.agent_offsets[env_idx + 1])
            slots = self.original_slots[env_idx]
            if len(slots) != end - start:
                raise RuntimeError("Drive slot count mismatch. Rebuild the native binding.")
            hard[start:end] = [slot in hard_slots for slot in slots]

    def reset(self, seed=0):
        binding.vec_reset(self.c_envs, seed)
        self.tick = 0
        self.truncations[:] = 0
        return self.observations, []

    def _load_controllable_counts(self, map_dir, num_maps):
        if self.level_sampler is None:
            return None
        path = os.path.join(map_dir, "controllable_counts.npy")
        counts = np.load(path)
        return np.asarray(counts[:num_maps], dtype=np.int32)

    def _build_map_id_queue(self, batch_size):
        if self._explicit_map_id_queue is not None:
            return self._explicit_map_id_queue
        if self.mix_rate:
            size = batch_size * 2 + 128
            queue = self.mix_rng.integers(0, self.num_maps, size, dtype=np.int32)
            use = self.mix_rng.random(size) < self.mix_rate
            queue[use] = self.mix_rng.choice(self.mix_ids, use.sum())
            return queue
        if self.level_sampler is None:
            return None
        return self.level_sampler.sample_queue(self.controllable_counts, batch_size)

    def _commit_played_maps(self, map_ids):
        if self.level_sampler is None or self._explicit_map_id_queue is not None:
            return
        self.level_sampler.commit_played_maps(map_ids)

    def recv_train_progress(self):
        """Read the trainer epoch from the shared step buffer."""
        slot = self._train_progress
        if slot is None or self.level_sampler is None:
            return
        total = int(slot[1])
        self.level_sampler.set_progress(int(slot[0]), total if total > 0 else 1)

    def _report_map_scores_to_sampler(self):
        if self.level_sampler is None:
            self._track_car_outcomes()
            return {}
        self.recv_train_progress()
        logs = self.get_env_logs()
        map_ids = []
        scores = []
        learn_ready = self._plr_successes is not None and len(self._plr_successes) > 0
        racgen_ready = (
            self.map_score == "racgen"
            and self._plr_rewards is not None
            and len(self._plr_rewards) > 0
        )
        rollout_ready = (
            not racgen_ready
            and self._plr_rewards is not None
            and self._plr_values is not None
            and len(self._plr_rewards) > 0
        )
        if learn_ready:
            successes = np.stack(self._plr_successes)
            dones = np.stack(self._plr_dones)
            unsafe = None if self._plr_unsafe is None else np.stack(self._plr_unsafe)
        elif racgen_ready:
            rewards = np.stack(self._plr_rewards)
            dones = np.stack(self._plr_dones)
        elif rollout_ready:
            rewards = np.stack(self._plr_rewards)
            values = np.stack(self._plr_values)
            dones = np.stack(self._plr_dones)
        copies = {}
        plain_returns = {}
        for env_idx, log in enumerate(logs):
            if not log and not rollout_ready and not learn_ready and not racgen_ready:
                continue
            map_id = int(self.map_ids[env_idx])
            if learn_ready or rollout_ready or racgen_ready:
                sl = slice(int(self.agent_offsets[env_idx]), int(self.agent_offsets[env_idx + 1]))
                if sl.start == sl.stop:
                    continue
                copies.setdefault(map_id, []).append(sl)
            elif log:
                plain_returns.setdefault(map_id, []).append(float(log["episode_return"]))
        # Copies of one map are pooled per vehicle, then reduced once.
        for map_id, slices in copies.items():
            if learn_ready and self.map_score == "localized_coll":
                if self.fail_tracker is None:
                    continue
                repeats = [
                    {
                        "successes": successes[:, sl],
                        "dones": dones[:, sl],
                        "unsafe": None if unsafe is None else unsafe[:, sl],
                    }
                    for sl in slices
                ]
                self.fail_tracker.update_repeats(map_id, repeats)
                score = localized_collision_score(
                    self.fail_tracker.fail_ema[map_id],
                    self.fail_tracker.coll_ema[map_id],
                    self.fail_tracker.outcome_n[map_id],
                )
                self.level_sampler.update(map_id, score)
                score = float(self.level_sampler.scores[map_id])
            elif racgen_ready:
                repeats = [(rewards[:, sl], dones[:, sl]) for sl in slices]
                score = self.level_sampler.score_repeats(map_id, self.map_score, repeats)
                if self.fail_tracker is not None:
                    self.fail_tracker.update_repeats(
                        map_id,
                        [{"rewards": item[0], "dones": item[1]} for item in repeats],
                    )
            elif learn_ready:
                repeats = [
                    (
                        successes[:, sl],
                        dones[:, sl],
                        None if unsafe is None else unsafe[:, sl],
                    )
                    for sl in slices
                ]
                score = self.level_sampler.score_repeats(map_id, self.map_score, repeats)
                if self.fail_tracker is not None:
                    self.fail_tracker.update_repeats(
                        map_id,
                        [
                            {"successes": item[0], "dones": item[1], "unsafe": item[2]}
                            for item in repeats
                        ],
                    )
            else:
                repeats = [
                    (rewards[:, sl], values[:, sl], dones[:, sl]) for sl in slices
                ]
                score = self.level_sampler.score_repeats(map_id, self.map_score, repeats)
                if self.fail_tracker is not None:
                    self.fail_tracker.update_repeats(
                        map_id,
                        [
                            {"rewards": item[0], "dones": item[2]}
                            for item in repeats
                        ],
                    )
            map_ids.append(map_id)
            scores.append(score)
        for map_id, values_for_map in plain_returns.items():
            self.level_sampler.update(map_id, float(np.mean(values_for_map)))
            map_ids.append(map_id)
            scores.append(float(self.level_sampler.scores[map_id]))
        if self._plr_rewards is not None:
            self._plr_rewards.clear()
        if self._plr_values is not None:
            self._plr_values.clear()
        if self._plr_dones is not None:
            self._plr_dones.clear()
        if self._plr_successes is not None:
            self._plr_successes.clear()
        if self._plr_unsafe is not None:
            self._plr_unsafe.clear()
        return {"map_ids": map_ids, "scores": scores}

    def note_values(self, values):
        if self._plr_rewards is None:
            return
        self._pending_values = np.asarray(values, dtype=np.float32).reshape(-1)

    def _track_car_outcomes(self):
        """Blend per-car fail, collision, and hit counts. Sampling stays uniform."""
        if not self.track_car_outcomes or self.fail_tracker is None:
            return
        if self._plr_rewards is None or len(self._plr_rewards) == 0:
            return
        rewards = np.stack(self._plr_rewards)
        dones = np.stack(self._plr_dones)
        copies = {}
        for env_idx, map_id in enumerate(self.map_ids):
            sl = slice(int(self.agent_offsets[env_idx]), int(self.agent_offsets[env_idx + 1]))
            if sl.start == sl.stop:
                continue
            copies.setdefault(int(map_id), []).append(sl)
        for map_id, slices in copies.items():
            self.fail_tracker.update_repeats(
                map_id,
                [{"rewards": rewards[:, sl], "dones": dones[:, sl]} for sl in slices],
            )
        self._plr_rewards.clear()
        self._plr_dones.clear()

    def _record_plr_step(self):
        if self.level_sampler is None:
            if self.track_car_outcomes and self._plr_rewards is not None:
                dones = np.logical_or(self.terminals, self.truncations)
                self._plr_rewards.append(np.asarray(self.rewards, dtype=np.float32).copy())
                self._plr_dones.append(dones.copy())
            return
        if self.map_score not in (
            "max_mc",
            "learnability",
            "learnability_hard",
            "localized_coll",
            "racgen",
        ):
            return
        dones = np.logical_or(self.terminals, self.truncations)
        if self.map_score == "racgen":
            self._plr_rewards.append(np.asarray(self.rewards, dtype=np.float32).copy())
            self._plr_dones.append(dones.copy())
            return
        if self.map_score in ("learnability", "learnability_hard", "localized_coll"):
            rewards = np.asarray(self.rewards)
            # Dense route deltas must not count as goal or collision events.
            threshold = abs(self.reward_route_progress)
            self._plr_successes.append((rewards > threshold).astype(np.float32).copy())
            self._plr_dones.append(dones.copy())
            self._plr_unsafe.append((rewards < -threshold).astype(np.float32).copy())
            return
        if self._plr_value_buf is not None:
            values = np.asarray(self._plr_value_buf, dtype=np.float32).reshape(-1)
        elif self._pending_values is not None:
            values = self._pending_values
            self._pending_values = None
        else:
            return
        if values.shape[0] != self.rewards.shape[0] or not np.isfinite(values).all():
            return
        self._plr_rewards.append(np.asarray(self.rewards, dtype=np.float32).copy())
        self._plr_values.append(values.copy())
        self._plr_dones.append(dones.copy())

    def resample_maps(self):
        """Resample environment maps."""
        if self.eval_map_log_path:
            self._dump_map_logs()
        self._report_map_scores_to_sampler()
        self.tick = 0
        binding.vec_close(self.c_envs)
        resample_seed = self.seed + self._resample_count
        map_id_queue = self._build_map_id_queue(self.num_agents)
        agent_offsets, map_ids, num_envs = binding.shared(
            seed=resample_seed,
            map_id_queue=map_id_queue,
            excluded_masks=self._excluded_masks, check_reachability=bool(os.getenv("DRIVE_EXCLUSIONS")),
            early_steps=self.early_steps,
            num_agents=self.num_agents,
            num_maps=self.num_maps,
            init_mode=self.init_mode,
            control_mode=self.control_mode,
            sdc_controller=self.sdc_controller,
            non_sdc_controller=self.non_sdc_controller,
            non_vehicle_controller=self.non_vehicle_controller,
            init_steps=self.init_steps,
            goal_behavior=self.goal_behavior,
            goal_target_distance=self.goal_target_distance,
            goal_speed=self.goal_speed,
            map_dir=self.map_dir,
            max_controlled_agents=self.max_controlled_agents,
        )
        self._commit_played_maps(map_ids)
        self.agent_offsets = agent_offsets
        self.map_ids = map_ids
        self.num_envs = num_envs
        self.env_ids = []
        self.original_slots = []
        for i in range(num_envs):
            cur = agent_offsets[i]
            nxt = agent_offsets[i + 1]
            self.original_slots.append([])
            env_id = binding.env_init(
                self.observations[cur:nxt],
                self.actions[cur:nxt],
                self.rewards[cur:nxt],
                self.terminals[cur:nxt],
                self.truncations[cur:nxt],
                resample_seed,
                action_type=self._action_type_flag,
                human_agent_idx=self.human_agent_idx,
                reward_vehicle_collision=self.reward_vehicle_collision,
                reward_offroad_collision=self.reward_offroad_collision,
                reward_goal=self.reward_goal,
                reward_goal_progress=self._c_reward_goal_progress,
                goal_radius=self.goal_radius,
                goal_behavior=self.goal_behavior,
                goal_target_distance=self.goal_target_distance,
                goal_speed=self.goal_speed,
                collision_behavior=self.collision_behavior,
                offroad_behavior=self.offroad_behavior,
                dt=self.dt,
                episode_length=(int(self.episode_length) if self.episode_length is not None else None),
                map_id=map_ids[i],
                max_agents=nxt - cur,
                early_steps=self.early_steps,
                reward_route_progress=self.reward_route_progress,
                original_slots=self.original_slots[-1],
                excluded_masks=self._excluded_masks, check_reachability=bool(os.getenv("DRIVE_EXCLUSIONS")),
                failed_slots=(self._hard_slots_by_map or {}).get(int(map_ids[i]), set()),
                ini_file=self.ini_file_path,
                init_steps=self.init_steps,
                init_mode=self.init_mode,
                control_mode=self.control_mode,
                sdc_controller=self.sdc_controller,
                non_sdc_controller=self.non_sdc_controller,
                non_vehicle_controller=self.non_vehicle_controller,
                map_dir=self.map_dir,
                termination_mode=(int(self.termination_mode) if self.termination_mode is not None else 0),
                max_controlled_agents=self.max_controlled_agents,
                render_mode=self.render_mode,
                lambda_value=self.lambda_value,
                fix_rewards=int(self.fix_rewards),
                fix_lambdas=int(self.fix_lambdas),
                dynamics_model=self._dynamics_model_flag,
                obs_partner_noise_pos=self.obs_partner_noise_pos,
                obs_partner_noise_speed=self.obs_partner_noise_speed,
                async_resets=int(self.async_resets),
                her_ego_xy=self.her_ego_xy[cur:nxt],
                her_ego_heading=self.her_ego_heading[cur:nxt],
                her_goal_xy=self.her_goal_xy[cur:nxt],
            )
            self.env_ids.append(env_id)
        self.c_envs = binding.vectorize(*self.env_ids)
        self._resample_count += 1
        self._refresh_hard_agent_mask()
        self._prev_goal_dist = None

        binding.vec_reset(self.c_envs, resample_seed)
        self.truncations[:] = 1
        self.terminals[:] = 1

    def _maybe_add_hard_goal_progress(self):
        """Dense goal-progress for fail_cars slots only (C progress disabled)."""
        if not self.reward_goal_progress_hard_only:
            return
        coef = self._goal_progress_coef
        if coef == 0.0:
            return
        hard = getattr(self, "hard_agents", None)
        if hard is None or self._hard_slots_by_map is None:
            return
        ego = np.asarray(self.her_ego_xy, dtype=np.float64).reshape(-1, 2)
        goal = np.asarray(self.her_goal_xy, dtype=np.float64).reshape(-1, 2)
        dist = np.sqrt(np.sum((ego - goal) ** 2, axis=1)).astype(np.float32)
        n = dist.shape[0]
        if self._prev_goal_dist is None or self._prev_goal_dist.shape[0] != n:
            self._prev_goal_dist = dist.copy()
            return
        prev = self._prev_goal_dist
        valid = np.isfinite(prev)
        delta = prev - dist
        lim = abs(coef) * 5.0
        r = np.clip(delta * coef, -lim, lim).astype(np.float32)
        mask = (np.asarray(hard).ravel() > 0.5) & valid
        if self.reward_goal_progress_gate_collision:
            # obs[9] = vehicle collision_state this step (drive.h)
            obs = np.asarray(self.observations)
            ego = obs.reshape(n, -1)[:, 9]
            mask = mask & (ego < 0.5)
        if mask.any():
            self.rewards.ravel()[mask] += r[mask]
        done = (np.asarray(self.terminals).ravel() > 0.5) | (
            np.asarray(self.truncations).ravel() > 0.5
        )
        self._prev_goal_dist = dist
        if done.any():
            self._prev_goal_dist = self._prev_goal_dist.copy()
            self._prev_goal_dist[done] = np.nan

    def step(self, actions, per_env_logs=False):
        self.terminals[:] = 0
        self.truncations[:] = 0
        self.actions[:] = actions
        binding.vec_step(self.c_envs)
        self._maybe_add_hard_goal_progress()
        self._record_plr_step()

        self.tick += 1
        info = []
        if self.eval_map_log_path and self.tick % self.report_interval == 0:
            self._dump_map_logs()
        elif self.tick % self.report_interval == 0:
            if per_env_logs:  # Get the stats for every separate env
                logs = self.get_env_logs()
                if any(logs):
                    info = logs
            else:  # Default: Aggregate across vectorized envs
                log = binding.vec_log(self.c_envs, self.num_agents)
                if log:
                    info.append(log)

        if self.needs_resampling:
            if self.tick > 0 and self.resample_frequency > 0 and self.tick % self.resample_frequency == 0:
                # Resample batch of scenes used for training
                self.resample_maps()
                snapshot = self._plr_worker_snapshot()
                if snapshot is not None:
                    info.append(snapshot)

        return (self.observations, self.rewards, self.terminals, self.truncations, info)

    def _plr_worker_snapshot(self):
        """Full sampler state for the trainer to merge across Multiprocessing workers."""
        sampler = getattr(self, "level_sampler", None)
        tracker = getattr(self, "fail_tracker", None)
        if sampler is None:
            if not getattr(self, "track_car_outcomes", False) or tracker is None:
                return None
            if not np.any(tracker.outcome_n > 0):
                return None
            visits = tracker.outcome_n.sum(axis=1).astype(np.int64)
            return {
                "_plr_worker": int(os.getpid()),
                "_plr_scores": np.zeros(self.num_maps, dtype=np.float64),
                "_plr_seen": visits > 0,
                "_plr_visits": visits,
                "_plr_fail_ema": np.asarray(tracker.fail_ema, dtype=np.float32).copy(),
                "_plr_coll_ema": np.asarray(tracker.coll_ema, dtype=np.float32).copy(),
                "_plr_hit_ema": np.asarray(tracker.hit_ema, dtype=np.float32).copy(),
                "_plr_outcome_n": np.asarray(tracker.outcome_n, dtype=np.float32).copy(),
            }
        if not sampler.seen.any():
            return None
        snapshot = {
            "_plr_worker": int(os.getpid()),
            "_plr_scores": np.asarray(sampler.scores, dtype=np.float64).copy(),
            "_plr_seen": np.asarray(sampler.seen, dtype=bool).copy(),
            "_plr_temperature": float(sampler.temperature),
            "_plr_staleness_coef": float(sampler.staleness_coef),
            "_plr_score_aggregate": str(sampler.score_aggregate),
            "_plr_score_transform": str(sampler.score_transform),
            "_plr_invert_scores": bool(sampler.invert_scores),
            "_plr_visits": np.asarray(sampler.visits, dtype=np.int64).copy(),
            "_plr_sample_weights": np.asarray(sampler.sample_weights(), dtype=np.float64).copy(),
        }
        tracker = getattr(self, "fail_tracker", None)
        if tracker is not None:
            snapshot["_plr_fail_ema"] = np.asarray(tracker.fail_ema, dtype=np.float32).copy()
            snapshot["_plr_coll_ema"] = np.asarray(tracker.coll_ema, dtype=np.float32).copy()
            snapshot["_plr_hit_ema"] = np.asarray(tracker.hit_ema, dtype=np.float32).copy()
            snapshot["_plr_outcome_n"] = np.asarray(tracker.outcome_n, dtype=np.float32).copy()
        return snapshot

    def get_global_agent_state(self):
        """Get current global state of all active agents.

        Returns:
            dict with keys 'x', 'y', 'z', 'heading', 'id', 'length', 'width' containing numpy arrays
            of shape (num_active_agents,)
        """
        num_agents = self.num_agents

        states = {
            "x": np.zeros(num_agents, dtype=np.float32),
            "y": np.zeros(num_agents, dtype=np.float32),
            "z": np.zeros(num_agents, dtype=np.float32),
            "heading": np.zeros(num_agents, dtype=np.float32),
            "id": np.zeros(num_agents, dtype=np.int32),
            "length": np.zeros(num_agents, dtype=np.float32),
            "width": np.zeros(num_agents, dtype=np.float32),
        }

        binding.vec_get_global_agent_state(
            self.c_envs,
            states["x"],
            states["y"],
            states["z"],
            states["heading"],
            states["id"],
            states["length"],
            states["width"],
        )

        return states

    def get_ground_truth_trajectories(self):
        """Get ground truth trajectories for all active agents.

        Returns:
            dict with keys 'x', 'y', 'z', 'heading', 'valid', 'id', 'scenario_id' containing numpy arrays.
        """
        num_agents = self.num_agents

        trajectories = {
            "x": np.zeros((num_agents, self.episode_length - self.init_steps), dtype=np.float32),
            "y": np.zeros((num_agents, self.episode_length - self.init_steps), dtype=np.float32),
            "z": np.zeros((num_agents, self.episode_length - self.init_steps), dtype=np.float32),
            "heading": np.zeros((num_agents, self.episode_length - self.init_steps), dtype=np.float32),
            "valid": np.zeros((num_agents, self.episode_length - self.init_steps), dtype=np.int32),
            "id": np.zeros(num_agents, dtype=np.int32),
            "is_vehicle": np.zeros(num_agents, dtype=bool),
            "is_track_to_predict": np.zeros(num_agents, dtype=bool),
            "scenario_id": np.zeros(num_agents, dtype="S16"),
        }

        binding.vec_get_global_ground_truth_trajectories(
            self.c_envs,
            trajectories["x"],
            trajectories["y"],
            trajectories["z"],
            trajectories["heading"],
            trajectories["valid"],
            trajectories["id"],
            trajectories["is_vehicle"],
            trajectories["is_track_to_predict"],
            trajectories["scenario_id"],
        )

        for key in trajectories:
            trajectories[key] = trajectories[key][:, None]

        trajectories["scenario_id"] = trajectories["scenario_id"].astype(str)

        return trajectories

    def _hash_pair(self, obs, act):
        return hash((obs.round(3).tobytes(), act.round(2).tobytes()))

    def _init_regularization_strategy(self, device="cuda"):
        bc_anchor = None
        data = {}

        if self.reg_mode == RegMode.KL_ANCHOR:
            from examples.train_bc_policy import load_bc_policy

            if self.dynamics_model == "delta_local":
                output_sizes = [binding.NUM_DX_BINS, binding.NUM_DY_BINS, binding.NUM_YAW_BINS]
            else:
                output_sizes = [self.joint_action_space_size]

            if self.anchor_cpt_path is None:
                self.anchor_cpt_path = f"models/bc_{self.dynamics_model}_{self.num_maps}.pt"

            bc_anchor, metrics = load_bc_policy(
                checkpoint_path=self.anchor_cpt_path,
                obs_dim=self.num_obs,
                input_size=128,
                max_partner_objects=self.max_partner_objects,
                partner_features=self.partner_features,
                max_road_objects=self.max_road_objects,
                road_features=self.road_features,
                ego_dim=self.ego_features,
                hidden_size=512,
                output_sizes=output_sizes,
                device=device,
            )

            # Open-loop checkpoint metrics
            if metrics:
                data.update({"anchor/" + k: v for k, v in metrics.items()})

        elif self.reg_mode == RegMode.LOG_PROB_DIRECT:
            total_samples, unique_samples = self._prepare_human_data()
            data["data/total_human_samples"] = total_samples
            data["data/unique_human_samples"] = unique_samples
            data["data/perc_unique_human_samples"] = (unique_samples / total_samples) * 100
            print(f"Prepared {total_samples} human demonstrations ({unique_samples} unique)")

        return bc_anchor, data

    def _prepare_human_data(self, max_samples=16_384):
        """Prepare human demonstrations."""
        trajectory_length = 91

        if self.dynamics_model == "delta_local":
            discrete_action_dim = 3
        else:  # Classic dynamics model
            discrete_action_dim = 1

        expert_actions_discrete = np.full(
            (trajectory_length, self.num_agents, discrete_action_dim), -1.0, dtype=np.float32
        )
        expert_observations_full = np.full((trajectory_length, self.num_agents, self.num_obs), -1.0, dtype=np.float32)

        binding.vec_collect_expert_data(self.c_envs, expert_actions_discrete, expert_observations_full)

        if np.all(expert_actions_discrete == -1):
            raise ValueError("No valid human demonstrations could be collected. Please check the data format.")

        if self.dynamics_model == "delta_local":
            # Any dimension being -1 means the timestep is invalid
            invalid_action_mask = expert_actions_discrete[:, :, 0] == -1.0
        else:
            invalid_action_mask = (expert_actions_discrete == -1.0).squeeze(-1)

        self.expert_actions_discrete = torch.Tensor(expert_actions_discrete[~invalid_action_mask])
        self.expert_observations_full = torch.Tensor(expert_observations_full[~invalid_action_mask])

        # Count unique number of (observation, action) pairs. This gives
        # an idea of the diversity and coverage of the human demonstrations.
        obs_np = self.expert_observations_full.numpy()
        act_np = self.expert_actions_discrete.numpy()
        self.total_unique_samples = len({self._hash_pair(obs_np[i], act_np[i]) for i in range(len(obs_np))})
        self.total_num_samples = self.expert_actions_discrete.shape[0]
        print("trajectory_length:", trajectory_length)
        print("num_agents:", self.num_agents)
        print("num_obs:", self.num_obs)
        print("ego_features:", self.ego_features)
        print("expected buffer floats:", trajectory_length * self.num_agents * self.num_obs)
        print("expert_obs shape:", expert_observations_full.shape, "nbytes:", expert_observations_full.nbytes)

        return self.total_num_samples, self.total_unique_samples

    def sample_human_demonstrations(self, batch_size=512):
        # get random indices between min and max
        rand_idx = torch.randint(0, self.total_num_samples - 1, (batch_size,))
        return (
            self.expert_actions_discrete[rand_idx],
            self.expert_observations_full[rand_idx],
        )

    def get_road_edge_polylines(self):
        """Get road edge polylines for all scenarios.

        Returns:
            dict with keys 'x', 'y', 'lengths', 'scenario_id' containing numpy arrays.
            x, y are flattened point coordinates; lengths indicates points per polyline.
        """
        num_polylines, total_points = binding.vec_get_road_edge_counts(self.c_envs)

        polylines = {
            "x": np.zeros(total_points, dtype=np.float32),
            "y": np.zeros(total_points, dtype=np.float32),
            "lengths": np.zeros(num_polylines, dtype=np.int32),
            "scenario_id": np.zeros(num_polylines, dtype="S16"),
        }

        binding.vec_get_road_edge_polylines(
            self.c_envs,
            polylines["x"],
            polylines["y"],
            polylines["lengths"],
            polylines["scenario_id"],
        )

        polylines["scenario_id"] = polylines["scenario_id"].astype(str)

        return polylines

    def stop_recorder(self, env_idx: int = 0):
        """Stop the ffmpeg recorder for the given env (flush video, no new recorder)."""
        binding.vec_stop_recorder(self.c_envs, env_idx)

    def render(self, view_mode: RenderView = RenderView.FULL_SIM_STATE, draw_traces: bool = True, env_idx: int = 0):
        binding.vec_render(self.c_envs, int(view_mode), draw_traces, env_idx)

    def close(self):
        binding.vec_close(self.c_envs)

    def env_log(self, env_idx):
        """Get log statistics for a single environment."""
        num_agents = self.agent_offsets[env_idx + 1] - self.agent_offsets[env_idx]
        return binding.env_log(self.env_ids[env_idx], num_agents)

    def _dump_map_logs(self):
        """Eval only: append each env's (= one map's) log with its map_id to a JSONL file.

        One file per worker process (<base>.<pid>.jsonl), append-only, so 16 workers never
        overwrite each other. Reading a log clears it in C (env_log), so every read is saved.
        """
        import json
        import time

        rows = []
        for i, log in enumerate(self.get_env_logs()):
            if not log:
                continue
            row = {k: float(v) for k, v in log.items()}
            row["map_id"] = int(self.map_ids[i])
            rows.append(row)
        if not rows:
            return
        base = self.eval_map_log_path
        if base.endswith(".jsonl"):
            base = base[:-6]
        out = f"{base}.{os.getpid()}.jsonl"
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        now = time.time()
        with open(out, "a", encoding="utf-8") as f:
            for row in rows:
                row["_time"] = now
                f.write(json.dumps(row) + "\n")

    def get_env_logs(self):
        """Get log statistics for all environments (unaggregated)."""
        return [self.env_log(i) for i in range(self.num_envs)]

    @property
    def scenario_ids(self) -> list[str]:
        """Return scenario ID string for each env, stripping null padding."""
        return [s.rstrip("\x00") for s in binding.vec_get_scenario_ids(self.c_envs)]


def infer_human_actions(obj, trajectory_length=DEFAULT_TRAJECTORY_LENGTH):
    """Infer expert actions using inverse bicycle model and delta-local displacements.

    Returns:
        (expert_acceleration, expert_steering,
         expert_delta_x, expert_delta_y, expert_delta_yaw)
        Each is a list of length trajectory_length (default 91).
        -1.0 is the placeholder for invalid timesteps (accel/steering).
        0.0 is used for invalid delta timesteps.
    """

    expert_acceleration = []
    expert_steering = []
    expert_delta_x = []
    expert_delta_y = []
    expert_delta_yaw = []

    positions = obj.get("position", [])
    velocities = obj.get("velocity", [])
    headings = obj.get("heading", [])
    valids = obj.get("valid", [])

    if len(positions) < 2 or len(velocities) < 2 or len(headings) < 2:
        return (
            [-1.0] * trajectory_length,
            [-1.0] * trajectory_length,
            [0.0] * trajectory_length,
            [0.0] * trajectory_length,
            [0.0] * trajectory_length,
        )

    dt = 0.1
    vehicle_length = obj.get("length", 4.5)
    wheelbase = 1.0 * vehicle_length

    for t in range(trajectory_length):
        # Check validity for both current and next timestep
        valid_pair = (
            t < len(positions)
            and t < len(velocities)
            and t < len(headings)
            and t < len(valids)
            and valids[t]
            and t + 1 < len(positions)
            and t + 1 < len(velocities)
            and t + 1 < len(headings)
            and t + 1 < len(valids)
            and valids[t + 1]
        )

        if not valid_pair:
            expert_acceleration.append(-1.0)
            expert_steering.append(-1.0)
            expert_delta_x.append(0.0)
            expert_delta_y.append(0.0)
            expert_delta_yaw.append(0.0)
            continue

        # Current and next state
        pos_t = positions[t]
        pos_t1 = positions[t + 1]
        vel_t = velocities[t]
        vel_t1 = velocities[t + 1]
        heading_t = headings[t]
        heading_t1 = headings[t + 1]

        speed_t = math.sqrt(vel_t.get("x", 0.0) ** 2 + vel_t.get("y", 0.0) ** 2)
        speed_t1 = math.sqrt(vel_t1.get("x", 0.0) ** 2 + vel_t1.get("y", 0.0) ** 2)

        # Classic inverse bicycle model (accel + steering)
        acceleration = (speed_t1 - speed_t) / dt

        heading_diff = heading_t1 - heading_t
        while heading_diff > math.pi:
            heading_diff -= 2 * math.pi
        while heading_diff < -math.pi:
            heading_diff += 2 * math.pi

        yaw_rate = heading_diff / dt

        steering = 0.0
        if speed_t > 0.1:
            tan_steering = (yaw_rate * wheelbase) / speed_t
            tan_steering = max(-10.0, min(10.0, tan_steering))
            steering = math.atan(tan_steering)

        acceleration = max(-20.0, min(20.0, acceleration))
        steering = max(-4.0, min(4.0, steering))

        expert_acceleration.append(acceleration)
        expert_steering.append(steering)

        # Delta-local: (dx, dy, dyaw) in agent's local frame
        global_dx = pos_t1.get("x", 0.0) - pos_t.get("x", 0.0)
        global_dy = pos_t1.get("y", 0.0) - pos_t.get("y", 0.0)

        # Rotate global displacement into agent's local frame at time t
        cos_h = math.cos(heading_t)
        sin_h = math.sin(heading_t)
        local_dx = cos_h * global_dx + sin_h * global_dy
        local_dy = -sin_h * global_dx + cos_h * global_dy

        # Clip to bounds
        local_dx = max(-6.0, min(6.0, local_dx))
        local_dy = max(-6.0, min(6.0, local_dy))

        expert_delta_x.append(local_dx)
        expert_delta_y.append(local_dy)
        expert_delta_yaw.append(heading_diff)  # already wrapped above

    # Pad/truncate to exact trajectory_length
    for arr, pad_val in [
        (expert_acceleration, -1.0),
        (expert_steering, -1.0),
        (expert_delta_x, 0.0),
        (expert_delta_y, 0.0),
        (expert_delta_yaw, 0.0),
    ]:
        while len(arr) < trajectory_length:
            arr.append(pad_val)

    expert_acceleration = expert_acceleration[:trajectory_length]
    expert_steering = expert_steering[:trajectory_length]
    expert_delta_x = expert_delta_x[:trajectory_length]
    expert_delta_y = expert_delta_y[:trajectory_length]
    expert_delta_yaw = expert_delta_yaw[:trajectory_length]

    return expert_acceleration, expert_steering, expert_delta_x, expert_delta_y, expert_delta_yaw


def calculate_area(p1, p2, p3):
    # Calculate the area of the triangle using the determinant method
    return 0.5 * abs((p1["x"] - p3["x"]) * (p2["y"] - p1["y"]) - (p1["x"] - p2["x"]) * (p3["y"] - p1["y"]))


def dist(a, b):
    dx = a["x"] - b["x"]
    dy = a["y"] - b["y"]
    return dx * dx + dy * dy


def simplify_polyline(geometry, polyline_reduction_threshold, max_segment_length):
    """Simplify the given polyline using a method inspired by Visvalingham-Whyatt, optimized for Python."""
    num_points = len(geometry)
    if num_points < 3:
        return geometry  # Not enough points to simplify

    skip = [False] * num_points
    skip_changed = True

    while skip_changed:
        skip_changed = False
        k = 0
        while k < num_points - 1:
            k_1 = k + 1
            while k_1 < num_points - 1 and skip[k_1]:
                k_1 += 1
            if k_1 >= num_points - 1:
                break

            k_2 = k_1 + 1
            while k_2 < num_points and skip[k_2]:
                k_2 += 1
            if k_2 >= num_points:
                break

            point1 = geometry[k]
            point2 = geometry[k_1]
            point3 = geometry[k_2]
            area = calculate_area(point1, point2, point3)
            if area < polyline_reduction_threshold and dist(point1, point3) <= max_segment_length:
                skip[k_1] = True
                skip_changed = True
                k = k_2
            else:
                k = k_1

    return [geometry[i] for i in range(num_points) if not skip[i]]


def save_map_binary(map_data, output_file, unique_map_id, trajectory_length=DEFAULT_TRAJECTORY_LENGTH):
    """Saves map data in a binary format readable by C.

    trajectory_length: steps written per agent (padded or cut). The C side reads it from the file.
    """
    with open(output_file, "wb") as f:
        # Get metadata
        metadata = map_data.get("metadata", {})
        sdc_track_index = metadata.get("sdc_track_index", -1)  # -1 as default if not found
        tracks_to_predict = metadata.get("tracks_to_predict", [])

        # Write original scenario_id with fallback to placeholder
        scenario_id = map_data.get("scenario_id", f"map_{unique_map_id:03d}")
        f.write(struct.pack("16s", scenario_id.encode("utf-8")))

        # Write sdc_track_index
        f.write(struct.pack("i", sdc_track_index))

        # Write tracks_to_predict info (indices only)
        f.write(struct.pack("i", len(tracks_to_predict)))
        for track in tracks_to_predict:
            track_index = track.get("track_index", -1)
            f.write(struct.pack("i", track_index))

        # Count total entities
        num_objects = len(map_data.get("objects", []))
        num_roads = len(map_data.get("roads", []))
        # num_entities = num_objects + num_roads
        f.write(struct.pack("i", num_objects))
        f.write(struct.pack("i", num_roads))
        # f.write(struct.pack('i', num_entities))
        # Write objects
        for obj in map_data.get("objects", []):
            # Write unique map id
            f.write(struct.pack("i", unique_map_id))

            # Write base entity data
            obj_type = obj.get("type", 1)
            if obj_type == "vehicle":
                obj_type = 1
            elif obj_type == "pedestrian":
                obj_type = 2
            elif obj_type == "cyclist":
                obj_type = 3
            f.write(struct.pack("i", obj_type))  # type
            f.write(struct.pack("i", obj.get("id", 0)))  # id
            f.write(struct.pack("i", trajectory_length))  # array_size
            # Write position arrays
            positions = obj.get("position", [])
            for i in range(trajectory_length):
                pos = positions[i] if i < len(positions) else {"x": 0.0, "y": 0.0, "z": 0.0}
                f.write(struct.pack("f", float(pos.get("x", 0.0))))
            for i in range(trajectory_length):
                pos = positions[i] if i < len(positions) else {"x": 0.0, "y": 0.0, "z": 0.0}
                f.write(struct.pack("f", float(pos.get("y", 0.0))))
            for i in range(trajectory_length):
                pos = positions[i] if i < len(positions) else {"x": 0.0, "y": 0.0, "z": 0.0}
                f.write(struct.pack("f", float(pos.get("z", 0.0))))

            # Write velocity arrays
            velocities = obj.get("velocity", [])
            for arr, key in [(velocities, "x"), (velocities, "y"), (velocities, "z")]:
                for i in range(trajectory_length):
                    vel = arr[i] if i < len(arr) else {"x": 0.0, "y": 0.0, "z": 0.0}
                    f.write(struct.pack("f", float(vel.get(key, 0.0))))

            # Write heading and valid arrays
            headings = obj.get("heading", [])
            f.write(
                struct.pack(
                    f"{trajectory_length}f",
                    *[float(headings[i]) if i < len(headings) else 0.0 for i in range(trajectory_length)],
                )
            )

            valids = obj.get("valid", [])
            f.write(
                struct.pack(
                    f"{trajectory_length}i",
                    *[int(valids[i]) if i < len(valids) else 0 for i in range(trajectory_length)],
                )
            )

            # Infer and write human actions
            if obj_type in [1, 2, 3]:
                human_accel, human_steering, human_dx, human_dy, human_dyaw = infer_human_actions(obj, trajectory_length)
                f.write(struct.pack(f"{trajectory_length}f", *human_accel))
                f.write(struct.pack(f"{trajectory_length}f", *human_steering))
                f.write(struct.pack(f"{trajectory_length}f", *human_dx))
                f.write(struct.pack(f"{trajectory_length}f", *human_dy))
                f.write(struct.pack(f"{trajectory_length}f", *human_dyaw))
            else:
                # accel, steering, delta_x, delta_y, delta_yaw
                for _ in range(5):
                    f.write(struct.pack(f"{trajectory_length}f", *[0.0] * trajectory_length))

            # Write scalar fields
            f.write(struct.pack("f", float(obj.get("width", 0.0))))
            f.write(struct.pack("f", float(obj.get("length", 0.0))))
            f.write(struct.pack("f", float(obj.get("height", 0.0))))
            goal_pos = obj.get("goalPosition", {"x": 0, "y": 0, "z": 0})  # Get goalPosition object with default
            f.write(struct.pack("f", float(goal_pos.get("x", 0.0))))  # Get x value
            f.write(struct.pack("f", float(goal_pos.get("y", 0.0))))  # Get y value
            f.write(struct.pack("f", float(goal_pos.get("z", 0.0))))  # Get z value
            f.write(struct.pack("i", obj.get("mark_as_expert", 0)))

        # Write roads
        for idx, road in enumerate(map_data.get("roads", [])):
            f.write(struct.pack("i", unique_map_id))

            geometry = road.get("geometry", [])
            road_type = road.get("map_element_id", 0)
            road_type_word = road.get("type", 0)
            if road_type_word == "lane":
                road_type = 2
            elif road_type_word == "road_edge":
                road_type = 15
            # breakpoint()
            if len(geometry) > 10 and road_type <= 16:
                geometry = simplify_polyline(geometry, 0.1, 250)
            size = len(geometry)
            # breakpoint()
            if road_type >= 0 and road_type <= 3:
                road_type = 4
            elif road_type >= 5 and road_type <= 13:
                road_type = 5
            elif road_type >= 14 and road_type <= 16:
                road_type = 6
            elif road_type == 17:
                road_type = 7
            elif road_type == 18:
                road_type = 8
            elif road_type == 19:
                road_type = 9
            elif road_type == 20:
                road_type = 10
            # Write base entity data
            f.write(struct.pack("i", road_type))  # type
            f.write(struct.pack("i", road.get("id", 0)))  # id
            f.write(struct.pack("i", size))  # array_size

            # Write position arrays
            for coord in ["x", "y", "z"]:
                for point in geometry:
                    f.write(struct.pack("f", float(point.get(coord, 0.0))))

            # Write scalar fields
            f.write(struct.pack("f", float(road.get("width", 0.0))))
            f.write(struct.pack("f", float(road.get("length", 0.0))))
            f.write(struct.pack("f", float(road.get("height", 0.0))))
            goal_pos = road.get("goalPosition", {"x": 0, "y": 0, "z": 0})  # Get goalPosition object with default
            f.write(struct.pack("f", float(goal_pos.get("x", 0.0))))  # Get x value
            f.write(struct.pack("f", float(goal_pos.get("y", 0.0))))  # Get y value
            f.write(struct.pack("f", float(goal_pos.get("z", 0.0))))  # Get z value
            f.write(struct.pack("i", road.get("mark_as_expert", 0)))


def _collect_stats_single_map(args):
    i, map_path = args
    dx_vals, dy_vals, dyaw_vals = [], [], []
    try:
        with open(map_path, "r") as f:
            map_data = json.load(f)
        for obj in map_data.get("objects", []):
            _, _, dx, dy, dyaw = infer_human_actions(obj, trajectory_length)
            dx_vals.extend([v for v in dx if v != 0.0])
            dy_vals.extend([v for v in dy if v != 0.0])
            dyaw_vals.extend([v for v in dyaw if v != 0.0])
    except Exception as e:
        print(f"Error processing {map_path}: {e}")
    return dx_vals, dy_vals, dyaw_vals


def analyze_action_space(
    data_folder="data/processed/training",
    max_maps=1000,
    num_workers=None,
):
    from pathlib import Path

    if num_workers is None:
        num_workers = cpu_count()

    data_dir = Path(data_folder)
    json_files = sorted(data_dir.glob("*.json"))[:max_maps]
    tasks = [(i, map_path) for i, map_path in enumerate(json_files)]

    all_dx, all_dy, all_dyaw = [], [], []
    with Pool(num_workers) as pool:
        results = list(
            tqdm(pool.imap(_collect_stats_single_map, tasks), total=len(tasks), desc="Analyzing actions", unit="map")
        )
    for dx, dy, dyaw in results:
        all_dx.extend(dx)
        all_dy.extend(dy)
        all_dyaw.extend(dyaw)

    print(f"\nAnalyzed {len(all_dx):,} valid action timesteps across {len(json_files)} maps\n")

    configs = [
        ("dx", all_dx, (-3.0, 3.0), "DELTA_MAX_DX = 3.0"),
        ("dy", all_dy, (-0.1, 0.1), "DELTA_MAX_DY = 0.1"),
        ("dyaw", all_dyaw, (-math.pi / 6, math.pi / 6), "DELTA_MAX_DYAW = π/6"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Human Action Distributions", fontsize=14, fontweight="bold")

    for ax, (name, arr, bounds, bound_label) in zip(axes, configs):
        arr = np.array(arr)
        p1, p99 = np.percentile(arr, 1), np.percentile(arr, 99)

        ax.hist(arr, bins=200, color="steelblue", alpha=0.7, density=True)
        ax.axvline(bounds[0], color="red", linestyle="--", linewidth=1.5, label=f"bound: {bound_label}")
        ax.axvline(bounds[1], color="red", linestyle="--", linewidth=1.5)
        ax.axvline(p1, color="orange", linestyle=":", linewidth=1.2, label=f"p1={p1:.3f}")
        ax.axvline(p99, color="orange", linestyle=":", linewidth=1.2, label=f"p99={p99:.3f}")

        ax.set_title(name)
        ax.set_xlabel("value")
        ax.set_ylabel("density")
        ax.legend(fontsize=8)

        print(f"{name}: p1={p1:.4f}, p99={p99:.4f}, min={arr.min():.4f}, max={arr.max():.4f}, std={arr.std():.4f}")

    plt.tight_layout()
    plt.savefig("action_distributions.png", dpi=150, bbox_inches="tight")
    print("\nSaved action_distributions.png")

    print("\nOutlier analysis (before clipping):")
    for name, arr, bounds in [("dx", all_dx, 3.0), ("dy", all_dy, 0.1), ("dyaw", all_dyaw, math.pi / 6)]:
        arr = np.array(arr)
        n_total = len(arr)
        n_outliers = np.sum(np.abs(arr) > bounds)
        n_at_clip = np.sum(np.abs(arr) >= 6.0)  # old clipping artifacts
        print(
            f"  {name}: {n_outliers:,} / {n_total:,} outside ±{bounds} ({100 * n_outliers / n_total:.2f}%)"
            f" | {n_at_clip:,} at old ±6.0 clip boundary ({100 * n_at_clip / n_total:.3f}%)"
        )

    for name, arr, bounds in [("dyaw", all_dyaw, b) for b in [0.4, 0.5, 0.6]]:
        arr = np.array(arr)
        n_outliers = np.sum(np.abs(arr) > bounds)
        print(f"  dyaw outside ±{bounds}: {n_outliers:,} / {len(arr):,} ({100 * n_outliers / len(arr):.2f}%)")


def load_map(map_name, unique_map_id, binary_output=None, trajectory_length=DEFAULT_TRAJECTORY_LENGTH):
    """Loads a JSON map and optionally saves it as binary"""
    with open(map_name, "r") as f:
        map_data = json.load(f)

    if binary_output:
        save_map_binary(map_data, binary_output, unique_map_id, trajectory_length)


def _process_single_map(args):
    """Worker function to process a single map file"""
    i, map_path, binary_path, trajectory_length = args
    try:
        temp = binary_path.with_suffix(".bin.tmp")
        load_map(str(map_path), i, str(temp), trajectory_length)
        temp.replace(binary_path)
        return (i, map_path.name, True, None)
    except Exception as e:
        return (i, map_path.name, False, str(e))


def process_all_maps(
    data_folder="data/processed/training",
    max_maps=50_000,
    num_workers=None,
    output_dir=None,
    index_offset=0,
    trajectory_length=DEFAULT_TRAJECTORY_LENGTH,
    require_complete=False,
):
    """Process all maps and save them as binaries using multiprocessing

    Args:
        data_folder: Path to the folder containing JSON map files
        max_maps: Maximum number of maps to process
        num_workers: Number of parallel workers (defaults to cpu_count())
        output_dir: Destination for ``map_XXX.bin`` files. Defaults to
            ``resources/drive/binaries/{dataset_name}`` (basename of data_folder).
        index_offset: Added to the per-folder index so several folders can share
            one output directory. Names match the C loader's ``map_%03d.bin``
            (minimum 3 digits: ``map_000.bin``, ``map_1000.bin``).
        trajectory_length: Steps written per agent (default 91 = WOMD). Use e.g. 201 for
            full-length nuPlan scenes, and evaluate them with a matching number of sim steps.

    Returns:
        Number of JSON files considered (for chaining ``index_offset``).
    """
    from pathlib import Path

    if num_workers is None:
        num_workers = cpu_count()

    data_dir = Path(data_folder)
    dataset_name = data_dir.name

    if output_dir is None:
        binary_dir = Path(f"resources/drive/binaries/{dataset_name}")
    else:
        binary_dir = Path(output_dir)
    binary_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(data_dir.glob("*.json"))
    if not json_files:
        if require_complete:
            raise ValueError(f"No JSON files in {data_dir}")
        print(f"No JSON files in {data_dir}")
        return 0

    n = min(len(json_files), max_maps) if max_maps is not None else len(json_files)
    print(
        f"Processing {n}/{len(json_files)} maps from {data_dir} -> {binary_dir} "
        f"(offset={index_offset}, {num_workers} workers, trajectory_length={trajectory_length})"
    )

    tasks = []
    skipped = 0
    for i, map_path in enumerate(json_files[:max_maps]):
        binary_file = f"map_{i + int(index_offset):03d}.bin"
        binary_path = binary_dir / binary_file
        # Resume: keep non-empty bins already written (kill-safe).
        if binary_path.is_file() and binary_path.stat().st_size > 0:
            skipped += 1
            continue
        tasks.append((i, map_path, binary_path, trajectory_length))
    print(f"  skip existing={skipped}  remaining={len(tasks)}")
    if not tasks:
        print(f"Done {dataset_name}: nothing to do -> {binary_dir}")
        return n

    with Pool(num_workers) as pool:
        results = list(
            tqdm(pool.imap(_process_single_map, tasks), total=len(tasks), desc=f"{dataset_name}", unit="map")
        )

    successful = sum(1 for _, _, success, _ in results if success)
    failed = sum(1 for _, _, success, _ in results if not success)
    print(f"Done {dataset_name}: {successful} ok, {failed} failed -> {binary_dir}")

    if failed > 0:
        print(f"\nFailed {failed}/{len(results)} files:")
        for i, name, success, error in results:
            if not success:
                print(f"  {name}: {error}")
        if require_complete:
            raise RuntimeError("Incomplete conversion. Check the reported maps.")
    return n


def test_performance(timeout=10, atn_cache=12, num_agents=12):
    import time

    env = Drive(
        num_agents=num_agents,
        num_maps=1,
        control_mode="control_vehicles",
        init_mode="create_all_valid",
        map_dir="resources/drive/binaries/interactive_data_training_100",
        init_steps=0,
        episode_length=91,
        fix_lambdas=True,
        fix_rewards=False,
        lambda_value=0.0,
    )

    env.reset()

    tick = 0
    actions = np.stack(
        [np.random.randint(0, space.n + 1, (atn_cache, num_agents)) for space in env.single_action_space], axis=-1
    )

    start = time.time()
    while time.time() - start < timeout:
        atn = actions[tick % atn_cache]
        obs, rewards, terminals, truncated, info_list = env.step(atn)
        # print(obs[:, 0])
        # print(obs[:, 1])
        # print(obs[:, 2])
        # print(obs[:, 3])
        tick += 1
        # print(tick)

        if tick > 4:
            break

    print(f"SPS: {num_agents * tick / (time.time() - start)}")

    env.close()


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Convert WOMD/Carla JSON maps to Drive binaries")
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Parent folder whose subdirs (e.g. training/validation) each contain *.json",
    )
    parser.add_argument(
        "--data-folder",
        type=str,
        default=None,
        help="Single folder of *.json (legacy). Ignored if --data-root is set.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="resources/drive/binaries",
        help="Root for binaries; writes {output_root}/{subdir}/map_XXX.bin",
    )
    parser.add_argument("--max-maps", type=int, help="Default: all maps")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument(
        "--trajectory-length",
        type=int,
        default=DEFAULT_TRAJECTORY_LENGTH,
        help="Steps written per agent (default 91 = WOMD 9.1 s). E.g. 201 for full-length nuPlan scenes.",
    )
    parser.add_argument("--binary-dir", type=Path, help="Prepare existing Drive binaries")
    parser.add_argument("--clean-dir", type=Path, help="New output folder, defaults to a clean/ subfolder")
    parser.add_argument("--convert-only", action="store_true")
    parser.add_argument("--failed-csv", help="Metrics only: scenario_id,entity_id")
    parser.add_argument("--exclude-csv", help="Explicitly excluded scenario_id,entity_id pairs")
    parser.add_argument("--early-collision-end", type=int, default=5)
    parser.add_argument("--episode-length", type=int, default=110)
    parser.add_argument("--goal-radius", type=float, default=2.5)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--dynamics-model", choices=["delta_local", "classic", "jerk"], default="delta_local")
    cli = parser.parse_args()
    from pufferlib.ocean.drive.dataset_prepare import prepare

    if cli.max_maps is not None and cli.max_maps < 1:
        parser.error("--max-maps must be positive")
    if cli.binary_dir:
        if cli.data_root or cli.data_folder or cli.convert_only:
            parser.error("--binary-dir accepts existing maps only")
        prepare(cli.binary_dir, cli.clean_dir or cli.binary_dir / "clean", cli, cli.max_maps)
    else:
        folders = (sorted(p for p in Path(cli.data_root).iterdir() if p.is_dir())
                   if cli.data_root else [Path(cli.data_folder or "data/processed/training")])
        if not folders:
            parser.error("No input folders")
        for folder in folders:
            raw = Path(cli.output_root) / folder.name
            dest = (cli.clean_dir / folder.name if cli.data_root and cli.clean_dir else
                    cli.clean_dir or raw / "clean")
            if not cli.convert_only and any(raw.glob("map_*.bin")):
                parser.error(f"{raw} already has binaries. Use --binary-dir or a new --output-root")
            count = process_all_maps(str(folder), cli.max_maps, cli.num_workers,
                                     str(raw), require_complete=not cli.convert_only,
                                     trajectory_length=cli.trajectory_length)
            if not cli.convert_only:
                prepare(raw, dest, cli, count)
