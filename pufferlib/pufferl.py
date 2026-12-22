## puffer [train | eval | sweep] [env_name] [optional args] -- See https://puffer.ai for full detail0
# This is the same as python -m pufferlib.pufferl [train | eval | sweep] [env_name] [optional args]
# Distributed example: torchrun --standalone --nnodes=1 --nproc-per-node=6 -m pufferlib.pufferl train puffer_nmmo3

import contextlib
import warnings

warnings.filterwarnings("error", category=RuntimeWarning)

import os
import sys
import glob
import ast
import time
import random
import shutil
import argparse
import importlib
import configparser
from threading import Thread
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import psutil

import torch
import torch.distributed
from torch.distributed.elastic.multiprocessing.errors import record
import torch.utils.cpp_extension

import pufferlib
import pufferlib.sweep
import pufferlib.vector
import pufferlib.pytorch
import pufferlib.utils
import pufferlib.sil_js

from pufferlib.ocean.benchmark.evaluator import (
    Evaluator,
    append_sampling_track,
    collect_train_plr_state,
    save_plr_state,
    score_tail_map_ids,
)

try:
    from pufferlib import _C  # noqa: F401 - registers the advantage kernel
except ImportError:
    raise ImportError(
        "Failed to import C/CUDA advantage kernel. If you have non-default PyTorch, try installing with --no-build-isolation"
    )

import rich
import rich.traceback
from rich.table import Table
from rich.console import Console
from rich_argparse import RichHelpFormatter

rich.traceback.install(show_locals=False)

import signal  # Aggressively exit on ctrl+c

signal.signal(signal.SIGINT, lambda sig, frame: os._exit(0))

# Assume advantage kernel has been built if CUDA compiler is available
ADVANTAGE_CUDA = shutil.which("nvcc") is not None


class PuffeRL:
    def __init__(self, config, vecenv, policy, logger=None, full_args=None):
        self.full_args = full_args
        self.route_threshold = abs(float((full_args or {}).get("env", {}).get("reward_route_progress", 0.0)))
        # Backend perf optimization
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.deterministic = config["torch_deterministic"]
        torch.backends.cudnn.benchmark = True

        # Reproducibility
        seed = config["seed"]
        # random.seed(seed)
        # np.random.seed(seed)
        # torch.manual_seed(seed)

        # Vecenv info
        vecenv.async_reset(seed)
        obs_space = vecenv.single_observation_space
        atn_space = vecenv.single_action_space
        # The number of concurrent agents running in the vectorized environments
        total_agents = vecenv.num_agents
        self.total_agents = total_agents

        # Experience
        if config["batch_size"] == "auto" and config["rollout_horizon"] == "auto":
            raise pufferlib.APIUsageError("Must specify batch_size or rollout_horizon")
        elif config["batch_size"] == "auto":
            config["batch_size"] = total_agents * config["rollout_horizon"]
        elif config["rollout_horizon"] == "auto":
            config["rollout_horizon"] = config["batch_size"] // total_agents

        batch_size = config["batch_size"]
        rollout_horizon = config["rollout_horizon"]
        bptt_horizon = config["rollout_horizon"]  # LSTM backprop horizon
        config["bptt_horizon"] = bptt_horizon
        segments = batch_size // rollout_horizon  # Use rollout_horizon

        # Number of independent rollout sequences stored in the experience buffer
        self.segments = segments

        if total_agents > segments:
            raise pufferlib.APIUsageError(f"Total agents {total_agents} <= segments {segments}")

        device = config["device"]
        self.observations = torch.zeros(
            segments,
            rollout_horizon,
            *obs_space.shape,
            dtype=pufferlib.pytorch.numpy_to_torch_dtype_dict[obs_space.dtype],
            pin_memory=device == "cuda" and config["cpu_offload"],
            device="cpu" if config["cpu_offload"] else device,
        )
        self.actions = torch.zeros(
            segments,
            rollout_horizon,
            *atn_space.shape,
            device=device,
            dtype=pufferlib.pytorch.numpy_to_torch_dtype_dict[atn_space.dtype],
        )
        self.values = torch.zeros(segments, rollout_horizon, device=device)
        self.logprobs = torch.zeros(segments, rollout_horizon, device=device)
        self.rewards = torch.zeros(segments, rollout_horizon, device=device)
        self.terminals = torch.zeros(segments, rollout_horizon, device=device)
        self.truncations = torch.zeros(segments, rollout_horizon, device=device)
        self.ratio = torch.ones(segments, rollout_horizon, device=device)
        self.importance = torch.ones(segments, rollout_horizon, device=device)
        self.ep_lengths = torch.zeros(total_agents, device=device, dtype=torch.int32)
        self.ep_indices = torch.arange(total_agents, device=device, dtype=torch.int32)
        self.free_idx = total_agents
        # Post-terminal masking for multi-agent envs
        # Tracks which agents have hit a terminal and should be ignored until world reset
        self.agent_dead = torch.zeros(total_agents, device=device, dtype=torch.bool)
        self.masks = torch.ones(segments, rollout_horizon, device=device)
        # Off unless PUFFER_CLEAN_GOAL_PRIORITY=1. Running jobs keep |A|^alpha.
        self.clean_goal_priority = os.environ.get("PUFFER_CLEAN_GOAL_PRIORITY", "") == "1"
        if self.clean_goal_priority:
            self.clean_kappa = float(os.environ.get("PUFFER_CLEAN_GOAL_KAPPA", "2.302585092994046"))
            self.clean_beta = float(os.environ.get("PUFFER_CLEAN_GOAL_BETA", "20"))
            self.clean_tau = float(os.environ.get("PUFFER_CLEAN_GOAL_TAU", "0.3"))
            self.clean_surv = torch.ones(total_agents, device=device)
            self.clean_gate = torch.zeros(segments, device=device)
            print(
                "clean-goal priority on"
                f"  kappa={self.clean_kappa} beta={self.clean_beta} tau={self.clean_tau}",
                flush=True,
            )
        # Track fail_cars.npz hard slots in priority sampling (FAIL_CARS_PATH / data_dir).
        self.hard_seg = None
        self._hard_stats = None
        fail_cars_path = (full_args or {}).get("env", {}).get("fail_cars_path") or os.getenv("FAIL_CARS_PATH", "")
        if not fail_cars_path:
            cand = os.path.join(str(config.get("data_dir", "")), "fail_cars.npz")
            if os.path.isfile(cand):
                fail_cars_path = cand
        # Multiply |A|^alpha weights for hard slots when >1 (PUFFER_HARD_CAR_BOOST).
        # Mode:
        #   all        = every hard slot
        #   success    = hard slots with any r>0 in the segment
        #   outcome    = hard slots with any r!=0 (success r>0 or failure r<0)
        #   goal_hit   = hard slots with any r>=tau (sparse goal; ignores dense progress)
        #   clean_goal = goal_hit and no r<=unsafe_tau in the segment (no coll/offroad)
        self.hard_car_boost = float(os.environ.get("PUFFER_HARD_CAR_BOOST", "0") or "0")
        self.hard_car_boost_mode = str(os.environ.get("PUFFER_HARD_CAR_BOOST_MODE", "all") or "all").lower()
        if self.hard_car_boost_mode not in ("all", "success", "outcome", "goal_hit", "clean_goal"):
            raise ValueError(
                "PUFFER_HARD_CAR_BOOST_MODE must be all|success|outcome|goal_hit|clean_goal, "
                f"got {self.hard_car_boost_mode!r}"
            )
        # Sparse goal is +1.0; hard progress is clipped to about ±0.25 — tau separates them.
        self.hard_car_boost_tau = float(os.environ.get("PUFFER_HARD_CAR_BOOST_TAU", "0.5") or "0.5")
        # Vehicle/offroad collision rewards default to -0.5.
        self.hard_car_boost_unsafe_tau = float(
            os.environ.get("PUFFER_HARD_CAR_BOOST_UNSAFE_TAU", "-0.4") or "-0.4"
        )
        # If set, minibatch sampling uses ONLY hard_seg rows (normals get weight 0).
        self.hard_car_only = str(os.environ.get("PUFFER_HARD_CAR_ONLY", "0") or "0").lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        # Multiply entropy bonus on hard_seg rows (PUFFER_HARD_ENT_MULT). 1.0 = off.
        # Encourages action exploration on fail_cars without raising global ent_coef as much.
        self.hard_ent_mult = float(os.environ.get("PUFFER_HARD_ENT_MULT", "1") or "1")
        if self.hard_ent_mult < 1.0:
            raise ValueError(f"PUFFER_HARD_ENT_MULT must be >= 1, got {self.hard_ent_mult}")
        prepared = getattr(getattr(vecenv, "driver_env", None), "_prepared", False)
        if not prepared and os.getenv("DRIVE_METRICS_ONLY") != "1" and fail_cars_path and os.path.isfile(fail_cars_path):
            self.hard_seg = torch.zeros(segments, device=device)
            data = np.load(fail_cars_path)
            self.n_hard_cars = int(len(data["car_slot"]))
            print(f"hard-car sample track on  n={self.n_hard_cars} path={fail_cars_path}", flush=True)
            if self.hard_car_only:
                print("hard-car only sampling on  (normals excluded from minibatch)", flush=True)
            if self.hard_car_boost > 1.0:
                extra = ""
                if self.hard_car_boost_mode in ("goal_hit", "clean_goal"):
                    extra = f" tau={self.hard_car_boost_tau}"
                    if self.hard_car_boost_mode == "clean_goal":
                        extra += f" unsafe_tau={self.hard_car_boost_unsafe_tau}"
                print(
                    f"hard-car boost on  x={self.hard_car_boost} mode={self.hard_car_boost_mode}{extra}",
                    flush=True,
                )
            if self.hard_ent_mult > 1.0:
                print(f"hard-car entropy mult on  x={self.hard_ent_mult}", flush=True)
        else:
            self.n_hard_cars = 0
            if self.hard_car_boost > 1.0:
                print("hard-car boost requested but FAIL_CARS_PATH missing; boost off", flush=True)
                self.hard_car_boost = 0.0
            if self.hard_car_only:
                print("hard-car only requested but FAIL_CARS_PATH missing; only-mode off", flush=True)
                self.hard_car_only = False
            if self.hard_ent_mult > 1.0:
                print("hard-car entropy mult requested but FAIL_CARS_PATH missing; off", flush=True)
                self.hard_ent_mult = 1.0
        # Absolute boost application counts (sample hits over the whole run).
        self.hard_boost_sample_hits_total = 0

        # Self-Imitation Learning (Oh et al. 2018): keep good past (s,a,R) and
        # add -(R-V)_+ log π + β/2 ((R-V)_+)^2 on top of PPO.
        self.sil_enabled = str(os.environ.get("PUFFER_SIL", "0") or "0").lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        self.sil_coef = float(os.environ.get("PUFFER_SIL_COEF", "0.1") or "0.1")
        self.sil_vf_coef = float(os.environ.get("PUFFER_SIL_VF_COEF", "0.05") or "0.05")
        self.sil_capacity = int(float(os.environ.get("PUFFER_SIL_CAPACITY", "131072") or "131072"))
        self.sil_batch = int(float(os.environ.get("PUFFER_SIL_BATCH", "4096") or "4096"))
        self.sil_hard_only = str(os.environ.get("PUFFER_SIL_HARD_ONLY", "1") or "1").lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        if prepared:
            self.sil_hard_only = False
        # Prefer sparse goal successes (r>=tau) when filling the buffer.
        self.sil_goal_only = str(os.environ.get("PUFFER_SIL_GOAL_ONLY", "1") or "1").lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        # If set, only keep segments with a goal hit and no unsafe r<=unsafe_tau (clean success).
        self.sil_clean = str(os.environ.get("PUFFER_SIL_CLEAN", "0") or "0").lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        self.sil_tau = float(os.environ.get("PUFFER_SIL_TAU", "0.5") or "0.5")
        self.sil_unsafe_tau = float(os.environ.get("PUFFER_SIL_UNSAFE_TAU", "-0.4") or "-0.4")
        self.sil_ptr = 0
        self.sil_size = 0
        self._sil_stats = None
        self.sil_obs = None
        self.sil_actions = None
        self.sil_returns = None
        if self.sil_enabled:
            if self.sil_hard_only and self.hard_seg is None:
                print("SIL hard_only requested but FAIL_CARS_PATH missing; SIL off", flush=True)
                self.sil_enabled = False
            else:
                obs_shape = tuple(self.observations.shape[2:])
                act_shape = tuple(self.actions.shape[2:])
                self.sil_obs = torch.zeros(self.sil_capacity, *obs_shape, device=device, dtype=self.observations.dtype)
                self.sil_actions = torch.zeros(
                    self.sil_capacity, *act_shape, device=device, dtype=self.actions.dtype
                )
                self.sil_returns = torch.zeros(self.sil_capacity, device=device, dtype=torch.float32)
                print(
                    "SIL on"
                    f"  coef={self.sil_coef} vf_coef={self.sil_vf_coef}"
                    f"  capacity={self.sil_capacity} batch={self.sil_batch}"
                    f"  hard_only={int(self.sil_hard_only)} goal_only={int(self.sil_goal_only)}"
                    f"  clean={int(self.sil_clean)} tau={self.sil_tau}"
                    f"  unsafe_tau={self.sil_unsafe_tau}",
                    flush=True,
                )

        # Self-imitation via JS divergence (Gangwani et al. 2019, PUFFER_SIL_JS=1).
        self.sil_js = None
        if pufferlib.sil_js.enabled():
            self.sil_js = pufferlib.sil_js.SelfImitationJS(
                obs_space, atn_space, rollout_horizon, device, config["gamma"], config["gae_lambda"]
            )

        # Online buffer HER + potential-based goal shaping (PUFFER_HER=1).
        # Defaults are conservative after v1 NaN collapse (ratio 0.8 / shaping 0.05).
        self.her_enabled = str(os.environ.get("PUFFER_HER", "0") or "0").lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        self.her_ratio = float(os.environ.get("PUFFER_HER_RATIO", "0.25") or "0.25")
        self.goal_shaping = float(os.environ.get("PUFFER_GOAL_SHAPING", "0.01") or "0.01")
        # When hard_seg is available, only relabel hard failed segments (default on).
        self.her_hard_only = str(os.environ.get("PUFFER_HER_HARD_ONLY", "1") or "1").lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        self.her_goal_reward = 1.0
        self.her_goal_radius = 2.5
        self.her_pose_limit = float(os.environ.get("PUFFER_HER_POSE_LIMIT", "5000") or "5000")
        self.her_rel_goal_clip = float(os.environ.get("PUFFER_HER_REL_CLIP", "1.0") or "1.0")
        self.her_disabled_runtime = False
        self.her_nan_trips = 0
        driver = getattr(vecenv, "driver_env", None)
        if driver is not None:
            self.her_goal_reward = float(getattr(driver, "reward_goal", 1.0) or 1.0)
            self.her_goal_radius = float(getattr(driver, "goal_radius", 2.5) or 2.5)
        self.her_ego = None
        self.her_heading = None
        self.her_goal = None
        self._her_stats = None
        if self.her_enabled:
            self.her_ego = torch.zeros(segments, rollout_horizon, 2, device=device)
            self.her_heading = torch.zeros(segments, rollout_horizon, 2, device=device)
            self.her_goal = torch.zeros(segments, rollout_horizon, 2, device=device)
            print(
                "HER on"
                f"  ratio={self.her_ratio} shaping={self.goal_shaping}"
                f"  hard_only={int(self.her_hard_only)}"
                f"  pose_lim={self.her_pose_limit} rel_clip={self.her_rel_goal_clip}"
                f"  goal_r={self.her_goal_radius} reward={self.her_goal_reward}",
                flush=True,
            )

        # LSTM
        if config["use_rnn"]:
            n = vecenv.agents_per_batch
            h = policy.hidden_size
            self.lstm_h = {i * n: torch.zeros(n, h, device=device) for i in range(total_agents // n)}
            self.lstm_c = {i * n: torch.zeros(n, h, device=device) for i in range(total_agents // n)}

        # Minibatching & gradient accumulation
        minibatch_size = config["minibatch_size"]
        max_minibatch_size = config["max_minibatch_size"]
        self.minibatch_size = min(minibatch_size, max_minibatch_size)
        if minibatch_size > max_minibatch_size and minibatch_size % max_minibatch_size != 0:
            raise pufferlib.APIUsageError(
                f"minibatch_size {minibatch_size} > max_minibatch_size {max_minibatch_size} must divide evenly"
            )

        if batch_size < minibatch_size:
            raise pufferlib.APIUsageError(f"batch_size {batch_size} must be >= minibatch_size {minibatch_size}")

        self.accumulate_minibatches = max(1, minibatch_size // max_minibatch_size)
        self.total_minibatches = int(config["update_epochs"] * batch_size / self.minibatch_size)
        self.minibatch_segments = self.minibatch_size // rollout_horizon
        if self.minibatch_segments * rollout_horizon != self.minibatch_size:
            raise pufferlib.APIUsageError(
                f"minibatch_size {self.minibatch_size} must be divisible by bptt_horizon {rollout_horizon}"
            )

        # Torch compile
        self.uncompiled_policy = policy
        self.policy = policy
        if config["compile"]:
            self.policy = torch.compile(policy, mode=config["compile_mode"])
            self.policy.forward_eval = torch.compile(policy, mode=config["compile_mode"])
            pufferlib.pytorch.sample_logits = torch.compile(
                pufferlib.pytorch.sample_logits, mode=config["compile_mode"]
            )

        # Optimizer
        if config["optimizer"] == "adam":
            optimizer = torch.optim.Adam(
                self.policy.parameters(),
                lr=config["learning_rate"],
                betas=(config["adam_beta1"], config["adam_beta2"]),
                eps=config["adam_eps"],
            )
        elif config["optimizer"] == "muon":
            from heavyball import ForeachMuon

            warnings.filterwarnings(action="ignore", category=UserWarning, module=r"heavyball.*")
            import heavyball.utils

            heavyball.utils.compile_mode = config["compile_mode"] if config["compile"] else None
            optimizer = ForeachMuon(
                self.policy.parameters(),
                lr=config["learning_rate"],
                betas=(config["adam_beta1"], config["adam_beta2"]),
                eps=config["adam_eps"],
            )
        else:
            raise ValueError(f"Unknown optimizer: {config['optimizer']}")

        self.optimizer = optimizer

        # Logging
        self.logger = logger
        if logger is None:
            self.logger = NoLogger(config)

        # Learning rate scheduler
        epochs = config["total_timesteps"] // config["batch_size"]
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        self.total_epochs = epochs

        self.ent_coef_initial = config["ent_coef"]

        # Automatic mixed precision
        precision = config["precision"]
        self.amp_context = contextlib.nullcontext()
        if config.get("amp", True) and config["device"] == "cuda":
            self.amp_context = torch.amp.autocast(device_type="cuda", dtype=getattr(torch, precision))
        if precision not in ("float32", "bfloat16"):
            raise pufferlib.APIUsageError(f"Invalid precision: {precision}: use float32 or bfloat16")

        # Initializations
        self.config = config
        self.vecenv = vecenv
        self.drive_diag = None
        if os.getenv("DRIVE_SIL_METRICS", "0") == "1" and hasattr(vecenv, "drive_keys"):
            from pufferlib.sil_diagnostics import DriveDiagnostics
            self.drive_diag = DriveDiagnostics(
                total_agents, self.rewards, self.sil_capacity if self.sil_enabled else 0,
                max(1, int(os.getenv("DRIVE_GRAD_INTERVAL", "100"))))

        self.epoch = 0
        self.global_step = 0
        self.last_log_step = 0
        self.last_log_time = time.time()
        self.start_time = time.time()
        self.utilization = Utilization()
        self.profile = Profile()
        self.stats = defaultdict(list)
        self.eval_stats = {}
        self.last_stats = defaultdict(list)
        self.losses = {}
        self.data = {}
        self._plr_worker_states = {}

        # We only do this for the driver env to save memory
        self.reg_mode = full_args["env"]["reg_mode"]
        self.bc_anchor, self.data = self.vecenv.driver_env._init_regularization_strategy(device=config["device"])
        self.resample_freq_epoch = self.vecenv.driver_env.resample_frequency / self.vecenv.driver_env.episode_length

        # Lambda conditioning
        self.lambda_obs_idx = self.vecenv.driver_env.lambda_obs_idx
        self.reward_veh_obs_idx = self.vecenv.driver_env.reward_veh_obs_idx
        self.reward_offroad_obs_idx = self.vecenv.driver_env.reward_offroad_obs_idx
        self.reward_goal_obs_idx = self.vecenv.driver_env.reward_goal_obs_idx

        # Dashboard
        self.model_size = sum(p.numel() for p in policy.parameters() if p.requires_grad)
        self.print_dashboard(clear=True)

    @property
    def uptime(self):
        return time.time() - self.start_time

    @property
    def sps(self):
        if self.global_step == self.last_log_step:
            return 0

        return (self.global_step - self.last_log_step) / (time.time() - self.last_log_time)

    def _her_pose_views(self):
        """Return (ego_xy, heading, goal_xy) as (N,2) float32 views, or (None,)*3."""
        vec = self.vecenv
        ego = getattr(vec, "her_ego_xy", None)
        if ego is None:
            driver = getattr(vec, "driver_env", None)
            if driver is not None:
                ego = getattr(driver, "her_ego_xy", None)
                heading = getattr(driver, "her_ego_heading", None)
                goal = getattr(driver, "her_goal_xy", None)
            else:
                heading = goal = None
        else:
            heading = getattr(vec, "her_ego_heading", None)
            goal = getattr(vec, "her_goal_xy", None)
        if ego is None or heading is None or goal is None:
            return None, None, None
        return (
            np.asarray(ego, dtype=np.float32).reshape(-1, 2),
            np.asarray(heading, dtype=np.float32).reshape(-1, 2),
            np.asarray(goal, dtype=np.float32).reshape(-1, 2),
        )

    def _apply_her(self):
        """Future-state HER on failed segments, then goal-distance shaping + logprob refresh."""
        if self.her_disabled_runtime:
            self._her_stats = {
                "her_seg_frac": 0.0,
                "her_goal_hits": 0.0,
                "goal_shaping_mean": 0.0,
            }
            return

        device = self.config["device"]
        gamma = float(self.config["gamma"])
        masks = self.masks
        rewards = self.rewards
        ego = self.her_ego
        heading = self.her_heading
        pose_ok = (
            torch.isfinite(ego).all(dim=-1)
            & torch.isfinite(heading).all(dim=-1)
            & (ego.abs().amax(dim=-1) < self.her_pose_limit)
            & (heading.norm(dim=-1) > 0.1)
        )
        seg_success = (rewards > self.route_threshold).any(dim=1)
        failed = ~seg_success
        if self.her_hard_only and self.hard_seg is not None:
            failed = failed & (self.hard_seg > 0)
        # Need at least one valid pose timestep to pick a future goal.
        failed = failed & pose_ok.any(dim=1)
        n_failed = int(failed.sum().item())
        her_idx = failed.new_zeros(failed.shape, dtype=torch.bool)
        her_goal_hits = 0
        if n_failed > 0 and self.her_ratio > 0:
            fail_ids = failed.nonzero(as_tuple=False).view(-1)
            n_relabel = max(1, int(round(self.her_ratio * n_failed)))
            n_relabel = min(n_relabel, n_failed)
            pick = fail_ids[torch.randperm(n_failed, device=device)[:n_relabel]]

            T = rewards.shape[1]
            # Sample future index k only among valid+masked steps.
            cand = (masks[pick] > 0) & pose_ok[pick]
            cand_count = cand.sum(dim=1)
            usable = cand_count > 0
            if usable.any():
                pick = pick[usable]
                cand = cand[usable]
                cand_count = cand_count[usable]
                # Inverse-CDF sample over the True entries of cand.
                u = torch.rand(pick.numel(), device=device) * cand_count.float()
                # Prefix counts -> first index where prefix > u
                prefix = torch.cumsum(cand.float(), dim=1)
                k = (prefix > u[:, None]).float().argmax(dim=1).long()
                her_idx[pick] = True
                batch_ix = torch.arange(pick.numel(), device=device)
                new_goal = ego[pick, k]  # (B, 2)

                ego_b = ego[pick]
                head_b = heading[pick]
                goal_b = new_goal[:, None, :].expand(-1, T, -1)
                dx = goal_b[..., 0] - ego_b[..., 0]
                dy = goal_b[..., 1] - ego_b[..., 1]
                cos_h = head_b[..., 0]
                sin_h = head_b[..., 1]
                rel_x = torch.clamp(dx * cos_h + dy * sin_h, -1.0 / 0.005, 1.0 / 0.005)
                rel_y = torch.clamp(-dx * sin_h + dy * cos_h, -1.0 / 0.005, 1.0 / 0.005)
                rel_obs_x = torch.clamp(rel_x * 0.005, -self.her_rel_goal_clip, self.her_rel_goal_clip)
                rel_obs_y = torch.clamp(rel_y * 0.005, -self.her_rel_goal_clip, self.her_rel_goal_clip)
                # Only rewrite live+valid timesteps; leave dead/invalid obs alone.
                rewrite = (masks[pick] > 0) & pose_ok[pick]
                self.observations[pick, :, 4] = torch.where(
                    rewrite, rel_obs_x, self.observations[pick, :, 4]
                )
                self.observations[pick, :, 5] = torch.where(
                    rewrite, rel_obs_y, self.observations[pick, :, 5]
                )
                self.her_goal[pick] = torch.where(rewrite.unsqueeze(-1), goal_b, self.her_goal[pick])

                dist = torch.sqrt(torch.clamp(dx * dx + dy * dy, min=0.0))
                within = (dist < self.her_goal_radius) & rewrite
                any_hit = within.any(dim=1)
                first = within.float().argmax(dim=1)
                first = torch.where(any_hit, first, k)
                her_goal_hits = int(any_hit.sum().item())

                r_seg = rewards[pick].clone()
                r_seg = torch.where(r_seg > 0, torch.zeros_like(r_seg), r_seg)
                r_seg[batch_ix, first] = torch.clamp(
                    r_seg[batch_ix, first] + self.her_goal_reward, -1.0, 1.0
                )
                t_idx = torch.arange(T, device=device)[None, :].expand(pick.numel(), -1)
                after = t_idx > first[:, None]
                at = t_idx == first[:, None]
                self.terminals[pick] = torch.where(
                    at | after, torch.ones_like(self.terminals[pick]), self.terminals[pick]
                )
                self.masks[pick] = torch.where(after, torch.zeros_like(self.masks[pick]), self.masks[pick])
                r_seg = torch.where(after, torch.zeros_like(r_seg), r_seg)
                rewards[pick] = torch.nan_to_num(r_seg, nan=0.0, posinf=1.0, neginf=-1.0)
                self.values[pick] = self.values[pick] * self.masks[pick]

        # Potential-based shaping only on HER-relabeled segments with valid poses.
        shaping_mean = 0.0
        if self.goal_shaping != 0.0 and her_idx.any():
            ego_h = ego[her_idx]
            goal_h = self.her_goal[her_idx]
            mask_h = self.masks[her_idx]
            pose_h = pose_ok[her_idx]
            dx = goal_h[..., 0] - ego_h[..., 0]
            dy = goal_h[..., 1] - ego_h[..., 1]
            dist = torch.sqrt(torch.clamp(dx * dx + dy * dy, min=0.0) + 1e-8)
            dist = torch.nan_to_num(dist, nan=0.0, posinf=0.0, neginf=0.0)
            d_t = dist[:, :-1]
            d_tp1 = dist[:, 1:]
            live = (mask_h[:, :-1] > 0) & (mask_h[:, 1:] > 0) & pose_h[:, :-1] & pose_h[:, 1:]
            shape = (d_t - gamma * d_tp1) * self.goal_shaping
            shape = torch.clamp(shape, -abs(self.goal_shaping), abs(self.goal_shaping))
            shape = torch.where(live, shape, torch.zeros_like(shape))
            self.rewards[her_idx, :-1] = self.rewards[her_idx, :-1] + shape
            if live.any():
                shaping_mean = float(shape[live].mean().item())

        self.rewards = torch.nan_to_num(self.rewards, nan=0.0, posinf=1.0, neginf=-1.0)
        self.values = torch.nan_to_num(self.values, nan=0.0, posinf=0.0, neginf=0.0)
        self.logprobs = torch.nan_to_num(self.logprobs, nan=0.0, posinf=0.0, neginf=-20.0)

        if her_idx.any():
            self._her_refresh_logprobs_values(her_idx.nonzero(as_tuple=False).view(-1))

        self._her_stats = {
            "her_seg_frac": float(her_idx.float().mean().item()) if her_idx.numel() else 0.0,
            "her_goal_hits": float(her_goal_hits),
            "goal_shaping_mean": shaping_mean,
        }

    def _her_refresh_logprobs_values(self, seg_idx):
        """Recompute behavior logprobs/values on HER-relabeled observations."""
        if seg_idx.numel() == 0:
            return
        config = self.config
        device = config["device"]
        chunk = max(1, min(int(self.minibatch_segments), int(seg_idx.numel())))
        with torch.no_grad(), self.amp_context:
            for start in range(0, seg_idx.numel(), chunk):
                idx = seg_idx[start : start + chunk]
                mb_obs = torch.nan_to_num(self.observations[idx], nan=0.0, posinf=1.0, neginf=-1.0)
                # Keep rel_goal channels in the same box as the env obs space.
                mb_obs[..., 4:6] = torch.clamp(mb_obs[..., 4:6], -self.her_rel_goal_clip, self.her_rel_goal_clip)
                mb_actions = self.actions[idx]
                if not config["use_rnn"]:
                    flat_obs = mb_obs.reshape(-1, *self.vecenv.single_observation_space.shape)
                    flat_act = (
                        mb_actions.reshape(-1, *mb_actions.shape[2:])
                        if mb_actions.ndim > 2
                        else mb_actions.reshape(-1)
                    )
                    state = dict(action=flat_act, lstm_h=None, lstm_c=None)
                    logits, values = self.policy(flat_obs.to(device), state)
                    _, logprobs, _ = pufferlib.pytorch.sample_logits(logits, action=flat_act)
                    self.logprobs[idx] = torch.nan_to_num(
                        logprobs.reshape(idx.numel(), -1), nan=0.0, posinf=0.0, neginf=-20.0
                    )
                    self.values[idx] = (
                        torch.nan_to_num(values.reshape(idx.numel(), -1), nan=0.0) * self.masks[idx]
                    )
                else:
                    state = dict(action=mb_actions, lstm_h=None, lstm_c=None)
                    logits, values = self.policy(mb_obs.to(device), state)
                    _, logprobs, _ = pufferlib.pytorch.sample_logits(logits, action=mb_actions)
                    self.logprobs[idx] = torch.nan_to_num(
                        logprobs.reshape(self.logprobs[idx].shape), nan=0.0, posinf=0.0, neginf=-20.0
                    )
                    self.values[idx] = (
                        torch.nan_to_num(values.reshape(self.values[idx].shape), nan=0.0) * self.masks[idx]
                    )

    def _publish_plr_values(self, value):
        driver = getattr(self.vecenv, "driver_env", None)
        if driver is None or getattr(driver, "map_score", None) != "max_mc":
            return
        if getattr(driver, "level_sampler", None) is None:
            return
        self.vecenv.pending_plr_values = value.detach().float().reshape(-1).cpu().numpy()

    def _ingest_plr_info(self, info):
        if not isinstance(info, dict) or "_plr_scores" not in info:
            return False
        pid = int(info.get("_plr_worker", 0))
        state = {
            "scores": np.asarray(info["_plr_scores"], dtype=np.float64),
            "seen": np.asarray(info["_plr_seen"], dtype=bool),
        }
        if "_plr_temperature" in info:
            state["temperature"] = float(info["_plr_temperature"])
            state["staleness_coef"] = float(info["_plr_staleness_coef"])
            state["score_aggregate"] = str(info["_plr_score_aggregate"])
            state["score_transform"] = str(info.get("_plr_score_transform", "rank"))
            state["invert_scores"] = bool(info.get("_plr_invert_scores", False))
        if "_plr_visits" in info:
            state["visits"] = np.asarray(info["_plr_visits"], dtype=np.int64)
        if "_plr_sample_weights" in info:
            state["sample_weights"] = np.asarray(info["_plr_sample_weights"], dtype=np.float64)
        if "_plr_fail_ema" in info and "_plr_coll_ema" in info and "_plr_outcome_n" in info:
            state["fail_ema"] = np.asarray(info["_plr_fail_ema"], dtype=np.float64)
            state["coll_ema"] = np.asarray(info["_plr_coll_ema"], dtype=np.float64)
            state["outcome_n"] = np.asarray(info["_plr_outcome_n"], dtype=np.float64)
            if "_plr_hit_ema" in info:
                state["hit_ema"] = np.asarray(info["_plr_hit_ema"], dtype=np.float64)
        self._plr_worker_states[pid] = state
        return True

    def evaluate(self):
        profile = self.profile
        epoch = self.epoch
        self.vecenv.train_epoch = int(epoch)
        total_epochs = int(self.total_epochs) if self.total_epochs else 1
        self.vecenv.train_total_epochs = total_epochs
        profile("eval", epoch)
        profile("eval_misc", epoch, nest=True)

        config = self.config
        device = config["device"]

        if config["use_rnn"]:
            for k in self.lstm_h:
                self.lstm_h[k] = torch.zeros(self.lstm_h[k].shape, device=device)
                self.lstm_c[k] = torch.zeros(self.lstm_c[k].shape, device=device)

        self.full_rows = 0
        if self.clean_goal_priority:
            self.clean_gate.zero_()
        if self.hard_seg is not None:
            self.hard_seg.zero_()
        while self.full_rows < self.segments:
            profile("env", epoch)
            o, r, d, t, info, env_id, mask = self.vecenv.recv()

            profile("eval_misc", epoch)
            env_id = slice(env_id[0], env_id[-1] + 1)

            if self.drive_diag is not None:
                start = int(self.ep_indices[env_id.start].item())
                self.drive_diag.observe(
                    env_id, slice(start, start + env_id.stop - env_id.start),
                    int(self.ep_lengths[env_id.start].item()), self.vecenv.drive_keys[env_id],
                    r, d, t, self.sil_tau)
            self.global_step += int(mask.sum())

            profile("eval_copy", epoch)
            o = torch.as_tensor(o)
            o_device = o.to(device)  # , non_blocking=True)
            r = torch.as_tensor(r).to(device)  # , non_blocking=True)
            d = torch.as_tensor(d).to(device)  # , non_blocking=True)
            t = torch.as_tensor(t).to(device)  # , non_blocking=True)
            done_mask = (d + t).clamp(max=1)

            profile("eval_forward", epoch)
            with torch.no_grad(), self.amp_context:
                state = dict(
                    reward=r,
                    done=done_mask,
                    env_id=env_id,
                    mask=mask,
                )

                if config["use_rnn"]:
                    state["lstm_h"] = self.lstm_h[env_id.start]
                    state["lstm_c"] = self.lstm_c[env_id.start]

                logits, value = self.policy.forward_eval(o_device, state)
                action, logprob, _ = pufferlib.pytorch.sample_logits(logits)
                r = torch.clamp(r, -1, 1)

            profile("eval_copy", epoch)
            with torch.no_grad():
                if config["use_rnn"]:
                    self.lstm_h[env_id.start] = state["lstm_h"]
                    self.lstm_c[env_id.start] = state["lstm_c"]

                # Fast path for fully vectorized envs
                l = self.ep_lengths[env_id.start].item()
                batch_rows = slice(self.ep_indices[env_id.start].item(), 1 + self.ep_indices[env_id.stop - 1].item())

                if config["cpu_offload"]:
                    self.observations[batch_rows, l] = o
                else:
                    self.observations[batch_rows, l] = o_device

                self.actions[batch_rows, l] = action
                self.logprobs[batch_rows, l] = logprob

                # The terminal timestep itself is valid; everything after is not.
                # We store the mask before updating agent_dead so the terminal step is included.
                terminal_flag = (d > 0) & (t == 0)  # true terminal (not truncation)
                truncation_flag = t > 0  # world-level reset

                valid = (~self.agent_dead[env_id]).float()
                self.masks[batch_rows, l] = valid

                if self.clean_goal_priority:
                    rows = self.ep_indices[env_id]
                    alive = valid.bool()
                    s = self.clean_surv[env_id]
                    r_step = r.reshape(-1)
                    done = done_mask.reshape(-1).float()
                    pos = torch.sigmoid(self.clean_beta * (r_step - self.clean_tau))
                    stay = torch.sigmoid(self.clean_beta * (r_step + self.clean_tau))
                    c_step = torch.where(alive, pos * s, torch.zeros_like(s))
                    self.clean_gate[rows] = torch.maximum(self.clean_gate[rows], c_step)
                    s_next = (1.0 - done) * s * stay + done
                    self.clean_surv[env_id] = torch.where(alive, s_next, s)

                if self.hard_seg is not None:
                    hard_view = getattr(self.vecenv, "hard_agents", None)
                    if hard_view is None:
                        driver = getattr(self.vecenv, "driver_env", None)
                        hard_view = getattr(driver, "hard_agents", None) if driver is not None else None
                    if hard_view is not None:
                        rows = self.ep_indices[env_id]
                        hard_np = np.asarray(hard_view).reshape(-1)[env_id]
                        self.hard_seg[rows] = torch.as_tensor(hard_np, device=device, dtype=self.hard_seg.dtype)

                if self.her_enabled:
                    ego_np, head_np, goal_np = self._her_pose_views()
                    if ego_np is not None:
                        rows = batch_rows
                        self.her_ego[rows, l] = torch.as_tensor(
                            ego_np[env_id], device=device, dtype=self.her_ego.dtype
                        )
                        self.her_heading[rows, l] = torch.as_tensor(
                            head_np[env_id], device=device, dtype=self.her_heading.dtype
                        )
                        self.her_goal[rows, l] = torch.as_tensor(
                            goal_np[env_id], device=device, dtype=self.her_goal.dtype
                        )

                # Mark agents dead for all future timesteps in this segment
                self.agent_dead[env_id] = self.agent_dead[env_id] | terminal_flag.bool()

                # World reset clears dead status
                self.agent_dead[env_id] = self.agent_dead[env_id] & ~truncation_flag.bool()

                # Truncation bootstrap hack for auto-reset envs.
                # Ideally we add `gamma * V(s_{t+1})` on truncation steps, but Drive resets in C so
                # the value at index `l` is post-reset. We use `values[..., l-1]` as a heuristic
                # proxy for the pre-reset terminal value (bootstrap term is not clipped).
                if l > 0:
                    trunc_mask = (t > 0) & (d == 0)
                    r = r + trunc_mask.to(r.dtype) * config["gamma"] * self.values[batch_rows, l - 1]
                self.rewards[batch_rows, l] = r
                self.terminals[batch_rows, l] = done_mask.float()
                self.truncations[batch_rows, l] = t.float()
                self.values[batch_rows, l] = value.flatten()

                # Note: We are not yet handling masks in this version
                self.ep_lengths[env_id] += 1
                if l + 1 >= config["bptt_horizon"]:
                    num_full = env_id.stop - env_id.start
                    self.ep_indices[env_id] = self.free_idx + torch.arange(num_full, device=config["device"]).int()
                    self.ep_lengths[env_id] = 0
                    self.free_idx += num_full
                    self.full_rows += num_full

                action = action.cpu().numpy()
                if isinstance(logits, torch.distributions.Normal):
                    action = np.clip(action, self.vecenv.action_space.low, self.vecenv.action_space.high)

            profile("eval_misc", epoch)
            for i in info:
                if self._ingest_plr_info(i):
                    continue
                for k, v in pufferlib.unroll_nested_dict(i):
                    if isinstance(v, np.ndarray):
                        v = v.tolist()
                    elif isinstance(v, (list, tuple)):
                        self.stats[k].extend(v)
                    else:
                        self.stats[k].append(v)

            profile("env", epoch)
            self._publish_plr_values(value)
            self.vecenv.send(action)

        profile("eval_misc", epoch)
        self.free_idx = self.total_agents
        self.ep_indices = torch.arange(self.total_agents, device=device, dtype=torch.int32)
        self.ep_lengths.zero_()

        if self.reg_mode == "log_prob_direct" and (self.epoch + 1) % self.resample_freq_epoch == 0:
            # Occasionally resample human demonstrations in the driver environment.
            # This follows the same logic used for map resampling.
            _, self.data = self.vecenv.driver_env._init_regularization_strategy(
                reg_mode=self.reg_mode,
                device=config["device"],
            )

        # --- Apply post-terminal mask to buffers before training ---
        # Zero rewards and values for invalid (post-terminal) timesteps
        self.rewards *= self.masks
        self.values *= self.masks
        # Force dones=1 for invalid timesteps so advantage propagation is cut
        self.terminals[self.masks == 0] = 1.0

        if self.her_enabled and not self.her_disabled_runtime:
            self._apply_her()

        self.perc_transitions_trained_on = self.masks.mean().item()

        # Reset agent_dead for next rollout
        self.agent_dead.zero_()

        profile.end()
        return self.stats

    def _sil_ingest(self, advantages):
        """Push positive-advantage transitions from good segments into the SIL buffer."""
        if not self.sil_enabled or self.sil_obs is None:
            return
        with torch.no_grad():
            returns = advantages + self.values
            live = self.masks > 0.5
            pos = advantages > 0
            seg_ok = torch.ones(self.segments, device=advantages.device, dtype=torch.bool)
            if self.sil_hard_only and self.hard_seg is not None:
                seg_ok = seg_ok & (self.hard_seg > 0.5)
            if self.sil_goal_only or self.sil_clean:
                seg_ok = seg_ok & (self.rewards >= self.sil_tau).any(dim=1)
            if self.sil_clean:
                seg_ok = seg_ok & ~((self.rewards <= self.sil_unsafe_tau).any(dim=1))
            sel = seg_ok[:, None] & live & pos
            if not sel.any():
                return
            obs = self.observations[sel]
            actions = self.actions[sel]
            rets = returns[sel].float()
            n = int(rets.shape[0])
            # Cap a single ingest so one lucky batch cannot dominate the ring.
            max_push = min(n, max(self.sil_batch * 4, 1))
            pick = None
            if n > max_push:
                pick = torch.randperm(n, device=rets.device)[:max_push]
                obs, actions, rets = obs[pick], actions[pick], rets[pick]
                n = max_push
            cap = self.sil_capacity
            ptr = self.sil_ptr
            if self.drive_diag is not None:
                self.drive_diag.ingest(sel, pick, ptr)
            if ptr + n <= cap:
                self.sil_obs[ptr : ptr + n] = obs
                self.sil_actions[ptr : ptr + n] = actions
                self.sil_returns[ptr : ptr + n] = rets
            else:
                first = cap - ptr
                self.sil_obs[ptr:] = obs[:first]
                self.sil_actions[ptr:] = actions[:first]
                self.sil_returns[ptr:] = rets[:first]
                rest = n - first
                self.sil_obs[:rest] = obs[first:]
                self.sil_actions[:rest] = actions[first:]
                self.sil_returns[:rest] = rets[first:]
            self.sil_ptr = (ptr + n) % cap
            self.sil_size = min(cap, self.sil_size + n)
            if self._sil_stats is not None:
                self._sil_stats["ingest"] += n

    def _sil_aux_loss(self):
        """Oh et al. SIL: -(R-V)_+ logπ + (1/2)((R-V)_+)^2 on replayed successes."""
        zero = self.rewards.new_zeros(())
        if not self.sil_enabled or self.sil_size <= 0:
            return zero, zero, 0
        n = min(self.sil_batch, self.sil_size)
        idx = torch.randint(0, self.sil_size, (n,), device=self.sil_returns.device)
        obs = self.sil_obs[idx]
        actions = self.sil_actions[idx]
        ret = self.sil_returns[idx]
        # Treat each transition as TT=1 so LSTM starts from zero state.
        obs_b = obs.unsqueeze(1)
        act_b = actions.unsqueeze(1)
        state = dict(lstm_h=None, lstm_c=None)
        logits, values = self.policy(obs_b, state)
        _, logprob, _ = pufferlib.pytorch.sample_logits(logits, action=act_b)
        logprob = logprob.reshape(n)
        values = values.reshape(n)
        delta = ret - values
        mask = delta > 0
        n_pos = int(mask.sum().item())
        if n_pos <= 0:
            return zero, zero, 0
        w = delta[mask]
        # Detach weights for the policy term (standard SIL); value uses (R-V)_+.
        if self.drive_diag is not None:
            self.drive_diag.replay(self.epoch, idx, mask, -w.detach() * logprob[mask], self.policy)
        pi_loss = -(w.detach() * logprob[mask]).mean()
        v_loss = 0.5 * (w.pow(2)).mean()
        if self._sil_stats is not None:
            self._sil_stats["loss_pi"] += float(pi_loss.detach())
            self._sil_stats["loss_v"] += float(v_loss.detach())
            self._sil_stats["n_pos"] += n_pos
            self._sil_stats["n"] += 1
        return pi_loss, v_loss, n_pos

    @record
    def train(self):
        profile = self.profile
        epoch = self.epoch
        profile("train", epoch)
        losses = defaultdict(float)
        config = self.config
        device = config["device"]
        if self.clean_goal_priority:
            self._clean_stats = defaultdict(float)
        if self.hard_seg is not None:
            self._hard_stats = defaultdict(float)
        if self.sil_enabled:
            self._sil_stats = defaultdict(float)

        a = config["prio_alpha"]
        clip_coef = config["clip_coef"]
        vf_clip = config["vf_clip_coef"]
        self.ratio[:] = 1

        for mb in range(self.total_minibatches):
            profile("train_misc", epoch, nest=True)
            self.amp_context.__enter__()

            shape = self.values.shape
            advantages = torch.zeros(shape, device=device)
            advantages = compute_puff_advantage(
                self.values,
                self.rewards,
                self.terminals,
                self.ratio,
                advantages,
                config["gamma"],
                config["gae_lambda"],
                config["vtrace_rho_clip"],
                config["vtrace_c_clip"],
            )
            if mb == 0 and self.sil_enabled:
                self._sil_ingest(advantages)
            if mb == 0 and self.sil_js is not None:
                self.sil_js.prepare(
                    self.observations,
                    self.actions,
                    self.rewards,
                    self.terminals,
                    self.masks,
                    self.values,
                    advantages,
                    lambda v, r, t, rho, out: compute_puff_advantage(
                        v, r, t, rho, out,
                        config["gamma"],
                        config["gae_lambda"],
                        config["vtrace_rho_clip"],
                        config["vtrace_c_clip"],
                    ),
                )

            profile("train_copy", epoch)
            adv = advantages.abs().sum(axis=1)
            prio_weights = torch.nan_to_num(adv**a, 0, 0, 0)
            base_weights = prio_weights
            if self.clean_goal_priority:
                # Minority side of this batch. c_bar high -> boost failures.
                # c_bar low -> boost clean goals. Tied batch leaves |A|^alpha.
                c = self.clean_gate
                c_bar = c.mean()
                boost = torch.exp(2.0 * self.clean_kappa * (0.5 - c_bar) * (c - c_bar))
                prio_weights = base_weights * boost
            # Goal hit / collision signal in this segment (r>0 success, r<0 failure).
            seg_success = (self.rewards > self.route_threshold).any(dim=1)
            seg_fail = (self.rewards < -self.route_threshold).any(dim=1)
            seg_outcome = seg_success | seg_fail
            hard_boost_mask = None
            if self.hard_car_boost > 1.0 and self.hard_seg is not None:
                # Explicit fail_cars.npz slot upweight on top of |A|^alpha (/ clean).
                hard_boost_mask = self.hard_seg > 0.5
                if self.hard_car_boost_mode == "success":
                    hard_boost_mask = hard_boost_mask & seg_success
                elif self.hard_car_boost_mode == "outcome":
                    hard_boost_mask = hard_boost_mask & seg_outcome
                elif self.hard_car_boost_mode in ("goal_hit", "clean_goal"):
                    # Dense progress stays below tau; sparse goal (+1) clears it.
                    seg_goal = (self.rewards >= self.hard_car_boost_tau).any(dim=1)
                    hard_boost_mask = hard_boost_mask & seg_goal
                    if self.hard_car_boost_mode == "clean_goal":
                        seg_unsafe = (self.rewards <= self.hard_car_boost_unsafe_tau).any(dim=1)
                        hard_boost_mask = hard_boost_mask & (~seg_unsafe)
                if hard_boost_mask.any():
                    prio_weights = prio_weights.clone()
                    prio_weights[hard_boost_mask] = prio_weights[hard_boost_mask] * self.hard_car_boost
            if self.hard_car_only and self.hard_seg is not None:
                # Drop normal cars from the sampling distribution entirely.
                hard_only_mask = self.hard_seg > 0.5
                if hard_only_mask.any():
                    prio_weights = prio_weights.clone()
                    prio_weights[~hard_only_mask] = 0.0
                    prio_probs = prio_weights / prio_weights.sum().clamp_min(1e-12)
                else:
                    # Rare: no hard rows in buffer; fall back to full |A|^alpha.
                    prio_probs = (prio_weights + 1e-6) / (prio_weights.sum() + 1e-6)
            else:
                prio_probs = (prio_weights + 1e-6) / (prio_weights.sum() + 1e-6)
            idx = torch.multinomial(prio_probs, self.minibatch_segments)
            if self.clean_goal_priority:
                # Fail share of learning: segments with clean_gate <= 0.5.
                fail_mask = c <= 0.5
                base_probs = (base_weights + 1e-6) / (base_weights.sum() + 1e-6)
                buf_frac = fail_mask.float().mean()
                base_mass = base_probs[fail_mask].sum() if fail_mask.any() else base_probs.new_zeros(())
                prio_mass = prio_probs[fail_mask].sum() if fail_mask.any() else prio_probs.new_zeros(())
                sample_frac = (c[idx] <= 0.5).float().mean()
                boost_clean = boost[~fail_mask].mean() if (~fail_mask).any() else boost.new_ones(())
                boost_fail = boost[fail_mask].mean() if fail_mask.any() else boost.new_ones(())
                self._clean_stats["fail_buf_frac"] += buf_frac.item()
                self._clean_stats["fail_base_mass"] += float(base_mass)
                self._clean_stats["fail_prio_mass"] += float(prio_mass)
                self._clean_stats["fail_sample_frac"] += sample_frac.item()
                self._clean_stats["c_bar"] += c_bar.item()
                self._clean_stats["boost_clean"] += float(boost_clean)
                self._clean_stats["boost_fail"] += float(boost_fail)
                self._clean_stats["n"] += 1
            if self.hard_seg is not None:
                # Hard fail66 cars: presence vs |A| vs (optional hard boost) sample share.
                hard = self.hard_seg > 0.5
                hard_ok = hard & seg_success
                hard_out = hard & seg_outcome
                other = ~hard
                # base = |A|^alpha only (before clean / hard boost)
                base_probs = (base_weights + 1e-6) / (base_weights.sum() + 1e-6)
                buf_frac = hard.float().mean()
                base_mass = base_probs[hard].sum() if hard.any() else base_probs.new_zeros(())
                prio_mass = prio_probs[hard].sum() if hard.any() else prio_probs.new_zeros(())
                sample_frac = (self.hard_seg[idx] > 0.5).float().mean()
                hard_adv = adv[hard].mean() if hard.any() else adv.new_zeros(())
                other_adv = adv[other].mean() if other.any() else adv.new_ones(())
                ok_buf = hard_ok.float().mean()
                ok_base = base_probs[hard_ok].sum() if hard_ok.any() else base_probs.new_zeros(())
                ok_prio = prio_probs[hard_ok].sum() if hard_ok.any() else prio_probs.new_zeros(())
                ok_sample = (hard_ok[idx]).float().mean()
                out_buf = hard_out.float().mean()
                out_base = base_probs[hard_out].sum() if hard_out.any() else base_probs.new_zeros(())
                out_prio = prio_probs[hard_out].sum() if hard_out.any() else prio_probs.new_zeros(())
                out_sample = (hard_out[idx]).float().mean()
                # Undiscounted segment return (sum of r over rollout_horizon), hard vs normal.
                seg_ret = self.rewards.sum(dim=1)
                hard_ret = seg_ret[hard]
                other_ret = seg_ret[other]
                self._hard_stats["buf_frac"] += buf_frac.item()
                self._hard_stats["base_mass"] += float(base_mass)
                self._hard_stats["prio_mass"] += float(prio_mass)
                self._hard_stats["sample_frac"] += sample_frac.item()
                self._hard_stats["adv_mean"] += float(hard_adv)
                self._hard_stats["other_adv_mean"] += float(other_adv)
                self._hard_stats["success_buf_frac"] += float(ok_buf)
                self._hard_stats["success_base_mass"] += float(ok_base)
                self._hard_stats["success_prio_mass"] += float(ok_prio)
                self._hard_stats["success_sample_frac"] += float(ok_sample)
                self._hard_stats["outcome_buf_frac"] += float(out_buf)
                self._hard_stats["outcome_base_mass"] += float(out_base)
                self._hard_stats["outcome_prio_mass"] += float(out_prio)
                self._hard_stats["outcome_sample_frac"] += float(out_sample)
                self._hard_stats["ret_hard_mean"] += float(hard_ret.mean()) if hard_ret.numel() else 0.0
                self._hard_stats["ret_hard_std"] += float(hard_ret.std(unbiased=False)) if hard_ret.numel() else 0.0
                self._hard_stats["ret_normal_mean"] += float(other_ret.mean()) if other_ret.numel() else 0.0
                self._hard_stats["ret_normal_std"] += float(other_ret.std(unbiased=False)) if other_ret.numel() else 0.0
                if hard_boost_mask is not None:
                    buf_hits = int(hard_boost_mask.sum().item())
                    sample_hits = int(hard_boost_mask[idx].sum().item())
                    self._hard_stats["boost_buf_hits"] += buf_hits
                    self._hard_stats["boost_sample_hits"] += sample_hits
                    self.hard_boost_sample_hits_total += sample_hits
                self._hard_stats["n"] += 1
            mb_obs = self.observations[idx]
            mb_actions = self.actions[idx]
            mb_logprobs = self.logprobs[idx]
            mb_rewards = self.rewards[idx]
            mb_terminals = self.terminals[idx]
            mb_values = self.values[idx]
            mb_returns = advantages[idx] + mb_values
            mb_advantages = advantages[idx]
            mb_masks = self.masks[idx]

            profile("train_forward", epoch)
            if not config["use_rnn"]:
                mb_obs = mb_obs.reshape(-1, *self.vecenv.single_observation_space.shape)

            state = dict(
                action=mb_actions,
                lstm_h=None,
                lstm_c=None,
            )

            logits, newvalue = self.policy(mb_obs, state)
            actions, newlogprob, entropy = pufferlib.pytorch.sample_logits(logits, action=mb_actions)

            profile("train_misc", epoch)
            newlogprob = newlogprob.reshape(mb_logprobs.shape)
            logratio = newlogprob - mb_logprobs
            ratio = logratio.exp()
            self.ratio[idx] = ratio.detach()

            # Compute advantages
            adv = advantages[idx]
            adv = compute_puff_advantage(
                mb_values,
                mb_rewards,
                mb_terminals,
                ratio,
                adv,
                config["gamma"],
                config["gae_lambda"],
                config["vtrace_rho_clip"],
                config["vtrace_c_clip"],
            )

            adv = mb_advantages

            # Masked advantage normalization: Only compute mean/std over non-terminated timesteps
            valid_adv = adv[mb_masks == 1]
            if valid_adv.numel() > 0:
                adv_mean = valid_adv.mean()
                adv_std = valid_adv.std() + 1e-8
            else:
                adv_mean = adv.mean()
                adv_std = adv.std() + 1e-8
            adv = (adv - adv_mean) / adv_std
            adv = adv * mb_masks  # zero out invalid timesteps

            valid_count = mb_masks.sum().clamp(min=1)

            # Policy loss
            pg_loss1 = -adv * ratio
            pg_loss2 = -adv * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
            pg_loss = (torch.max(pg_loss1, pg_loss2) * mb_masks).sum() / valid_count
            if self.sil_js is not None and self.sil_js.active:
                js_pg_loss = self.sil_js.policy_loss(idx, ratio, mb_masks, clip_coef)
                losses["sil_js_env_pg_loss"] += pg_loss.item() / self.total_minibatches
                losses["sil_js_pg_loss"] += js_pg_loss.item() / self.total_minibatches
                losses["sil_js_v_loss"] += self.sil_js.critic_step(mb_obs, idx, mb_masks) / self.total_minibatches
                pg_loss = self.sil_js.mu * js_pg_loss + (1 - self.sil_js.mu) * pg_loss

            # Value loss
            newvalue = newvalue.view(mb_returns.shape)
            v_clipped = mb_values + torch.clamp(newvalue - mb_values, -vf_clip, vf_clip)
            v_loss_unclipped = (newvalue - mb_returns) ** 2
            v_loss_clipped = (v_clipped - mb_returns) ** 2
            v_loss = 0.5 * (torch.max(v_loss_unclipped, v_loss_clipped) * mb_masks).sum() / valid_count

            # Entropy loss (optional hard-slot upweight via PUFFER_HARD_ENT_MULT)
            entropy_terms = entropy.reshape(mb_masks.shape) * mb_masks
            if self.hard_ent_mult > 1.0 and self.hard_seg is not None:
                hard_mb = (self.hard_seg[idx] > 0.5).to(entropy_terms.dtype)
                ent_w = 1.0 + (self.hard_ent_mult - 1.0) * hard_mb
                entropy_loss = (entropy_terms * ent_w[:, None]).sum() / valid_count
            else:
                entropy_loss = entropy_terms.sum() / valid_count

            # Store masked ratio for vtrace importance weights; dead steps should not
            # influence future advantage estimates
            ratio_masked = ratio * mb_masks
            self.ratio[idx] = ratio_masked.detach()

            with torch.no_grad():
                # KL and clipfrac diagnostics — exclude dead timesteps
                old_approx_kl = ((-logratio) * mb_masks).sum() / valid_count
                approx_kl = (((ratio - 1) - logratio) * mb_masks).sum() / valid_count
                clipfrac = (((ratio - 1.0).abs() > config["clip_coef"]) * mb_masks).sum() / valid_count
            # Regularization
            if self.reg_mode == "kl_anchor":
                # Flatten the batch and time dimensions for feeding into the BC anchor policy since it is trained without memory
                # [B, rollout_horizon, obs_dim] -> [B * rollout_horizon, obs_dim]
                anchor_obs = mb_obs.reshape(-1, *self.vecenv.single_observation_space.shape)
                # Set all conditioning weights to zero because that is what we train the anchor with.
                # lambda conditioning only has a meaning for the self-play RL training and policy.
                bc_anchor_obs = anchor_obs.clone()

                bc_anchor_obs[:, self.lambda_obs_idx] = 0.0
                bc_anchor_obs[:, self.reward_veh_obs_idx] = -1.0
                bc_anchor_obs[:, self.reward_offroad_obs_idx] = -1.0
                bc_anchor_obs[:, self.reward_goal_obs_idx] = 1.0

                with torch.no_grad():
                    # Returns a list of tensors, one per action head
                    # Classic: [logits_joint]. Delta_local: [logits_dx, logits_dy, logits_yaw].
                    anchor_logits_list = self.bc_anchor.get_action_dist_logits(bc_anchor_obs)

                # Compute per-sample KL summed across all independent action heads
                num_heads = len(anchor_logits_list)
                per_sample_kl = torch.zeros(anchor_obs.shape[0], device=device)
                anchor_entropy_accum = 0.0

                for h in range(num_heads):
                    with torch.no_grad():
                        anchor_lp = torch.log_softmax(anchor_logits_list[h], dim=-1)
                        anchor_entropy_accum += pufferlib.pytorch.entropy(anchor_lp).mean().item()

                    cur_lp = torch.log_softmax(logits[h].reshape(-1, logits[h].shape[-1]), dim=-1)
                    per_sample_kl = per_sample_kl + torch.nn.functional.kl_div(
                        cur_lp, anchor_lp, reduction="none", log_target=True
                    ).sum(dim=-1)

                self.sampled_lambdas = anchor_obs[:, self.lambda_obs_idx].unsqueeze(-1)  # [B, 1]
                self.sampled_collision_rewards = anchor_obs[:, self.reward_veh_obs_idx].unsqueeze(-1)  # [B, 1]

                unweighted_reg_loss = per_sample_kl.mean()

                # Weight by lambda to get batch average
                reg_loss = (per_sample_kl * self.sampled_lambdas.squeeze(-1)).mean()

                with torch.no_grad():
                    self.data["data/anchor_entropy"] = anchor_entropy_accum / num_heads

            elif self.reg_mode == "log_prob_direct":
                discrete_human_actions, continuous_human_actions, human_observations = (
                    self.vecenv.driver_env.sample_human_demonstrations()
                )
                use_continuous = self.vecenv.driver_env._action_type_flag == 1
                human_actions = continuous_human_actions if use_continuous else discrete_human_actions
                human_actions = human_actions.reshape(-1, 1).to(device)
                human_observations = human_observations.to(device)

                # 2: Compute the log-likelihood of human actions under the current policy,
                # given the corresponding human observations. Higher (less negative) log-likelihood
                # indicates that the policy behaves more like a human under the same observations.
                human_state = dict(
                    lstm_h=None,
                    lstm_c=None,
                )

                human_logits, _ = self.policy(human_observations, human_state)
                _, human_log_prob, human_entropy = pufferlib.pytorch.sample_logits(
                    logits=human_logits, action=human_actions
                )

                # Average and clip
                human_log_prob = torch.clamp(human_log_prob, -15, 0)
                reg_loss = -human_log_prob.mean()

            else:
                unweighted_reg_loss = torch.tensor(0.0, device=device)
                reg_loss = torch.tensor(0.0, device=device)

            sil_pi_loss = torch.tensor(0.0, device=device)
            sil_v_loss = torch.tensor(0.0, device=device)
            if self.sil_enabled and self.sil_size > 0:
                sil_pi_loss, sil_v_loss, _ = self._sil_aux_loss()

            # Compute total loss
            loss = (
                pg_loss
                + config["vf_coef"] * v_loss
                - config["ent_coef"] * entropy_loss
                + reg_loss
                + self.sil_coef * sil_pi_loss
                + self.sil_vf_coef * sil_v_loss
            )
            # loss = reg_loss
            self.amp_context.__enter__()  # TODO: AMP needs some debugging

            # This breaks vloss clipping?
            self.values[idx] = newvalue.detach().float()

            # NaN/Inf guard: skip the step and (for HER runs) disable further relabeling.
            if not torch.isfinite(loss):
                self.her_nan_trips += 1
                print(
                    f"WARN non-finite loss at epoch={epoch} mb={mb} "
                    f"pg={float(pg_loss) if torch.isfinite(pg_loss) else 'nan'} "
                    f"v={float(v_loss) if torch.isfinite(v_loss) else 'nan'} "
                    f"trips={self.her_nan_trips}",
                    flush=True,
                )
                self.optimizer.zero_grad(set_to_none=True)
                if self.her_enabled and not self.her_disabled_runtime:
                    self.her_disabled_runtime = True
                    print("HER disabled for remainder of run after non-finite loss", flush=True)
                    try:
                        self.save_checkpoint()
                    except Exception as e:
                        print(f"nan_guard checkpoint failed: {e}", flush=True)
                continue

            # Logging
            profile("train_misc", epoch)
            losses["policy_loss"] += pg_loss.item() / self.total_minibatches
            losses["value_loss"] += v_loss.item() / self.total_minibatches
            losses["entropy"] += entropy_loss.item() / self.total_minibatches
            losses["old_approx_kl"] += old_approx_kl.item() / self.total_minibatches
            losses["approx_kl"] += approx_kl.item() / self.total_minibatches
            losses["clipfrac"] += clipfrac.item() / self.total_minibatches
            losses["importance"] += (ratio * mb_masks).sum().item() / valid_count.item() / self.total_minibatches
            losses["reg_loss"] += unweighted_reg_loss / self.total_minibatches
            if self.sil_enabled:
                losses["sil_pi_loss"] += float(sil_pi_loss.detach()) / self.total_minibatches
                losses["sil_v_loss"] += float(sil_v_loss.detach()) / self.total_minibatches

            # Learn on accumulated minibatches
            profile("learn", epoch)
            loss.backward()
            if (mb + 1) % self.accumulate_minibatches == 0:
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), config["max_grad_norm"])
                # Extra safety: skip optimizer step if any grad is non-finite.
                grads_ok = True
                for p in self.policy.parameters():
                    if p.grad is not None and not torch.isfinite(p.grad).all():
                        grads_ok = False
                        break
                if grads_ok:
                    self.optimizer.step()
                else:
                    self.her_nan_trips += 1
                    print(
                        f"WARN non-finite grad at epoch={epoch} mb={mb}; skip step "
                        f"trips={self.her_nan_trips}",
                        flush=True,
                    )
                    if self.her_enabled and not self.her_disabled_runtime:
                        self.her_disabled_runtime = True
                        print("HER disabled for remainder of run after non-finite grad", flush=True)
                self.optimizer.zero_grad()

        # Reprioritize experience
        profile("train_misc", epoch)
        if self.sil_js is not None:
            self.sil_js.update_discriminator(self.observations, self.actions, self.masks)
        if config["anneal_lr"]:
            self.scheduler.step()

        y_pred = self.values.flatten()
        y_true = advantages.flatten() + self.values.flatten()
        var_y = y_true.var()
        explained_var = torch.nan if var_y == 0 else 1 - (y_true - y_pred).var() / var_y
        losses["explained_variance"] = explained_var.item()
        if self.clean_goal_priority:
            losses["clean_gate_mean"] = self.clean_gate.mean().item()
            losses["clean_gate_max"] = self.clean_gate.max().item()
            n = max(self._clean_stats.get("n", 0), 1)
            buf_frac = self._clean_stats["fail_buf_frac"] / n
            sample_frac = self._clean_stats["fail_sample_frac"] / n
            base_mass = self._clean_stats["fail_base_mass"] / n
            prio_mass = self._clean_stats["fail_prio_mass"] / n
            losses["clean_c_bar"] = self._clean_stats["c_bar"] / n
            losses["fail_buf_frac"] = buf_frac
            losses["fail_sample_frac"] = sample_frac
            losses["fail_base_mass"] = base_mass
            losses["fail_prio_mass"] = prio_mass
            losses["fail_mass_uplift"] = (prio_mass / max(base_mass, 1e-8)) if base_mass > 0 else 1.0
            losses["fail_sample_uplift"] = (sample_frac / max(buf_frac, 1e-8)) if buf_frac > 0 else 1.0
            losses["clean_boost_clean"] = self._clean_stats["boost_clean"] / n
            losses["clean_boost_fail"] = self._clean_stats["boost_fail"] / n
        if self.hard_seg is not None and self._hard_stats is not None:
            n = max(self._hard_stats.get("n", 0), 1)
            buf_frac = self._hard_stats["buf_frac"] / n
            sample_frac = self._hard_stats["sample_frac"] / n
            base_mass = self._hard_stats["base_mass"] / n
            prio_mass = self._hard_stats["prio_mass"] / n
            hard_adv = self._hard_stats["adv_mean"] / n
            other_adv = self._hard_stats["other_adv_mean"] / n
            losses["hard_buf_frac"] = buf_frac
            losses["hard_uniform_mass"] = buf_frac  # counterfactual uniform share
            losses["hard_sample_frac"] = sample_frac
            losses["hard_base_mass"] = base_mass
            losses["hard_prio_mass"] = prio_mass
            losses["hard_mass_uplift"] = (prio_mass / max(base_mass, 1e-8)) if base_mass > 0 else 1.0
            losses["hard_sample_uplift"] = (sample_frac / max(buf_frac, 1e-8)) if buf_frac > 0 else 1.0
            losses["hard_adv_mean"] = hard_adv
            losses["hard_other_adv_mean"] = other_adv
            losses["hard_adv_ratio"] = hard_adv / max(other_adv, 1e-8)
            ok_buf = self._hard_stats["success_buf_frac"] / n
            ok_sample = self._hard_stats["success_sample_frac"] / n
            ok_base = self._hard_stats["success_base_mass"] / n
            ok_prio = self._hard_stats["success_prio_mass"] / n
            losses["hard_success_buf_frac"] = ok_buf
            losses["hard_success_sample_frac"] = ok_sample
            losses["hard_success_base_mass"] = ok_base
            losses["hard_success_prio_mass"] = ok_prio
            losses["hard_success_mass_uplift"] = (ok_prio / max(ok_base, 1e-8)) if ok_base > 0 else 1.0
            losses["hard_success_sample_uplift"] = (ok_sample / max(ok_buf, 1e-8)) if ok_buf > 0 else 1.0
            out_buf = self._hard_stats["outcome_buf_frac"] / n
            out_sample = self._hard_stats["outcome_sample_frac"] / n
            out_base = self._hard_stats["outcome_base_mass"] / n
            out_prio = self._hard_stats["outcome_prio_mass"] / n
            losses["hard_outcome_buf_frac"] = out_buf
            losses["hard_outcome_sample_frac"] = out_sample
            losses["hard_outcome_base_mass"] = out_base
            losses["hard_outcome_prio_mass"] = out_prio
            losses["hard_outcome_mass_uplift"] = (out_prio / max(out_base, 1e-8)) if out_base > 0 else 1.0
            losses["hard_outcome_sample_uplift"] = (out_sample / max(out_buf, 1e-8)) if out_buf > 0 else 1.0
            # Segment return mean/std in the rollout buffer (not full-episode return).
            losses["hard_ret_mean"] = self._hard_stats["ret_hard_mean"] / n
            losses["hard_ret_std"] = self._hard_stats["ret_hard_std"] / n
            losses["normal_ret_mean"] = self._hard_stats["ret_normal_mean"] / n
            losses["normal_ret_std"] = self._hard_stats["ret_normal_std"] / n
            losses["hard_normal_ret_gap"] = losses["hard_ret_mean"] - losses["normal_ret_mean"]
            if self.hard_car_only:
                losses["hard_car_only"] = 1.0
            if self.hard_car_boost > 1.0:
                losses["hard_car_boost"] = self.hard_car_boost
                # 0=all, 1=success, 2=outcome, 3=goal_hit, 4=clean_goal
                losses["hard_car_boost_mode"] = {
                    "all": 0.0,
                    "success": 1.0,
                    "outcome": 2.0,
                    "goal_hit": 3.0,
                    "clean_goal": 4.0,
                }[self.hard_car_boost_mode]
                losses["hard_car_boost_tau"] = self.hard_car_boost_tau
                # Absolute counts: buf = boosted segments in rollout; sample = drawn per minibatch.
                losses["hard_boost_buf_hits"] = self._hard_stats["boost_buf_hits"] / n
                losses["hard_boost_sample_hits"] = self._hard_stats["boost_sample_hits"] / n
                losses["hard_boost_sample_hits_epoch"] = self._hard_stats["boost_sample_hits"]
                losses["hard_boost_sample_hits_total"] = float(self.hard_boost_sample_hits_total)
            if self.hard_ent_mult > 1.0:
                losses["hard_ent_mult"] = self.hard_ent_mult

        if self.sil_enabled and self._sil_stats is not None:
            n = max(self._sil_stats.get("n", 0), 1)
            losses["sil_coef"] = self.sil_coef
            losses["sil_vf_coef"] = self.sil_vf_coef
            losses["sil_buffer"] = float(self.sil_size)
            losses["sil_ingest"] = float(self._sil_stats.get("ingest", 0))
            losses["sil_n_pos"] = self._sil_stats.get("n_pos", 0) / n

        if self.her_enabled and self._her_stats is not None:
            losses["her_seg_frac"] = self._her_stats["her_seg_frac"]
            losses["her_goal_hits"] = self._her_stats["her_goal_hits"]
            losses["goal_shaping_mean"] = self._her_stats["goal_shaping_mean"]
            losses["her_disabled"] = 1.0 if self.her_disabled_runtime else 0.0
            losses["her_nan_trips"] = float(self.her_nan_trips)

        profile.end()
        self.epoch += 1
        done_training = self.global_step >= config["total_timesteps"]

        # Intermittent evaluations
        if self.epoch % self.config["eval"]["eval_interval"] == 0 or done_training:
            human_replay_eval = self.config["eval"]["human_replay_eval"]
            self_play_eval = self.config["eval"]["self_play_eval"]
            plr_state = collect_train_plr_state(self.vecenv, self._plr_worker_states)
            self._save_plr_buffer(plr_state)
            score_tail_ids = None
            if self_play_eval:
                eval_cfg = self.full_args.get("eval", {})
                k = int(eval_cfg.get("score_tail_k", 200))
                env_cfg = self.full_args.get("env", {})
                score_tail_ids = score_tail_map_ids(
                    plr_state,
                    k=k,
                    map_dir=env_cfg["map_dir"],
                    num_maps=int(env_cfg["num_maps"]),
                    map_score=env_cfg.get("map_score", "max_mc"),
                )

            self.evaluator = Evaluator(self.full_args, self.logger, map_id_queue=score_tail_ids)

            if human_replay_eval:
                self.evaluator.hr_env = load_env("puffer_drive", self.evaluator.hr_eval_config)
                try:
                    self.evaluator.rollout(self.uncompiled_policy, mode="human_replay")
                except Exception as e:
                    print(f"Render failed (non-fatal): {e}")
                self.evaluator.hr_env.driver_env.stop_recorder(0)
                self.evaluator.hr_env.close()
                self.evaluator.log_videos(eval_mode="human_replay", epoch=self.epoch)

            if self_play_eval:
                self.evaluator.sp_env = load_env("puffer_drive", self.evaluator.sp_eval_config)
                try:
                    self.evaluator.rollout(self.uncompiled_policy, mode="self_play")
                except Exception as e:
                    print(f"Render failed (non-fatal): {e}")
                self.evaluator.sp_env.driver_env.stop_recorder(0)
                self.evaluator.sp_env.close()
                self.evaluator.log_videos(eval_mode="self_play", epoch=self.epoch)

            if human_replay_eval or self_play_eval:
                eval_statistics = self.evaluator.collect_stats(plr_state=plr_state)
                self.eval_stats.update(eval_statistics)
                del self.evaluator

        track_every = int(os.environ.get("PLR_TRACK_EVERY", "100") or "0")
        eval_interval = int(self.config["eval"]["eval_interval"])
        saved_this_epoch = self.epoch % eval_interval == 0 or done_training
        if track_every > 0 and self.epoch > 0 and self.epoch % track_every == 0 and not saved_this_epoch:
            track_state = collect_train_plr_state(self.vecenv, self._plr_worker_states)
            if track_state is not None:
                self._save_plr_buffer(track_state)

        if done_training or self.global_step == 0 or time.time() > self.last_log_time + 0.25:
            self.mean_and_log()
            self.losses = losses
            self.print_dashboard()
            self.stats = defaultdict(list)
            self.last_log_time = time.time()
            self.last_log_step = self.global_step
            profile.clear()

        if self.epoch % config["checkpoint_interval"] == 0 or done_training:
            self.save_checkpoint()
            self.msg = f"Checkpoint saved at update {self.epoch}"

            if self.config["eval"]["wosac_realism_eval"]:
                pufferlib.utils.run_wosac_eval_in_subprocess(self.config, self.logger, self.global_step)

    def mean_and_log(self):
        config = self.config
        failed_counts = self.stats.get("failed/n", [])
        for k in list(self.stats.keys()):
            v = self.stats[k]
            try:
                if k == "failed/n":
                    v = np.sum(v)
                elif k.startswith("failed/"):
                    v = np.average(v, weights=failed_counts)
                else:
                    v = np.mean(v)
            except:
                del self.stats[k]

            self.stats[k] = v

        device = config["device"]

        agent_steps = int(dist_sum(self.global_step, device))
        ent_coef = (
            0.5 * self.ent_coef_initial * (1 + np.cos(np.pi * self.epoch / self.total_epochs))
            if config["anneal_entropy"]
            else config["ent_coef"]
        )

        logs = {
            "SPS": dist_sum(self.sps, device),
            "agent_steps": agent_steps,
            "environment/perc_transitions_used": self.perc_transitions_trained_on,
            "uptime": time.time() - self.start_time,
            "epoch": int(dist_sum(self.epoch, device)),
            "learning_rate": self.optimizer.param_groups[0]["lr"],
            "ent_coef": ent_coef,
            **{(k if k.startswith("failed/") else f"environment/{k}"): v for k, v in self.stats.items()},
            **{f"losses/{k}": v for k, v in self.losses.items()},
            **{f"performance/{k}": v["elapsed"] for k, v in self.profile},
            "data/anchor_entropy": self.data.get("data/anchor_entropy", 0),
        }

        if self.drive_diag is not None:
            logs.update(self.drive_diag.report(self.sil_size, self.sil_actions))
        if self.sil_js is not None:
            logs.update(self.sil_js.stats)
        if self.eval_stats:
            logs.update(self.eval_stats)
            self.eval_stats = {}

        if hasattr(self, "sampled_lambdas"):
            logs["data/lambda_mean"] = float(self.sampled_lambdas.mean())
            logs["data/lambda_std"] = float(self.sampled_lambdas.std())

        if isinstance(self.logger, WandbLogger):
            import wandb

            if hasattr(self, "sampled_lambdas"):
                logs["data/lambda_distrib"] = wandb.Histogram(self.sampled_lambdas.cpu().numpy())
            if hasattr(self, "sampled_collision_rewards"):
                logs["data/collision_reward_distrib"] = wandb.Histogram(self.sampled_collision_rewards.cpu().numpy())

        if self.reg_mode == "log_prob_direct":
            logs["data/total_human_samples"] = self.data.get("data/total_human_samples", 0)
            logs["data/unique_human_samples"] = self.data.get("data/unique_human_samples", 0)
            logs["data/perc_unique_human_samples"] = self.data.get("data/perc_unique_human_samples", 0)

        if torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                self.logger.log(logs, agent_steps)
                return logs
            else:
                return None

        self.logger.log(logs, agent_steps)
        return logs

    def close(self):
        self.vecenv.close()
        self.utilization.stop()
        model_path = self.save_checkpoint()
        run_id = self.logger.run_id
        path = os.path.join(self.config["data_dir"], f"{self.config['env']}_{run_id}.pt")
        shutil.copy(model_path, path)
        return path

    def save_checkpoint(self):
        if torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                return

        run_id = self.logger.run_id
        path = os.path.join(self.config["data_dir"], f"{self.config['env']}_{run_id}")
        if not os.path.exists(path):
            os.makedirs(path)

        model_name = f"model_{self.config['env']}_{self.epoch:06d}.pt"
        model_path = os.path.join(path, model_name)
        self._save_plr_buffer(out_dir=path)
        if os.path.exists(model_path):
            return model_path

        torch.save(
            {
                "model_state_dict": self.uncompiled_policy.state_dict(),
                "full_args": self.full_args,
            },
            model_path,
        )

        state = {
            "optimizer_state_dict": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "agent_step": self.global_step,
            "update": self.epoch,
            "model_name": model_name,
            "run_id": run_id,
        }
        state_path = os.path.join(path, "trainer_state.pt")
        torch.save(state, state_path + ".tmp")
        os.rename(state_path + ".tmp", state_path)
        if self.sil_js is not None:
            torch.save(self.sil_js.state_dict(), os.path.join(path, "sil_js_state.pt"))

        # Upload checkpoint to wandb
        if isinstance(self.logger, WandbLogger) and os.getenv("PUFFER_UPLOAD_MODELS", "1") == "1":
            import wandb

            artifact = wandb.Artifact(
                f"checkpoint-{run_id}-epoch{self.epoch:06d}",
                type="checkpoint",
                metadata={"epoch": self.epoch, "global_step": self.global_step},
            )
            artifact.add_file(model_path)
            artifact.add_file(state_path)
            self.logger.wandb.run.log_artifact(artifact)

        return model_path

    def _save_plr_buffer(self, plr_state=None, out_dir=None):
        if plr_state is None:
            plr_state = collect_train_plr_state(self.vecenv, self._plr_worker_states)
        if plr_state is None:
            return None
        if out_dir is None:
            out_dir = os.path.join(self.config["data_dir"], f"{self.config['env']}_{self.logger.run_id}")
        os.makedirs(out_dir, exist_ok=True)
        payload_epoch = self.epoch
        payload_step = self.global_step
        save_plr_state(
            os.path.join(out_dir, f"plr_state_{payload_epoch:06d}.npz"),
            plr_state,
            epoch=payload_epoch,
            global_step=payload_step,
        )
        latest = save_plr_state(
            os.path.join(out_dir, "plr_state.latest.npz"),
            plr_state,
            epoch=payload_epoch,
            global_step=payload_step,
        )
        stats = append_sampling_track(out_dir, plr_state, epoch=payload_epoch, global_step=payload_step)
        if stats:
            self.eval_stats.update(stats)
        return latest

    def _export_to_bin(self):
        """Export latest checkpoint to .bin for rendering."""
        model_dir = os.path.join(self.config["data_dir"], f"{self.config['env']}_{self.logger.run_id}")
        model_files = glob.glob(os.path.join(model_dir, "model_*.pt"))

        if not model_files:
            return None

        latest_cpt = max(model_files, key=os.path.getctime)
        bin_path = f"{model_dir}.bin"

        try:
            export_args = {"env_name": self.config["env"], "load_model_path": latest_cpt, **self.config}
            export(
                args=export_args,
                env_name=self.config["env"],
                vecenv=self.vecenv,
                policy=self.uncompiled_policy,
                path=bin_path,
                silent=True,
            )
            return bin_path
        except Exception as e:
            print(f"Failed to export model weights: {e}")
            return None

    def print_dashboard(self, clear=False, idx=[0], c1="[cyan]", c2="[white]", b1="[bright_cyan]", b2="[bright_white]"):
        config = self.config
        sps = dist_sum(self.sps, config["device"])
        agent_steps = dist_sum(self.global_step, config["device"])
        if torch.distributed.is_initialized():
            if torch.distributed.get_rank() != 0:
                return

        profile = self.profile
        console = Console()
        dashboard = Table(box=rich.box.ROUNDED, expand=True, show_header=False, border_style="bright_cyan")
        table = Table(box=None, expand=True, show_header=False)
        dashboard.add_row(table)

        table.add_column(justify="left", width=30)
        table.add_column(justify="center", width=12)
        table.add_column(justify="center", width=12)
        table.add_column(justify="center", width=13)
        table.add_column(justify="right", width=13)

        table.add_row(
            f"{b1}PufferLib {b2}3.0 {idx[0] * ' '}:blowfish:",
            f"{c1}CPU: {b2}{np.mean(self.utilization.cpu_util):.1f}{c2}%",
            f"{c1}GPU: {b2}{np.mean(self.utilization.gpu_util):.1f}{c2}%",
            f"{c1}DRAM: {b2}{np.mean(self.utilization.cpu_mem):.1f}{c2}%",
            f"{c1}VRAM: {b2}{np.mean(self.utilization.gpu_mem):.1f}{c2}%",
        )
        idx[0] = (idx[0] - 1) % 10

        s = Table(box=None, expand=True)
        remaining = "A hair past a freckle"
        if sps != 0:
            remaining = duration((config["total_timesteps"] - agent_steps) / sps, b2, c2)

        s.add_column(f"{c1}Summary", justify="left", vertical="top", width=10)
        s.add_column(f"{c1}Value", justify="right", vertical="top", width=14)
        s.add_row(f"{c2}Env", f"{b2}{config['env']}")
        s.add_row(f"{c2}Params", abbreviate(self.model_size, b2, c2))
        s.add_row(f"{c2}Steps", abbreviate(agent_steps, b2, c2))
        s.add_row(f"{c2}SPS", abbreviate(sps, b2, c2))
        s.add_row(f"{c2}Epoch", f"{b2}{self.epoch}")
        s.add_row(f"{c2}Uptime", duration(self.uptime, b2, c2))
        s.add_row(f"{c2}Remaining", remaining)

        delta = profile.eval["buffer"] + profile.train["buffer"]
        p = Table(box=None, expand=True, show_header=False)
        p.add_column(f"{c1}Performance", justify="left", width=10)
        p.add_column(f"{c1}Time", justify="right", width=8)
        p.add_column(f"{c1}%", justify="right", width=4)
        p.add_row(*fmt_perf("Evaluate", b1, delta, profile.eval, b2, c2))
        p.add_row(*fmt_perf("  Forward", c2, delta, profile.eval_forward, b2, c2))
        p.add_row(*fmt_perf("  Env", c2, delta, profile.env, b2, c2))
        p.add_row(*fmt_perf("  Copy", c2, delta, profile.eval_copy, b2, c2))
        p.add_row(*fmt_perf("  Misc", c2, delta, profile.eval_misc, b2, c2))
        p.add_row(*fmt_perf("Train", b1, delta, profile.train, b2, c2))
        p.add_row(*fmt_perf("  Forward", c2, delta, profile.train_forward, b2, c2))
        p.add_row(*fmt_perf("  Learn", c2, delta, profile.learn, b2, c2))
        p.add_row(*fmt_perf("  Copy", c2, delta, profile.train_copy, b2, c2))
        p.add_row(*fmt_perf("  Misc", c2, delta, profile.train_misc, b2, c2))

        l = Table(
            box=None,
            expand=True,
        )
        l.add_column(f"{c1}Losses", justify="left", width=16)
        l.add_column(f"{c1}Value", justify="right", width=8)
        for metric, value in self.losses.items():
            l.add_row(f"{c2}{metric}", f"{b2}{value:.3f}")

        monitor = Table(box=None, expand=True, pad_edge=False)
        monitor.add_row(s, p, l)
        dashboard.add_row(monitor)

        table = Table(box=None, expand=True, pad_edge=False)
        dashboard.add_row(table)
        left = Table(box=None, expand=True)
        right = Table(box=None, expand=True)
        table.add_row(left, right)
        left.add_column(f"{c1}User Stats", justify="left", width=20)
        left.add_column(f"{c1}Value", justify="right", width=10)
        right.add_column(f"{c1}User Stats", justify="left", width=20)
        right.add_column(f"{c1}Value", justify="right", width=10)
        i = 0

        if self.stats:
            self.last_stats = self.stats

        for metric, value in (self.stats or self.last_stats).items():
            try:  # Discard non-numeric values
                int(value)
            except:
                continue

            u = left if i % 2 == 0 else right
            u.add_row(f"{c2}{metric}", f"{b2}{value:.3f}")
            i += 1
            if i == 30:
                break

        if clear:
            console.clear()

        with console.capture() as capture:
            console.print(dashboard)

        print("\033[0;0H" + capture.get())


def compute_puff_advantage(
    values, rewards, terminals, ratio, advantages, gamma, gae_lambda, vtrace_rho_clip, vtrace_c_clip
):
    """CUDA kernel for puffer advantage with automatic CPU fallback. You need
    nvcc (in cuda-dev-tools or in a cuda-dev docker base) for PufferLib to
    compile the fast version."""

    device = values.device
    if not ADVANTAGE_CUDA:
        values = values.cpu()
        rewards = rewards.cpu()
        terminals = terminals.cpu()
        ratio = ratio.cpu()
        advantages = advantages.cpu()

    torch.ops.pufferlib.compute_puff_advantage(
        values, rewards, terminals, ratio, advantages, gamma, gae_lambda, vtrace_rho_clip, vtrace_c_clip
    )

    if not ADVANTAGE_CUDA:
        return advantages.to(device)

    return advantages


def abbreviate(num, b2, c2):
    if num < 1e3:
        return str(num)
    elif num < 1e6:
        return f"{num / 1e3:.1f}K"
    elif num < 1e9:
        return f"{num / 1e6:.1f}M"
    elif num < 1e12:
        return f"{num / 1e9:.1f}B"
    else:
        return f"{num / 1e12:.2f}T"


def duration(seconds, b2, c2):
    if seconds < 0:
        return f"{b2}0{c2}s"
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{b2}{h}{c2}h {b2}{m}{c2}m {b2}{s}{c2}s" if h else f"{b2}{m}{c2}m {b2}{s}{c2}s" if m else f"{b2}{s}{c2}s"


def fmt_perf(name, color, delta_ref, prof, b2, c2):
    percent = 0 if delta_ref == 0 else int(100 * prof["buffer"] / delta_ref - 1e-5)
    return f"{color}{name}", duration(prof["elapsed"], b2, c2), f"{b2}{percent:2d}{c2}%"


def dist_sum(value, device):
    if not torch.distributed.is_initialized():
        return value

    tensor = torch.tensor(value, device=device)
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
    return tensor.item()


def dist_mean(value, device):
    if not torch.distributed.is_initialized():
        return value

    return dist_sum(value, device) / torch.distributed.get_world_size()


class Profile:
    def __init__(self, frequency=5):
        self.profiles = defaultdict(lambda: defaultdict(float))
        self.frequency = frequency
        self.stack = []

    def __iter__(self):
        return iter(self.profiles.items())

    def __getattr__(self, name):
        return self.profiles[name]

    def __call__(self, name, epoch, nest=False):
        if epoch % self.frequency != 0:
            return

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        tick = time.time()
        if len(self.stack) != 0 and not nest:
            self.pop(tick)

        self.stack.append(name)
        self.profiles[name]["start"] = tick

    def pop(self, end):
        profile = self.profiles[self.stack.pop()]
        delta = end - profile["start"]
        profile["elapsed"] += delta
        profile["delta"] += delta

    def end(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        end = time.time()
        for i in range(len(self.stack)):
            self.pop(end)

    def clear(self):
        for prof in self.profiles.values():
            if prof["delta"] > 0:
                prof["buffer"] = prof["delta"]
                prof["delta"] = 0


class Utilization(Thread):
    def __init__(self, delay=1, maxlen=20):
        super().__init__()
        self.cpu_mem = deque([0], maxlen=maxlen)
        self.cpu_util = deque([0], maxlen=maxlen)
        self.gpu_util = deque([0], maxlen=maxlen)
        self.gpu_mem = deque([0], maxlen=maxlen)
        self.stopped = False
        self.delay = delay
        self.start()

    def run(self):
        while not self.stopped:
            self.cpu_util.append(100 * psutil.cpu_percent() / psutil.cpu_count())
            mem = psutil.virtual_memory()
            self.cpu_mem.append(100 * mem.active / mem.total)
            if torch.cuda.is_available():
                # Monitoring in distributed crashes nvml
                if torch.distributed.is_initialized():
                    time.sleep(self.delay)
                    continue

                self.gpu_util.append(torch.cuda.utilization())
                free, total = torch.cuda.mem_get_info()
                self.gpu_mem.append(100 * (total - free) / total)
            else:
                self.gpu_util.append(0)
                self.gpu_mem.append(0)

            time.sleep(self.delay)

    def stop(self):
        self.stopped = True


def downsample(arr, m):
    if len(arr) < m:
        return arr

    if m == 0:
        return [arr[-1]]

    last = arr[-1]
    arr = arr[:-1]
    arr = np.array(arr)
    n = len(arr)
    n = (n // m) * m
    arr = arr[-n:]
    downsampled = arr.reshape(m, -1).mean(axis=1)
    return np.concatenate([downsampled, [last]])


class NoLogger:
    def __init__(self, args):
        self.run_id = str(int(100 * time.time()))

    def log(self, logs, step):
        pass

    def close(self, model_path):
        pass


class NeptuneLogger:
    def __init__(self, args, load_id=None, mode="async"):
        import neptune as nept

        neptune_name = args["neptune_name"]
        neptune_project = args["neptune_project"]
        neptune = nept.init_run(
            project=f"{neptune_name}/{neptune_project}",
            capture_hardware_metrics=False,
            capture_stdout=False,
            capture_stderr=False,
            capture_traceback=False,
            with_id=load_id,
            mode=mode,
            tags=[args["tag"]] if args["tag"] is not None else [],
        )
        self.run_id = neptune._sys_id
        self.neptune = neptune
        for k, v in pufferlib.unroll_nested_dict(args):
            neptune[k].append(v)

    def log(self, logs, step):
        for k, v in logs.items():
            self.neptune[k].append(v, step=step)

    def close(self, model_path):
        self.neptune["model"].track_files(model_path)
        self.neptune.stop()

    def download(self):
        self.neptune["model"].download(destination="artifacts")
        return f"artifacts/{self.run_id}.pt"


class WandbLogger:
    def __init__(self, args, load_id=None, resume="allow"):
        import wandb

        run_name = args.get("wandb_run_name", None)
        # wandb 0.30 moved this off wandb.util
        generate_id = getattr(wandb.util, "generate_id", None)
        if generate_id is None:
            from wandb.sdk.lib.runid import generate_id
        wandb.init(
            id=load_id or generate_id(),
            name=run_name,
            project=args["wandb_project"],
            group=args["wandb_group"],
            allow_val_change=True,
            save_code=False,
            resume=resume,
            config=args,
            tags=[args["tag"]] if args["tag"] is not None else [],
        )
        self.wandb = wandb
        self.run_id = wandb.run.id

    def log(self, logs, step):
        self.wandb.log(logs, step=step)

    def close(self, model_path):
        if os.getenv("PUFFER_UPLOAD_MODELS", "1") != "1":
            self.wandb.finish()
            return
        artifact = self.wandb.Artifact(self.run_id, type="model")
        artifact.add_file(model_path)
        self.wandb.run.log_artifact(artifact)
        self.wandb.finish()

    def download(self):
        artifact = self.wandb.use_artifact(f"{self.run_id}:latest")
        data_dir = artifact.download()
        model_file = max(os.listdir(data_dir))
        return f"{data_dir}/{model_file}"


def _resume_trainer(pufferl, state_path):
    """Continue a run from trainer_state.pt. The policy weights are already loaded."""
    device = pufferl.config["device"]
    state = torch.load(state_path, map_location=device, weights_only=False)
    pufferl.optimizer.load_state_dict(state["optimizer_state_dict"])
    pufferl.global_step = int(state["global_step"])
    pufferl.epoch = int(state["update"])
    pufferl.last_log_step = pufferl.global_step
    if pufferl.config.get("anneal_lr"):
        for _ in range(pufferl.epoch):
            pufferl.scheduler.step()
    print(
        f"resumed at epoch {pufferl.epoch} step {pufferl.global_step} from {state_path}",
        flush=True,
    )


def train(env_name, args=None, vecenv=None, policy=None, logger=None):
    args = args or load_config(env_name)
    if env_name == "puffer_drive" and args["train"].get("seed") is not None:
        seed = int(args["train"]["seed"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    # Assume TorchRun DDP is used if LOCAL_RANK is set
    if "LOCAL_RANK" in os.environ:
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        print("World size", world_size)
        master_addr = os.environ.get("MASTER_ADDR", "localhost")
        master_port = os.environ.get("MASTER_PORT", "29500")
        local_rank = int(os.environ["LOCAL_RANK"])
        print(f"rank: {local_rank}, MASTER_ADDR={master_addr}, MASTER_PORT={master_port}")
        torch.cuda.set_device(local_rank)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(local_rank)

    if args["rnn_name"] is None:
        args["env"]["uses_memory"] = False
        args["env"]["memory_size"] = 0
    else:
        args["env"]["uses_memory"] = True
        args["env"]["memory_size"] = args["train"]["rollout_horizon"]

    prepared = env_name == "puffer_drive" and os.path.isfile(
        os.path.join(args["env"]["map_dir"], "drive_manifest.json")
    )
    if env_name == "puffer_drive" and not prepared and not args["env"].get("fail_cars_path"):
        path = os.getenv("FAIL_CARS_PATH") or os.path.join(args["train"]["data_dir"], "fail_cars.npz")
        if os.path.isfile(path):
            args["env"]["fail_cars_path"] = path
        elif os.getenv("FAIL_CARS_PATH"):
            raise FileNotFoundError(path)
    vecenv = vecenv or load_env(env_name, args)
    policy = policy or load_policy(args, vecenv, env_name)

    if "LOCAL_RANK" in os.environ:
        args["train"]["device"] = torch.cuda.current_device()
        torch.distributed.init_process_group(backend="nccl", world_size=world_size)
        policy = policy.to(local_rank)
        model = torch.nn.parallel.DistributedDataParallel(policy, device_ids=[local_rank], output_device=local_rank)
        if hasattr(policy, "lstm"):
            # model.lstm = policy.lstm
            model.hidden_size = policy.hidden_size

        model.forward_eval = policy.forward_eval
        policy = model.to(local_rank)

    if args["neptune"]:
        logger = NeptuneLogger(args)
    elif args["wandb"]:
        logger = WandbLogger(args)

    train_config = dict(**args["train"], env=env_name, eval=args.get("eval", {}))
    pufferl = PuffeRL(train_config, vecenv, policy, logger, full_args=args)
    resume_state = os.environ.get("PUFFER_RESUME_STATE", "")
    if resume_state:
        _resume_trainer(pufferl, resume_state)

    all_logs = []
    while pufferl.global_step < train_config["total_timesteps"]:
        if train_config["device"] == "cuda":
            torch.compiler.cudagraph_mark_step_begin()
        pufferl.evaluate()
        if train_config["device"] == "cuda":
            torch.compiler.cudagraph_mark_step_begin()
        logs = pufferl.train()

        if logs is not None:
            if pufferl.global_step > 0.20 * train_config["total_timesteps"]:
                all_logs = [logs]

    # Final eval. You can reset the env here, but depending on
    # your env, this can skew data (i.e. you only collect the shortest
    # rollouts within a fixed number of epochs)
    i = 0
    stats = {}
    while i < 32 or not stats:
        stats = pufferl.evaluate()
        i += 1

    logs = pufferl.mean_and_log()
    if logs is not None:
        all_logs.append(logs)

    pufferl.print_dashboard()
    model_path = pufferl.close()
    pufferl.logger.close(model_path)
    return all_logs


def eval(env_name, args=None, vecenv=None, policy=None):
    """Evaluate a policy."""

    args = args or load_config(env_name)
    args["env"]["termination_mode"] = 0

    wosac_enabled = args["eval"]["wosac_realism_eval"]

    if wosac_enabled:
        args["env"]["map_dir"] = args["eval"]["map_dir"]
        dataset_name = args["env"]["map_dir"].split("/")[-1]

        print(f"Running WOSAC realism evaluation with {dataset_name} dataset.\n")
        from pufferlib.ocean.benchmark.evaluator import WOSACEvaluator

        backend = args["eval"]["backend"]
        assert backend == "PufferEnv" or not wosac_enabled, "WOSAC evaluation only supports PufferEnv backend."

        # Configure environment for WOSAC
        args["vec"] = dict(backend=backend, num_envs=1)
        args["env"]["init_mode"] = args["eval"]["wosac_init_mode"]
        args["env"]["control_mode"] = args["eval"]["wosac_control_mode"]
        args["env"]["init_steps"] = args["eval"]["wosac_init_steps"]
        args["env"]["goal_behavior"] = args["eval"]["wosac_goal_behavior"]
        args["env"]["goal_radius"] = args["eval"]["wosac_goal_radius"]

        # Batch size configuration
        num_scenes_per_batch = args["eval"]["wosac_batch_size"]
        args["env"]["num_agents"] = num_scenes_per_batch * 10
        args["env"]["num_maps"] = args["eval"]["wosac_scenario_pool_size"]

        # Create environment and policy
        vecenv = vecenv or load_env(env_name, args)
        policy = policy or load_policy(args, vecenv, env_name)

        # Make eval class instance
        evaluator = WOSACEvaluator(args)

        # Obtain scores
        df_results = evaluator.evaluate(args, vecenv, policy)

        # Average results over scenarios
        results_dict = df_results.mean().to_dict()
        results_dict["total_num_agents"] = df_results["num_agents_per_scene"].sum()
        results_dict["total_unique_scenarios"] = df_results.index.unique().shape[0]
        results_dict["realism_meta_score_std"] = df_results["realism_meta_score"].std()
        results_dict = {k: v.item() if hasattr(v, "item") else v for k, v in results_dict.items()}

        import json

        print("\nWOSAC_METRICS_START")
        print(json.dumps(results_dict))
        print("WOSAC_METRICS_END")
        vecenv.close()
        return results_dict

    else:  # Standard evaluation: Render
        backend = args["vec"]["backend"]
        if backend != "PufferEnv":
            backend = "Serial"

        args["vec"] = dict(backend=backend, num_envs=1)

        # Create environment and policy
        vecenv = vecenv or load_env(env_name, args)
        policy = policy or load_policy(args, vecenv, env_name)

        # Reset environment
        ob, info = vecenv.reset()
        driver = vecenv.driver_env
        num_agents = vecenv.observation_space.shape[0]
        device = args["train"]["device"]

        state = {}
        if args["train"]["use_rnn"]:
            state = dict(
                lstm_h=torch.zeros(num_agents, policy.hidden_size, device=device),
                lstm_c=torch.zeros(num_agents, policy.hidden_size, device=device),
            )

        if driver.render_mode == 1:
            max_frames = 91
            frame_count = 0

        while True:
            driver.render(env_id=0)

            with torch.no_grad():
                ob = torch.as_tensor(ob).to(device)
                logits, value = policy.forward_eval(ob, state)

                action, logprob, _ = pufferlib.pytorch.sample_logits(logits)

                action = action.cpu().numpy().reshape(vecenv.action_space.shape)

            if isinstance(logits, torch.distributions.Normal):
                action = np.clip(action, vecenv.action_space.low, vecenv.action_space.high)

            obs, reward, terminal, truncated, info = vecenv.step(action)

            if driver.render_mode == 1:
                frame_count += 1
                if frame_count >= max_frames or terminal.all() or truncated.all():
                    break

        vecenv.close()


def verify(env_name, args=None, vecenv=None):
    """Verify human demonstrations or BC policy behavior."""

    args = args or load_config(env_name)
    args["env"]["termination_mode"] = 0

    # Determine verification mode: "bc_policy", "expert_replay", or "inferred_expert_actions"
    verify_mode = "inferred_expert_actions"  # args.get("verify_mode", "inferred_expert_actions")

    if verify_mode == "bc_policy":
        # BC policy controls all agents directly
        args["env"]["control_mode"] = "control_agents"
        args["env"]["reg_mode"] = "kl_anchor"  # Needed to trigger BC loading
        args["env"]["control_mode"] = "control_agents"
        args["env"]["fix_lambdas"] = True
        args["env"]["fix_rewards"] = True
        args["env"]["lambda_value"] = 0.0
        args["env"]["reward_vehicle_collision"] = -1.0
        args["env"]["reward_offroad_collision"] = -1.0
        args["env"]["reward_goal"] = 1.0
    else:
        # Options: "expert_replay", "inferred_expert_actions"
        args["env"]["control_mode"] = verify_mode

    backend = args["vec"]["backend"]
    if backend != "PufferEnv":
        backend = "Serial"

    args["vec"] = dict(backend=backend, num_envs=1)

    vecenv = vecenv or load_env(env_name, args)

    ob, info = vecenv.reset()
    driver = vecenv.driver_env

    if verify_mode == "bc_policy":
        # Load BC policy via the existing regularization strategy
        device = args["train"]["device"]
        bc_policy, _ = driver._init_regularization_strategy(device=device)
        if bc_policy is None:
            raise RuntimeError(
                "Failed to load BC policy. Ensure anchor_cpt_path is set and a trained BC checkpoint exists."
            )
        bc_policy.eval()
    else:
        # Populate inferred trajectory arrays for visualization
        driver._prepare_human_data()

    device = args["train"]["device"]

    if driver.render_mode == 1:
        max_frames = 91
        frame_count = 0

        while True:
            driver.render(draw_traces=True)

            if verify_mode == "bc_policy":
                with torch.no_grad():
                    ob_tensor = torch.as_tensor(ob).to(device)
                    logits_list = bc_policy.get_action_dist_logits(ob_tensor)

                    if len(logits_list) == 1:
                        # Joint action space (classic dynamics)
                        action = torch.argmax(logits_list[0], dim=-1, keepdim=True)
                    else:
                        # Multi-head (delta_local)
                        action = torch.stack([torch.argmax(l, dim=-1) for l in logits_list], dim=-1)

                    action = action.cpu().numpy().reshape(vecenv.action_space.shape)
            else:
                # Expert replay / inferred expert actions: env handles actions internally, just need a shape
                action = vecenv.action_space.sample()

            ob, reward, done, truncated, info = vecenv.step(action)

            if driver.render_mode == 1:
                frame_count += 1
                if frame_count >= max_frames or done.all() or truncated.all():
                    break

    vecenv.close()


def sweep(args=None, env_name=None):
    args = args or load_config(env_name)
    if not args["wandb"] and not args["neptune"]:
        raise pufferlib.APIUsageError("Sweeps require either wandb or neptune")

    method = args["sweep"].pop("method")
    try:
        sweep_cls = getattr(pufferlib.sweep, method)
    except:
        raise pufferlib.APIUsageError(f"Invalid sweep method {method}. See pufferlib.sweep")

    sweep = sweep_cls(args["sweep"])
    points_per_run = args["sweep"]["downsample"]
    target_key = f"{args['sweep']['metric']}"
    last_n = 5  # Points to use

    for i in range(args["max_runs"]):
        seed = 42
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        sweep.suggest(args)

        total_timesteps = args["train"]["total_timesteps"]
        all_logs = train(env_name, args=args)
        all_logs = [e for e in all_logs if target_key in e]
        scores = downsample([log[target_key] for log in all_logs][-last_n:], points_per_run)
        costs = downsample([log["uptime"] for log in all_logs], points_per_run)
        timesteps = downsample([log["agent_steps"] for log in all_logs], points_per_run)

        if len(scores) > 0:
            print(f"Run {i + 1} | {target_key} avg: {np.mean(scores):.4f}")
        for score, cost, timestep in zip(scores, costs, timesteps):
            args["train"]["total_timesteps"] = timestep
            sweep.observe(args, score, cost)

        # Prevent logging final eval steps as training steps
        args["train"]["total_timesteps"] = total_timesteps


def controlled_exp(env_name, args=None):
    """Run experiments with all combinations of specified parameter values."""
    import itertools
    from copy import deepcopy

    args = args or load_config(env_name)
    if not args["wandb"] and not args["neptune"]:
        raise pufferlib.APIUsageError("Targeted experiments require either wandb or neptune")

    if "controlled_exp" not in args:
        raise pufferlib.APIUsageError("No [controlled_exp.*] sections found in config")

    # Extract parameters from controlled_exp namespace
    params = {}
    for section, section_config in args["controlled_exp"].items():
        if isinstance(section_config, dict):
            for param, param_config in section_config.items():
                if isinstance(param_config, dict) and "values" in param_config:
                    processed_values = []
                    for val in param_config["values"]:
                        if isinstance(val, str) and val == "None":
                            processed_values.append(None)
                        else:
                            processed_values.append(val)
                    params[f"{section}.{param}"] = processed_values

    if not params:
        raise pufferlib.APIUsageError("No parameters with 'values' lists found in [controlled_exp.*] sections")

    keys = list(params.keys())
    combinations = list(itertools.product(*[params[k] for k in keys]))

    print(f"Running a total of {len(combinations)} experiments with parameters: {keys}")

    for i, combo in enumerate(combinations, 1):
        exp_args = deepcopy(args)

        for key, value in zip(keys, combo):
            section, param = key.split(".")
            exp_args[section][param] = value

        # Create descriptive name (exclude map_dir)
        run_name_parts = []
        for key, value in zip(keys, combo):
            param_name = key.split(".")[-1]
            if param_name == "map_dir":
                continue
            if value is None:
                value_str = "None"
            elif isinstance(value, bool):
                value_str = str(value)
            elif isinstance(value, (int, float)):
                value_str = str(value)
            else:
                value_str = str(value)
            run_name_parts.append(f"{param_name}={value_str}")

        exp_name = "_".join(run_name_parts)
        exp_args["wandb_run_name"] = f"{exp_name}"

        print(f"\nExperiment {i}/{len(combinations)}: {dict(zip(keys, combo))}")

        train(env_name, args=exp_args)

    print(f"\n✓ Completed all {len(combinations)} experiments")


def sanity(env_name, args=None):
    args = args or load_config(env_name)
    base_dir = Path(__file__).resolve().parent / "resources" / "drive" / "sanity"
    json_dir = base_dir / "sanity_jsons"
    binary_dir = base_dir / "sanity_binaries"

    available_maps = {p.stem: p for p in json_dir.glob("*.json")}
    selected = args.get("sanity_maps")
    if isinstance(selected, str):
        selected = [selected]

    if selected:
        missing = [name for name in selected if name not in available_maps]
        if missing:
            raise pufferlib.APIUsageError(f"Unknown sanity maps: {', '.join(sorted(missing))}")
        chosen = [(name, available_maps[name]) for name in selected]
    else:
        chosen = sorted(available_maps.items())

    if not chosen:
        raise pufferlib.APIUsageError(f"No sanity maps found in {json_dir}")

    from pufferlib.ocean.drive.drive import load_map

    binary_dir.mkdir(parents=True, exist_ok=True)
    binaries = []
    for idx, (name, json_path) in enumerate(chosen):
        output_path = binary_dir / f"{name}.bin"
        load_map(str(json_path), idx, str(output_path))
        binaries.append((name, output_path))

    runs = []
    for name, binary in binaries:
        map_zero = binary_dir / "map_000.bin"
        shutil.copy2(binary, map_zero)

        run_args = {
            **args,
            "env": {**args["env"], "num_maps": 1, "map_dir": str(binary_dir)},
            "train": {**args["train"], "render_map": str(map_zero)},
        }
        if run_args.get("wandb"):
            run_args["wandb_name"] = name

        print(f"Running sanity map '{name}' from {binary.name}")
        run_logs = train(env_name=env_name, args=run_args)
        runs.append({"map": name, "logs": run_logs})

    print("Sanity checklist:")
    for entry in runs:
        name = entry["map"]
        logs = entry.get("logs") or []
        final = logs[-1] if logs else {}
        score = final.get("environment/score")
        if score is None:
            status = "unknown (no score)"
        elif score >= 0.95:
            status = "✅ Solved"
        else:
            status = "❌ unsolved"
        print(f" - {name}: {status} (score={score})")

    return runs


def profile(args=None, env_name=None, vecenv=None, policy=None):
    args = load_config()
    vecenv = vecenv or load_env(env_name, args)
    policy = policy or load_policy(args, vecenv)

    train_config = dict(**args["train"], env=args["env_name"], tag=args["tag"])
    pufferl = PuffeRL(train_config, vecenv, policy, neptune=args["neptune"], wandb=args["wandb"])

    from torch.profiler import profile, record_function, ProfilerActivity

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        with record_function("model_inference"):
            for _ in range(10):
                pufferl.evaluate()
                pufferl.train()

    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
    prof.export_chrome_trace("trace.json")


def export(args=None, env_name=None, vecenv=None, policy=None, path=None, silent=False):
    args = args or load_config(env_name)
    vecenv = vecenv or load_env(env_name, args)
    policy = policy or load_policy(args, vecenv)

    weights = []
    for name, param in policy.named_parameters():
        weights.append(param.data.cpu().numpy().flatten())
        if not silent:
            print(name, param.shape, param.data.cpu().numpy().ravel()[0])

    weights = np.concatenate(weights)
    if path is None:
        path = f"pufferlib/resources/drive/{args['env_name']}_weights.bin"

    weights.tofile(path)

    if not silent:
        print(f"Saved {len(weights)} weights to {path}")


def autotune(args=None, env_name=None, vecenv=None, policy=None):
    package = args["package"]
    module_name = "pufferlib.ocean" if package == "ocean" else f"pufferlib.environments.{package}"
    env_module = importlib.import_module(module_name)
    env_name = args["env_name"]
    make_env = env_module.env_creator(env_name)
    pufferlib.vector.autotune(make_env, batch_size=args["train"]["env_batch_size"])


def load_env(env_name, args):
    package = args["package"]
    module_name = "pufferlib.ocean" if package == "ocean" else f"pufferlib.environments.{package}"
    env_module = importlib.import_module(module_name)
    make_env = env_module.env_creator(env_name)
    return pufferlib.vector.make(make_env, env_kwargs=args["env"], **args["vec"])


def _load_state_dict(checkpoint, device):
    """Handle both bare state dicts and new checkpoint dicts."""
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    return {k.replace("module.", ""): v for k, v in state_dict.items()}


def load_policy(args, vecenv, env_name=""):
    package = args["package"]
    module_name = "pufferlib.ocean" if package == "ocean" else f"pufferlib.environments.{package}"
    env_module = importlib.import_module(module_name)

    device = args["train"]["device"]
    policy_cls = getattr(env_module.torch, args["policy_name"])
    policy = policy_cls(vecenv.driver_env, **args["policy"])

    rnn_name = args["rnn_name"]
    if rnn_name is not None:
        rnn_cls = getattr(env_module.torch, args["rnn_name"])
        policy = rnn_cls(vecenv.driver_env, policy, **args["rnn"])

    policy = policy.to(device)

    load_id = args["load_id"]
    if load_id is not None:
        if args["neptune"]:
            load_path = NeptuneLogger(args, load_id, mode="read-only").download()
        elif args["wandb"]:
            load_path = WandbLogger(args, load_id).download()
        else:
            raise pufferlib.APIUsageError("No run id provided for eval")
    else:
        load_path = args["load_model_path"]
    if load_path == "latest":
        load_path = max(glob.glob(f"experiments/{env_name}*.pt"), key=os.path.getctime)

    if load_path is not None:
        checkpoint = torch.load(load_path, map_location=device, weights_only=False)
        policy.load_state_dict(_load_state_dict(checkpoint, device))

    return policy


def load_config(env_name, config_dir=None):
    parser = argparse.ArgumentParser(
        description=f":blowfish: PufferLib [bright_cyan]{pufferlib.__version__}[/]"
        " demo options. Shows valid args for your env and policy",
        formatter_class=RichHelpFormatter,
        add_help=False,
    )
    parser.add_argument("--load-model-path", type=str, default=None, help="Path to a pretrained checkpoint")
    parser.add_argument(
        "--load-id", type=str, default=None, help="Kickstart/eval from from a finished Wandb/Neptune run"
    )
    parser.add_argument(
        "--render-mode", type=str, default="auto", choices=["auto", "human", "ansi", "rgb_array", "raylib", "None"]
    )
    parser.add_argument("--save-frames", type=int, default=0)
    parser.add_argument("--gif-path", type=str, default="eval.gif")
    parser.add_argument("--fps", type=float, default=15)
    parser.add_argument("--max-runs", type=int, default=200, help="Max number of sweep runs")
    parser.add_argument("--wandb", action="store_true", help="Use wandb for logging")
    parser.add_argument("--wandb-project", type=str, default="pufferlib")
    parser.add_argument("--wandb-group", type=str, default="debug")
    parser.add_argument("--neptune", action="store_true", help="Use neptune for logging")
    parser.add_argument("--neptune-name", type=str, default="pufferai")
    parser.add_argument("--neptune-project", type=str, default="ablations")
    parser.add_argument("--local-rank", type=int, default=0, help="Used by torchrun for DDP")
    parser.add_argument("--tag", type=str, default=None, help="Tag for experiment")
    parser.add_argument("--sanity-maps", nargs="*", default=None, help="Optional list of sanity map base names to run")
    args = parser.parse_known_args()[0]

    if config_dir is None:
        puffer_dir = os.path.dirname(os.path.realpath(__file__))
    else:
        print("Using custom config dir:", config_dir)
        puffer_dir = config_dir

    # Load defaults and config
    puffer_config_dir = os.path.join(puffer_dir, "config/**/*.ini")
    puffer_default_config = os.path.join(puffer_dir, "config/default.ini")
    if env_name == "default":
        p = configparser.ConfigParser()
        p.read(puffer_default_config)
    else:
        for path in glob.glob(puffer_config_dir, recursive=True):
            p = configparser.ConfigParser()
            p.read([puffer_default_config, path])
            if env_name in p["base"]["env_name"].split():
                break
        else:
            raise pufferlib.APIUsageError("No config for env_name {}".format(env_name))

    # Dynamic help menu from config
    def puffer_type(value):
        try:
            return ast.literal_eval(value)
        except:
            return value

    for section in p.sections():
        for key in p[section]:
            fmt = f"--{key}" if section == "base" else f"--{section}.{key}"
            parser.add_argument(fmt.replace("_", "-"), default=puffer_type(p[section][key]), type=puffer_type)

    parser.add_argument(
        "-h", "--help", default=argparse.SUPPRESS, action="help", help="Show this help message and exit"
    )

    # Unpack to nested dict
    parsed = vars(parser.parse_args())
    args = defaultdict(dict)
    for key, value in parsed.items():
        next = args
        for subkey in key.split("."):
            prev = next
            next = next.setdefault(subkey, {})

        prev[subkey] = value

    args["train"]["use_rnn"] = args["rnn_name"] is not None
    return args


def main():
    err = "Usage: puffer [train, eval, sweep, controlled_exp, autotune, profile, export, sanity] [env_name] [optional args]. --help for more info"
    if len(sys.argv) < 3:
        raise pufferlib.APIUsageError(err)

    mode = sys.argv.pop(1)
    env_name = sys.argv.pop(1)
    if mode == "train":
        train(env_name=env_name)
    elif mode == "eval":
        eval(env_name=env_name)
    elif mode == "verify":
        verify(env_name=env_name)
    elif mode == "sweep":
        sweep(env_name=env_name)
    elif mode == "controlled_exp":
        controlled_exp(env_name=env_name)
    elif mode == "autotune":
        autotune(env_name=env_name)
    elif mode == "profile":
        profile(env_name=env_name)
    elif mode == "export":
        export(env_name=env_name)
    elif mode == "sanity":
        sanity(env_name=env_name)
    else:
        raise pufferlib.APIUsageError(err)


if __name__ == "__main__":
    main()
