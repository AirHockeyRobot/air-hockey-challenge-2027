"""Shared action, observation and reward configuration for PPO training.

The training tasks adapt the single-robot challenge tasks for PPO.

* action: six incremental joint accelerations in [-30, 30], integrated every 20 ms into a planned position and
  velocity target (``PPOAdapter.advance``), the seventh joint target is zero;
* observation: 37-D (``ppo_observation``) built from the public robot-frame observation and the planned state;
* fatal constraints: if the public joint positions/velocities violate a constraint, the reward becomes minus the sum
  of the largest violations of each constraint and the episode ends;
* episodes of at most 500 steps, with automatic resets.

Everything else (physics, position controller, reset distribution, terminations) is the task of
``air_hockey_challenge.environments.tasks``; the training config is that config with these pieces replaced.
Import this module only where MJLab is available; ``modified_envs/__init__`` stays free of it.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import types
from typing import Callable

import torch

from air_hockey_challenge.constraints.constraints import constraint_values
from air_hockey_challenge.environments.tasks.env_hitting_single import hit_single_observation
from air_hockey_challenge.environments.position_control import (
    JointTrajectoryAction,
    JointTrajectoryActionCfg,
)
from air_hockey_challenge.environments.mjlab import AIR_HOCKEY_ENTITY_NAME
from baseline.ppo_baseline_agent.modified_envs.env_base import PPOAdapter, PPOAdapterState
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import time_out
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import (
    MjlabOnPolicyRunner,
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    RslRlVecEnvWrapper,
)

EPISODE_LENGTH_S = 10.0  # 500 policy steps
ACTION_LIMIT = 30.0
_ADAPTER = PPOAdapter()


@dataclass(kw_only=True)
class PPOJointTrajectoryActionCfg(JointTrajectoryActionCfg):
    """Six-dimensional PPO action on top of the position controller."""

    def build(self, env) -> "PPOJointTrajectoryAction":
        return PPOJointTrajectoryAction(self, env)


class PPOJointTrajectoryAction(JointTrajectoryAction):
    """6-D action ``a`` -> planned (pos, vel) targets -> interpolation, PID and universal-joint control."""

    adapter = _ADAPTER

    def __init__(self, cfg: PPOJointTrajectoryActionCfg, env):
        super().__init__(cfg, env)
        q = self._entity.data.joint_pos[:, self._robot_ids[:6]]
        self.ppo_state = self._fresh_state(q)

    @property
    def action_dim(self) -> int:
        return 6

    @staticmethod
    def _fresh_state(q: torch.Tensor) -> PPOAdapterState:
        pos = q.clone()
        return PPOAdapterState(pos, torch.zeros_like(pos), torch.zeros_like(pos), _ADAPTER._fk(pos))

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape != (self.num_envs, 6):
            raise ValueError(f"expected actions shaped {(self.num_envs, 6)}, got {tuple(actions.shape)}")
        self._raw_actions[:] = actions
        # The policy action is clipped to its bounds before stepping the environment.
        clipped = actions.clamp(-ACTION_LIMIT, ACTION_LIMIT).to(self.ppo_state.interp_pos.dtype)
        self.ppo_state, targets = self.adapter.advance(self.ppo_state, clipped)
        self._controller.process_actions(targets.reshape(self.num_envs, 14))

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        mask[env_ids] = True
        fresh = self._fresh_state(self._entity.data.joint_pos[:, self._robot_ids[:6]])
        self.ppo_state = PPOAdapterState(*(
            torch.where(mask[:, None], getattr(fresh, f.name), getattr(self.ppo_state, f.name))
            for f in fields(fresh)))


class ppo_observation:
    """37-D policy observation: public robot-frame observation plus the planned state (``EnvBase.modify_obs``)."""

    def __init__(self, cfg, env):
        del cfg
        self.public = hit_single_observation(types.SimpleNamespace(params={"robot_frame": True}), env)

    def __call__(self, env, **_) -> torch.Tensor:
        public = self.public(env, True)
        state = env.action_manager.get_term("joint_trajectory").ppo_state
        return torch.cat((public[:, :2], public[:, 3:5], public[:, 6:12], public[:, 13:19],
                          state.interp_pos, state.interp_vel, state.last_acceleration, state.planned_world_pos), dim=-1)


def ppo_fatal_penalty(env) -> torch.Tensor:
    """Minus the sum of the largest positive violation of each constraint (``EnvBase.check_fatal``)."""
    arena = env.scene[AIR_HOCKEY_ENTITY_NAME]
    term = env.action_manager.get_term("joint_trajectory")
    q = arena.data.joint_pos[:, term._robot_ids]
    values = constraint_values(q, term.filtered_joint_velocity)
    total = torch.zeros(env.num_envs, dtype=q.dtype, device=env.device)
    for name in ("joint_pos_constr", "joint_vel_constr", "ee_constr", "link_constr"):
        largest = values[name].amax(dim=-1)
        total = total + torch.where(largest > 0.0, largest, torch.zeros_like(largest))
    return -total


def ppo_fatal(env) -> torch.Tensor:
    """Termination term; also caches the penalty for the reward (terminations are computed before rewards)."""
    env._ppo_fatal = ppo_fatal_penalty(env)
    return env._ppo_fatal != 0.0


class PPOReward:
    """Base of the task rewards: the task reward, replaced by the fatal penalty where a constraint is violated."""

    def __init__(self, cfg, env):
        del cfg
        arena = env.scene[AIR_HOCKEY_ENTITY_NAME]
        ids, _ = arena.find_joints(("puck_x", "puck_y", "puck_yaw"), preserve_order=True)
        self.puck_ids = torch.as_tensor(ids, dtype=torch.long, device=env.device)
        body_ids, _ = arena.find_bodies("striker_joint_link")
        self.ee_body = int(arena.data.indexing.body_ids[body_ids[0]])

    def puck(self, env):
        arena = env.scene[AIR_HOCKEY_ENTITY_NAME]
        return arena.data.joint_pos[:, self.puck_ids], arena.data.joint_vel[:, self.puck_ids]

    def ee_pos(self, env) -> torch.Tensor:
        # Derived xpos still reflects the state before the latest physics integration.
        return env.sim.data.xpos[:, self.ee_body]

    def task_reward(self, env) -> torch.Tensor:
        raise NotImplementedError

    def __call__(self, env) -> torch.Tensor:
        reward = self.task_reward(env)
        fatal = getattr(env, "_ppo_fatal", None)
        if fatal is None:
            fatal = ppo_fatal_penalty(env)
        return torch.where(fatal != 0.0, fatal, reward)


class LastEEPosition:
    """``last_ee_pos`` of the Hit/Prepare rewards: planned FK of the reset pose, x shifted by the base offset."""

    def __init__(self, env):
        self.value = torch.zeros(env.num_envs, 3, device=env.device)

    def reset(self, env, env_ids):
        state = env.action_manager.get_term("joint_trajectory").ppo_state
        start = state.planned_world_pos.clone()
        start[:, 0] -= 1.51  # only the base x is subtracted (z stays unshifted), as in the 2025 rewards
        self.value[env_ids] = start[env_ids]


def ppo_env_cfg(base_cfg: ManagerBasedRlEnvCfg, reward: Callable, *, extra_terminations=None,
                bootstrap_timeouts: bool = False) -> ManagerBasedRlEnvCfg:
    """Training config from a task config.

    ``bootstrap_timeouts=False`` treats the 500-step horizon as terminal, as the 2025 PPO baseline was trained.
    ``True`` lets rsl_rl bootstrap the value at the horizon.
    """
    cfg = base_cfg
    cfg.actions = {"joint_trajectory": PPOJointTrajectoryActionCfg(
        entity_name=AIR_HOCKEY_ENTITY_NAME, interpolation_order=3)}
    group = lambda: ObservationGroupCfg(
        {"ppo_observation": ObservationTermCfg(func=ppo_observation)}, enable_corruption=False, nan_policy="error")
    cfg.observations = {"actor": group(), "critic": group()}
    cfg.rewards = {"task": RewardTermCfg(func=reward, weight=1.0)}
    terminations = dict(cfg.terminations)
    terminations["fatal_constraint"] = TerminationTermCfg(func=ppo_fatal)
    terminations.update(extra_terminations or {})
    terminations["time_out"] = TerminationTermCfg(func=time_out, time_out=bootstrap_timeouts)
    cfg.terminations = terminations
    cfg.episode_length_s = EPISODE_LENGTH_S
    cfg.auto_reset = True
    return cfg


def ppo_runner_cfg(experiment_name: str) -> RslRlOnPolicyRunnerCfg:
    """rsl_rl PPO with the hyperparameters of the 2025 PPO baseline (4096 envs).

    10 steps per environment and iteration, mini-batches of 512 (4096 * 10 / 512 = 80), 10 epochs, fixed learning
    rate 5e-5, gamma .99, lambda .95, clip .2, entropy 0, value coefficient .5, gradient norm .5, an MLP [64, 64]
    with tanh and a state-independent log-std initialised at 0, normalized observations and rewards, actions clipped
    to +-30.  The advantages are normalized per mini-batch; the rewards by ``PPORunner``.  A checkpoint is saved
    every 244 iterations (about 1e7 timesteps).  ``NumpyPolicy`` of the PPO agent loads any ``hidden_dims`` and
    ``activation`` after ``scripts/export_ppo_checkpoint.py``.
    """
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(64, 64), activation="tanh", obs_normalization=True,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "log"}),
        critic=RslRlModelCfg(hidden_dims=(64, 64), activation="tanh", obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(
            num_learning_epochs=10, num_mini_batches=80, learning_rate=5e-5, schedule="fixed", gamma=0.99, lam=0.95,
            entropy_coef=0.0, max_grad_norm=0.5, value_loss_coef=0.5, use_clipped_value_loss=False, clip_param=0.2,
            normalize_advantage_per_mini_batch=True),
        num_steps_per_env=10,
        max_iterations=12_207,  # 5e8 timesteps / (4096 envs * 10 steps)
        save_interval=244,
        clip_actions=ACTION_LIMIT,
        experiment_name=experiment_name,
        logger="tensorboard",
    )


class RewardNormalizer:
    """Running reward scaling (clip 10, epsilon 1e-8).

    Each environment keeps a discounted return ``R = gamma * R + r``; a running mean and variance (float64, initial
    count 1e-4) track its variance over all environments, and every reward is divided by ``sqrt(var + epsilon)`` and
    clipped.  Returns restart after a done.
    """

    def __init__(self, num_envs: int, device, gamma: float = 0.99, clip: float = 10.0, epsilon: float = 1e-8):
        self.gamma, self.clip, self.epsilon = gamma, clip, epsilon
        self.returns = torch.zeros(num_envs, dtype=torch.float64, device=device)
        self.mean = torch.zeros((), dtype=torch.float64, device=device)
        self.var = torch.ones((), dtype=torch.float64, device=device)
        self.count = 1e-4

    def __call__(self, reward: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
        self.returns = self.returns * self.gamma + reward.to(torch.float64)
        self._update(self.returns)
        scaled = torch.clamp(reward.to(torch.float64) / torch.sqrt(self.var + self.epsilon), -self.clip, self.clip)
        self.returns[dones.bool()] = 0.0
        return scaled.to(reward.dtype)

    def _update(self, x: torch.Tensor) -> None:
        batch_mean, batch_var, batch_count = x.mean(), x.var(unbiased=False), x.numel()
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean = self.mean + delta * batch_count / total
        self.var = (self.var * self.count + batch_var * batch_count + delta**2 * self.count * batch_count / total) / total
        self.count = total

    def state_dict(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count, "returns": self.returns}

    def load_state_dict(self, state: dict) -> None:
        self.mean, self.var, self.count = state["mean"].to(self.mean), state["var"].to(self.var), state["count"]
        self.returns = state["returns"].to(self.returns)


class RewardNormalizedVecEnvWrapper(RslRlVecEnvWrapper):
    """mjlab's rsl_rl wrapper that hands PPO the normalized reward; the environment's own reward is unchanged."""

    def __init__(self, env, clip_actions: float | None, normalizer: RewardNormalizer):
        super().__init__(env, clip_actions)
        self.normalizer = normalizer

    def step(self, actions: torch.Tensor):
        obs, reward, dones, extras = super().step(actions)
        return obs, self.normalizer(reward, dones), dones, extras


class PPORunner(MjlabOnPolicyRunner):
    """``MjlabOnPolicyRunner`` with reward normalization; its statistics are saved in checkpoints."""

    def __init__(self, env: RslRlVecEnvWrapper, train_cfg: dict, log_dir: str | None = None, device: str = "cpu"):
        self.reward_normalizer = RewardNormalizer(env.num_envs, env.device, gamma=train_cfg["algorithm"]["gamma"])
        env = RewardNormalizedVecEnvWrapper(env.env, env.clip_actions, self.reward_normalizer)
        super().__init__(env, train_cfg, log_dir, device)

    def save(self, path: str, infos=None) -> None:
        super().save(path, {**(infos or {}), "reward_normalizer": self.reward_normalizer.state_dict()})

    def load(self, path: str, load_cfg: dict | None = None, strict: bool = True, map_location: str | None = None):
        infos = super().load(path, load_cfg, strict, map_location)
        if infos and "reward_normalizer" in infos:
            self.reward_normalizer.load_state_dict(infos["reward_normalizer"])
        return infos
