"""Prepare task with a PPO training reward."""

from __future__ import annotations

import torch

from air_hockey_challenge.environments.tasks.env_prepare import prepare_env_cfg
from baseline.ppo_baseline_agent.modified_envs.ppo_task import (
    LastEEPosition,
    PPOReward,
    ppo_env_cfg,
    ppo_runner_cfg,
)
from mjlab.managers.termination_manager import TerminationTermCfg

PREPARE_TRAIN_TASK_ID = "Mjlab-AirHockey-Prepare-Iiwa-Train"
DT = 0.02


def puck_in_success_region(puck_pos: torch.Tensor, puck_vel: torch.Tensor) -> torch.Tensor:
    return ((puck_pos[:, 0] > -0.65) & (puck_pos[:, 0] < -0.35) & (torch.abs(puck_pos[:, 1]) < 0.4)
            & (torch.linalg.vector_norm(puck_vel[:, :2], dim=-1) < 0.5))


def prepare_success(env) -> torch.Tensor:
    arena = env.scene["air_hockey"]
    ids, _ = arena.find_joints(("puck_x", "puck_y", "puck_yaw"), preserve_order=True)
    return puck_in_success_region(arena.data.joint_pos[:, ids], arena.data.joint_vel[:, ids])


class ppo_prepare_reward(PPOReward):
    """Approach reward while the puck is far, reward for moving it toward (-0.5, 0), +2000 inside the success region."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.env = env
        self.last_ee = LastEEPosition(env)

    def reset(self, env_ids=None):
        self.last_ee.reset(self.env, slice(None) if env_ids is None else env_ids)

    def task_reward(self, env) -> torch.Tensor:
        puck_pos, puck_vel = self.puck(env)
        ee_pos = self.ee_pos(env)
        ee_vel = (ee_pos - self.last_ee.value) / DT
        self.last_ee.value = ee_pos.clone()

        not_hit = (puck_vel[:, 0] < 0.25) & (puck_pos[:, 0] < 0)
        direction = (puck_pos - ee_pos)[:, :2]
        direction = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
        proximity = torch.clamp((direction * ee_vel[:, :2]).sum(-1), min=0.0)

        target = torch.tensor([-0.5, 0.0], device=puck_pos.device) - puck_pos[:, :2]
        target = target / torch.linalg.vector_norm(target, dim=-1, keepdim=True)
        toward = torch.clamp((target * puck_vel[:, :2]).sum(-1), max=0.5)
        puck_target = 10.0 * torch.clamp(toward, min=0.0)

        reward = torch.where(not_hit, proximity, torch.zeros_like(proximity)) + puck_target
        return reward + torch.where(puck_in_success_region(puck_pos, puck_vel), 2000.0, 0.0)


def ppo_prepare_env_cfg(play: bool = False, *, num_envs: int = 4096, bootstrap_timeouts: bool = False):
    del play
    return ppo_env_cfg(prepare_env_cfg(num_envs=num_envs), ppo_prepare_reward,
                       extra_terminations={"success_region": TerminationTermCfg(func=prepare_success)},
                       bootstrap_timeouts=bootstrap_timeouts)


def ppo_prepare_runner_cfg():
    return ppo_runner_cfg("air_hockey_ppo_prepare")
