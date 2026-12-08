"""HitSingle task with a PPO training reward."""

from __future__ import annotations

import torch

from air_hockey_challenge.environments.tasks.env_hitting_single import hit_single_env_cfg
from baseline.ppo_baseline_agent.modified_envs.ppo_task import (
    LastEEPosition,
    PPOReward,
    ppo_env_cfg,
    ppo_runner_cfg,
)

HIT_TRAIN_TASK_ID = "Mjlab-AirHockey-HitSingle-Iiwa-Train"
DT = 0.02
GOAL_X = 1.948 / 2  # table length / 2
GOAL_HALF_WIDTH = 0.25 / 2


class ppo_hit_reward(PPOReward):
    """Approach the puck until it is hit, then reward puck speed; +2000 and a speed bonus for a goal."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.env = env
        self.last_ee = LastEEPosition(env)

    def reset(self, env_ids=None):
        self.last_ee.reset(self.env, slice(None) if env_ids is None else env_ids)

    def task_reward(self, env) -> torch.Tensor:
        puck_pos, puck_vel = self.puck(env)  # world coordinates, as internal_obs
        ee_pos = self.ee_pos(env)
        ee_vel = (ee_pos - self.last_ee.value) / DT
        self.last_ee.value = ee_pos.clone()

        not_hit = (puck_vel[:, 0] < 0.25) & (puck_pos[:, 0] < 0)
        direction = (puck_pos - ee_pos)[:, :2]
        direction = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
        proximity = torch.clamp((direction * ee_vel[:, :2]).sum(-1), min=0.0)
        speed = torch.linalg.vector_norm(puck_vel[:, :2], dim=-1)
        reward = torch.where(not_hit, proximity, 10.0 * speed)
        goal = (puck_pos[:, 0] - GOAL_X > 0) & (torch.abs(puck_pos[:, 1]) - GOAL_HALF_WIDTH < 0)
        return torch.where(goal, reward + 2000.0 + 5000.0 * speed, reward)


def ppo_hit_env_cfg(play: bool = False, *, num_envs: int = 4096, bootstrap_timeouts: bool = False):
    del play
    return ppo_env_cfg(hit_single_env_cfg(num_envs=num_envs), ppo_hit_reward, bootstrap_timeouts=bootstrap_timeouts)


def ppo_hit_runner_cfg():
    return ppo_runner_cfg("air_hockey_ppo_hit")
