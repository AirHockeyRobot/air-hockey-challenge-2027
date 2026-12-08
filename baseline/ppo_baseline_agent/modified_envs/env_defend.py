"""Defend task with a PPO training reward."""

from __future__ import annotations

import torch

from air_hockey_challenge.environments.tasks.env_base import MALLET_PUCK_CONTACT_SENSOR
from air_hockey_challenge.environments.tasks.env_defend import defend_env_cfg
from air_hockey_challenge.environments.mjlab.puck_contact import policy_contact
from baseline.ppo_baseline_agent.modified_envs.ppo_task import PPOReward, ppo_env_cfg, ppo_runner_cfg

DEFEND_TRAIN_TASK_ID = "Mjlab-AirHockey-Defend-Iiwa-Train"


def _stop_bonus(speed: torch.Tensor) -> torch.Tensor:
    return 30.0 + 100.0 * (100.0 ** (-0.25 * speed))


class ppo_defend_reward(PPOReward):
    """0.01 per step, +70 for stopping the puck in the defend zone, plus a bonus for stopping it with the first hit.

    The five flags are the ones of the 2025 reward (``hit_step_flag``, ``hit_step``, ``give_reward_next``,
    ``received_hit_reward``, ``hit_this_step``); ``has_hit`` is the cumulative learner contact, updated here because
    MJLab's step events run after the reward.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        zeros = lambda: torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.has_hit, self.hit_step_flag, self.hit_step = zeros(), zeros(), zeros()
        self.give_reward_next, self.received_hit_reward, self.hit_this_step = zeros(), zeros(), zeros()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        for flags in (self.has_hit, self.hit_step_flag, self.hit_step, self.give_reward_next,
                      self.received_hit_reward, self.hit_this_step):
            flags[ids] = False

    def task_reward(self, env) -> torch.Tensor:
        puck_pos, puck_vel = self.puck(env)
        ee_pos = self.ee_pos(env)
        speed = torch.linalg.vector_norm(puck_vel[:, :2], dim=-1)
        self.has_hit |= policy_contact(env, MALLET_PUCK_CONTACT_SENSOR)

        reward = torch.full_like(speed, 0.01)
        in_zone = (puck_pos[:, 0] > -0.7) & (puck_pos[:, 0] <= -0.2) & (speed < 0.1)
        reward = torch.where(in_zone, reward + 70.0, reward)

        trigger = self.has_hit & ~self.hit_step_flag
        self.hit_step_flag = self.hit_step_flag | trigger
        self.hit_step = trigger
        cond2 = ~self.give_reward_next & ~self.received_hit_reward & self.hit_step & (ee_pos[:, 0] < puck_pos[:, 0])
        cond3 = ~self.received_hit_reward & self.give_reward_next
        bonus = _stop_bonus(speed)
        reward_hit = torch.where(speed < 0.1, reward + bonus, reward)
        reward_next = torch.where(puck_vel[:, 0] >= -0.2, reward + bonus, reward)
        reward = torch.where(cond2, reward_hit, torch.where(cond3, reward_next, reward))

        self.hit_this_step = self.hit_this_step | cond2
        self.give_reward_next = self.give_reward_next | (cond2 & (speed >= 0.1))
        self.received_hit_reward = self.received_hit_reward | (~cond2 & cond3)
        return reward


def ppo_defend_env_cfg(play: bool = False, *, num_envs: int = 4096, bootstrap_timeouts: bool = False):
    del play
    return ppo_env_cfg(defend_env_cfg(num_envs=num_envs), ppo_defend_reward, bootstrap_timeouts=bootstrap_timeouts)


def ppo_defend_runner_cfg():
    return ppo_runner_cfg("air_hockey_ppo_defend")
