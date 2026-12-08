"""Two-robot Hit task configuration, including the built-in opponent."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

import torch

from air_hockey_challenge.environments.mjlab import AIR_HOCKEY_ENTITY_NAME
from air_hockey_challenge.environments.mjlab.challenge_diagnostics import publish_challenge_diagnostics
from air_hockey_challenge.environments.mjlab.puck_contact import policy_contact
from air_hockey_challenge.environments.position_control import (
    DoubleJointTrajectoryActionCfg,
    InterpolationOrder,
)
from air_hockey_challenge.environments.tasks.env_base import (
    MALLET_PUCK_CONTACT_SENSOR,
    OPPONENT_MALLET_PUCK_CONTACT_SENSOR,
    POLICY_DECIMATION,
    reset_uniform,
    reset_from_initial_state,
    custom_reward,
    zero_reward,
)
from air_hockey_challenge.environments.tasks.env_double import (
    make_double_scene_cfg,
    make_double_simulation_cfg,
)
from air_hockey_challenge.environments.tasks.env_hitting_single import (
    HIT_WIDTH,
    done_reason,
    puck_boundary,
    puck_excessive_speed,
    puck_rebound,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.viewer import ViewerConfig

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.manager_base import ManagerTermBaseCfg

ROBOT1_BASE_X = -1.51
ROBOT2_BASE_X = 1.51
ROBOT_BASE_Z = -0.1


def _arena(env: ManagerBasedRlEnv):
    return env.scene[AIR_HOCKEY_ENTITY_NAME]


def _wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    return torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi


class hit_observation:
    """Observation term: learner (23-D), critic (46-D world frame) and agents (46-D, each robot in its own frame)."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        self.mode: Literal["learner", "critic", "agents"] = cfg.params.get("mode", "learner")
        self.robot1_joint_ids = torch.arange(0, 7, dtype=torch.long, device=env.device)
        self.robot2_joint_ids = torch.arange(9, 16, dtype=torch.long, device=env.device)
        self.puck_joint_ids = torch.arange(18, 21, dtype=torch.long, device=env.device)

        body_ids, _ = _arena(env).find_bodies("striker_mallet")
        if len(body_ids) != 2:
            raise ValueError("expected 2 striker_mallet bodies for end-effector tracking")
        self.ee1_body_id = int(_arena(env).data.indexing.body_ids[body_ids[0]])
        self.ee2_body_id = int(_arena(env).data.indexing.body_ids[body_ids[1]])

    def __call__(self, env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
        arena = _arena(env)
        puck_q = arena.data.joint_pos[:, self.puck_joint_ids].clone()
        puck_v = arena.data.joint_vel[:, self.puck_joint_ids].clone()

        # World puck
        puck_world_pos = puck_q.clone()
        puck_world_pos[:, 2] = _wrap_angle(puck_world_pos[:, 2])
        puck_world_vel = puck_v.clone()

        action_term = env.action_manager.get_term("joint_trajectory")
        filtered_v1 = action_term.filtered_joint_velocity
        filtered_v2 = getattr(action_term, "filtered_joint_velocity_opponent", filtered_v1)

        q1 = arena.data.joint_pos[:, self.robot1_joint_ids]
        q2 = arena.data.joint_pos[:, self.robot2_joint_ids]

        from air_hockey_challenge.environments.mjlab.ee_pose_sensor import EE_POSE_SENSOR
        ee_pose = env.scene[EE_POSE_SENSOR].data
        ee1_world = ee_pose[:, 0]
        ee2_world = ee_pose[:, 1]

        if self.mode == "learner":
            # 23-D observation in Robot 1 frame
            puck_r1_pos = puck_world_pos.clone()
            puck_r1_pos[:, 0] -= ROBOT1_BASE_X
            ee2_r1 = ee2_world.clone()
            ee2_r1[:, 0] -= ROBOT1_BASE_X
            ee2_r1[:, 2] -= ROBOT_BASE_Z
            return torch.cat((puck_r1_pos, puck_world_vel, q1, filtered_v1, ee2_r1), dim=-1)

        if self.mode == "critic":
            # 46-D world observation
            r1_block = torch.cat((puck_world_pos, puck_world_vel, q1, filtered_v1, ee2_world), dim=-1)
            r2_block = torch.cat((puck_world_pos, puck_world_vel, q2, filtered_v2, ee1_world), dim=-1)
            return torch.cat((r1_block, r2_block), dim=-1)

        if self.mode == "agents":
            # Robot 1 block (23-D in robot 1 frame)
            puck_r1_pos = puck_world_pos.clone()
            puck_r1_pos[:, 0] -= ROBOT1_BASE_X
            ee2_r1 = ee2_world.clone()
            ee2_r1[:, 0] -= ROBOT1_BASE_X
            ee2_r1[:, 2] -= ROBOT_BASE_Z
            r1_block = torch.cat((puck_r1_pos, puck_world_vel, q1, filtered_v1, ee2_r1), dim=-1)

            # Robot 2 block (23-D in robot 2 frame)
            puck_r2_x = ROBOT2_BASE_X - puck_world_pos[:, 0]

            puck_r2_y = -puck_world_pos[:, 1]
            puck_r2_yaw = _wrap_angle(puck_world_pos[:, 2] - math.pi)
            puck_r2_pos = torch.stack((puck_r2_x, puck_r2_y, puck_r2_yaw), dim=-1)

            puck_r2_vel = torch.stack((-puck_world_vel[:, 0], -puck_world_vel[:, 1], puck_world_vel[:, 2]), dim=-1)

            ee1_r2 = torch.stack(
                (
                    ROBOT2_BASE_X - ee1_world[:, 0],
                    -ee1_world[:, 1],
                    ee1_world[:, 2] - ROBOT_BASE_Z,
                ),
                dim=-1,
            )
            r2_block = torch.cat((puck_r2_pos, puck_r2_vel, q2, filtered_v2, ee1_r2), dim=-1)
            return torch.cat((r1_block, r2_block), dim=-1)

        raise ValueError(f"unsupported observation mode: {self.mode}")


def reset_hit_double(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    moving_init: bool = True,
) -> None:
    """Reset both robots to defaults and sample the Hit puck distribution."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    if reset_from_initial_state(env, env_ids):
        return
    arena = _arena(env)
    q = arena.data.default_joint_pos[env_ids].clone()
    dq = torch.zeros_like(q)
    puck_joint_ids = torch.arange(18, 21, dtype=torch.long, device=env.device)

    count = len(env_ids)
    x = reset_uniform(env, env_ids, -0.7, -0.2)
    y = reset_uniform(env, env_ids, -HIT_WIDTH, HIT_WIDTH)
    vx = torch.zeros(count, device=env.device)
    vy = torch.zeros(count, device=env.device)
    yaw_rate = torch.zeros(count, device=env.device)
    if moving_init:
        invalid = torch.ones(count, dtype=torch.bool, device=env.device)
        while torch.any(invalid):
            if getattr(env, '_tournament_generators', None) is not None:
                ids = env_ids[invalid]
                speed = reset_uniform(env, ids, 0.0, 0.5)
                angle = reset_uniform(env, ids, -math.pi / 2.0 - 0.1, math.pi / 2.0 + 0.1)
                vx[invalid] = -torch.cos(angle) * speed
                vy[invalid] = torch.sin(angle) * speed
                yaw_rate[invalid] = reset_uniform(env, ids, -2.0, 2.0)
                invalid = torch.abs(y + vy) >= 0.43
                continue
            speed = reset_uniform(env, env_ids, 0.0, 0.5)
            angle = torch.empty(count, device=env.device).uniform_(
                -math.pi / 2.0 - 0.1, math.pi / 2.0 + 0.1
            )
            sampled_vx = -torch.cos(angle) * speed
            sampled_vy = torch.sin(angle) * speed
            vx[invalid] = sampled_vx[invalid]
            vy[invalid] = sampled_vy[invalid]
            sampled_yaw_rate = reset_uniform(env, env_ids, -2.0, 2.0)
            yaw_rate[invalid] = sampled_yaw_rate[invalid]
            invalid = torch.abs(y + vy) >= 0.43

    q[:, puck_joint_ids] = torch.stack((x, y, torch.zeros_like(x)), dim=-1)
    dq[:, puck_joint_ids] = torch.stack((vx, vy, yaw_rate), dim=-1)
    arena.write_joint_state_to_sim(q, dq, env_ids=env_ids)


class hit_double_diagnostics:
    """Publish per-step dual contact and cumulative learner hit diagnostics."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        del cfg
        self.has_hit = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | None,
        learner_sensor_name: str,
        opponent_sensor_name: str,
    ) -> None:
        del env_ids
        current1 = policy_contact(env, learner_sensor_name)
        current2 = policy_contact(env, opponent_sensor_name)

        self.has_hit |= current1
        env.extras["air_hockey/contact"] = current1.clone()
        env.extras["air_hockey/has_hit"] = self.has_hit.clone()
        env.extras["air_hockey/contact_robot2"] = current2.clone()
        env.extras["air_hockey/done_reason"] = done_reason(env)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self.has_hit[env_ids] = False



def hit_env_cfg(
    *,
    moving_init: bool = True,
    num_envs: int = 1,
    interpolation_order: InterpolationOrder = 3,
    opponent_interpolation_order: InterpolationOrder = -1,
    external_opponent: bool = False,
    custom_reward_function: Callable[[object], torch.Tensor] | None = None,
) -> ManagerBasedRlEnvCfg:
    """Build the 50 Hz two-robot Hit task configuration.

    Learner inputs 14-D actions for Robot 1; opponent actions are generated internally.
    Observations:
      actor: 23-D Robot-1-frame learner view
      critic: 46-D world-frame view
      agents: 46-D observations of both robots, each in its own base frame (the agents' observations)
    """
    observations = {
        "actor": ObservationGroupCfg(
            {
                "learner_view": ObservationTermCfg(
                    func=hit_observation,
                    params={"mode": "learner"},
                )
            },
            enable_corruption=False,
            nan_policy="error",
        ),
        "critic": ObservationGroupCfg(
            {
                "world_view": ObservationTermCfg(
                    func=hit_observation,
                    params={"mode": "critic"},
                )
            },
            enable_corruption=False,
            nan_policy="error",
        ),
        "agents": ObservationGroupCfg(
            {
                "agent_views": ObservationTermCfg(
                    func=hit_observation,
                    params={"mode": "agents"},
                )
            },
            enable_corruption=False,
            nan_policy="error",
        ),
    }
    actions: dict[str, ActionTermCfg] = {
        "joint_trajectory": DoubleJointTrajectoryActionCfg(
            entity_name=AIR_HOCKEY_ENTITY_NAME,
            interpolation_order=interpolation_order,
            opponent_interpolation_order=opponent_interpolation_order,
            external_opponent=external_opponent,
        )
    }
    events = {
        "reset_hit_double": EventTermCfg(
            func=reset_hit_double,
            mode="reset",
            params={"moving_init": moving_init},
        ),
        "hit_diagnostics": EventTermCfg(
            func=hit_double_diagnostics,
            mode="step",
            params={
                "learner_sensor_name": MALLET_PUCK_CONTACT_SENSOR,
                "opponent_sensor_name": OPPONENT_MALLET_PUCK_CONTACT_SENSOR,
            },
        ),
        "challenge_diagnostics": EventTermCfg(
            func=publish_challenge_diagnostics,
            mode="step",
            params={"task": "hit"},
        ),
    }
    rewards = {
        "zero": RewardTermCfg(func=zero_reward, weight=1.0)
        if custom_reward_function is None
        else RewardTermCfg(
            func=custom_reward,
            weight=1.0,
            params={"custom_reward_function": custom_reward_function},
        ),
    }
    terminations = {
        "boundary": TerminationTermCfg(func=puck_boundary),
        "excessive_speed": TerminationTermCfg(func=puck_excessive_speed),
        "rebound": TerminationTermCfg(func=puck_rebound),
    }
    cfg = ManagerBasedRlEnvCfg(
        scene=make_double_scene_cfg(num_envs, with_contact_sensor=True),
        observations=observations,
        actions=actions,
        events=events,
        rewards=rewards,
        terminations=terminations,
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.WORLD,
            distance=3.5,
            elevation=-45.0,
            azimuth=90.0,
        ),
        sim=make_double_simulation_cfg(),
        decimation=POLICY_DECIMATION,
        # Keep the MJLab episode allocation long so evaluation controls the horizon.
        episode_length_s=900.0,
        auto_reset=False,
        scale_rewards_by_dt=False,
    )
    return cfg
