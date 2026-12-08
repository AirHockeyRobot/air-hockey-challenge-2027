"""Defend task configuration and manager terms."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from air_hockey_challenge.environments.mjlab import AIR_HOCKEY_ENTITY_NAME
from air_hockey_challenge.environments.mjlab.challenge_diagnostics import publish_challenge_diagnostics
from air_hockey_challenge.environments.position_control import (
    InterpolationOrder,
    JointTrajectoryActionCfg,
)
from air_hockey_challenge.environments.tasks.env_base import (
    MALLET_PUCK_CONTACT_SENSOR,
    POLICY_DECIMATION,
    reset_uniform,
    reset_from_initial_state,
    custom_reward,
    zero_reward,
)
from air_hockey_challenge.environments.tasks.env_single import (
    make_single_scene_cfg,
    make_single_simulation_cfg,
)
from air_hockey_challenge.environments.tasks.env_hitting_single import (
    PUCK_JOINT_NAMES,
    _arena,
    _joint_ids,
    _publish_contact_diagnostics,
    hit_single_observation,
    puck_boundary,
    puck_excessive_speed,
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


def reset_defend(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
    """Reset the robot and sample the Defend puck distribution."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    if reset_from_initial_state(env, env_ids):
        return
    arena = _arena(env)
    q = arena.data.default_joint_pos[env_ids].clone()
    dq = torch.zeros_like(q)
    puck_ids = _joint_ids(env, PUCK_JOINT_NAMES)

    x = reset_uniform(env, env_ids, 0.4, 0.75)
    y = reset_uniform(env, env_ids, -0.4, 0.4)
    speed = reset_uniform(env, env_ids, 1.0, 5.0)
    angle = reset_uniform(env, env_ids, -0.75, 0.75)
    yaw_rate = reset_uniform(env, env_ids, -10.0, 10.0)
    vx = -torch.cos(angle) * speed
    vy = torch.sin(angle) * speed

    q[:, puck_ids] = torch.stack((x, y, torch.zeros_like(x)), dim=-1)
    dq[:, puck_ids] = torch.stack((vx, vy, yaw_rate), dim=-1)
    arena.write_joint_state_to_sim(q, dq, env_ids=env_ids)


def puck_returned(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Puck crossed the middle line and is moving back toward the opponent."""
    ids = _joint_ids(env, PUCK_JOINT_NAMES)
    puck_q = _arena(env).data.joint_pos[:, ids]
    puck_v = _arena(env).data.joint_vel[:, ids]
    return (puck_q[:, 0] > 0.0) & (puck_v[:, 0] > 0.0)


def puck_stopped(env: ManagerBasedRlEnv) -> torch.Tensor:
    """The Defend stop condition uses the planar speed only."""
    velocity = _arena(env).data.joint_vel[:, _joint_ids(env, PUCK_JOINT_NAMES)]
    return torch.linalg.vector_norm(velocity[:, :2], dim=-1) < 0.1


def defend_done_reason(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Return Defend mask: boundary=1, speed=2, returned=4, stopped=8."""
    return (
        puck_boundary(env).to(torch.int64)
        | (puck_excessive_speed(env).to(torch.int64) << 1)
        | (puck_returned(env).to(torch.int64) << 2)
        | (puck_stopped(env).to(torch.int64) << 3)
    )


class defend_diagnostics:
    """Publish current contact, cumulative hit, and Defend done reason."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        del cfg
        self.has_hit = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | None,
        sensor_name: str,
    ) -> None:
        del env_ids
        _publish_contact_diagnostics(
            env, sensor_name, self.has_hit, defend_done_reason(env)
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self.has_hit[env_ids] = False


def defend_env_cfg(
    *,
    num_envs: int = 1,
    interpolation_order: InterpolationOrder = 3,
    custom_reward_function: Callable[[object], torch.Tensor] | None = None,
) -> ManagerBasedRlEnvCfg:
    """Build the 50 Hz zero-reward Defend task."""
    observations = {
        "actor": ObservationGroupCfg(
            {
                "robot_view": ObservationTermCfg(
                    func=hit_single_observation,
                    params={"robot_frame": True},
                )
            },
            enable_corruption=False,
            nan_policy="error",
        ),
        "critic": ObservationGroupCfg(
            {
                "world_view": ObservationTermCfg(
                    func=hit_single_observation,
                    params={"robot_frame": False},
                )
            },
            enable_corruption=False,
            nan_policy="error",
        ),
    }
    actions: dict[str, ActionTermCfg] = {
        "joint_trajectory": JointTrajectoryActionCfg(
            entity_name=AIR_HOCKEY_ENTITY_NAME,
            interpolation_order=interpolation_order,
        )
    }
    events = {
        "reset_defend": EventTermCfg(func=reset_defend, mode="reset"),
        "defend_diagnostics": EventTermCfg(
            func=defend_diagnostics,
            mode="step",
            params={"sensor_name": MALLET_PUCK_CONTACT_SENSOR},
        ),
        "challenge_diagnostics": EventTermCfg(
            func=publish_challenge_diagnostics,
            mode="step",
            params={"task": "defend"},
        ),
    }
    terminations = {
        "boundary": TerminationTermCfg(func=puck_boundary),
        "excessive_speed": TerminationTermCfg(func=puck_excessive_speed),
        "returned": TerminationTermCfg(func=puck_returned),
        "stopped": TerminationTermCfg(func=puck_stopped),
    }
    cfg = ManagerBasedRlEnvCfg(
        scene=make_single_scene_cfg(num_envs, with_contact_sensor=True),
        observations=observations,
        actions=actions,
        events=events,
    rewards={
        "zero": RewardTermCfg(func=zero_reward, weight=1.0)
        if custom_reward_function is None
        else RewardTermCfg(func=custom_reward, weight=1.0, params={"custom_reward_function": custom_reward_function})
    },
        terminations=terminations,
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.WORLD,
            distance=3.0,
            elevation=-45.0,
            azimuth=90.0,
        ),
        sim=make_single_simulation_cfg(),
        decimation=POLICY_DECIMATION,
        # Keep the MJLab episode allocation long so evaluation controls the horizon.
        episode_length_s=900.0,
        auto_reset=False,
        scale_rewards_by_dt=False,
    )
    return cfg
