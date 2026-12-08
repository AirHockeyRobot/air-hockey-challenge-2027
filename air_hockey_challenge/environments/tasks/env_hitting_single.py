"""HitSingle task configuration and manager terms."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from air_hockey_challenge.environments.mjlab import AIR_HOCKEY_ENTITY_NAME
from air_hockey_challenge.environments.mjlab.challenge_diagnostics import publish_challenge_diagnostics
from air_hockey_challenge.environments.mjlab.puck_contact import policy_contact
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


ROBOT_JOINT_NAMES = tuple(f"joint_{index}" for index in range(1, 8))
PUCK_JOINT_NAMES = ("puck_x", "puck_y", "puck_yaw")
ROBOT_BASE_X = -1.51
TABLE_LENGTH = 1.948
TABLE_WIDTH = 1.038
HIT_WIDTH = 0.39105


def _arena(env: ManagerBasedRlEnv):
    return env.scene[AIR_HOCKEY_ENTITY_NAME]


def _joint_ids(env: ManagerBasedRlEnv, names: tuple[str, ...]) -> torch.Tensor:
    ids, found = _arena(env).find_joints(names, preserve_order=True)
    if tuple(found) != names:
        raise ValueError(f"missing expected Air Hockey joints: {names}")
    return torch.as_tensor(ids, dtype=torch.long, device=env.device)


class hit_single_observation:
    """20-D observation in robot or world coordinates."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        self.robot_frame = bool(cfg.params["robot_frame"])
        self.robot_ids = _joint_ids(env, ROBOT_JOINT_NAMES)
        self.puck_ids = _joint_ids(env, PUCK_JOINT_NAMES)

    def __call__(
        self, env: ManagerBasedRlEnv, robot_frame: bool
    ) -> torch.Tensor:
        del robot_frame
        arena = _arena(env)
        puck_q = arena.data.joint_pos[:, self.puck_ids].clone()
        puck_v = arena.data.joint_vel[:, self.puck_ids].clone()
        if self.robot_frame:
            puck_q[:, 0] -= ROBOT_BASE_X
        puck_q[:, 2] = torch.remainder(puck_q[:, 2] + math.pi, 2.0 * math.pi) - math.pi

        action_term = env.action_manager.get_term("joint_trajectory")
        filtered_vel = action_term.filtered_joint_velocity
        return torch.cat(
            (puck_q, puck_v, arena.data.joint_pos[:, self.robot_ids], filtered_vel),
            dim=-1,
        )


def reset_hit_single(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    moving_init: bool = True,
) -> None:
    """Reset the robot to defaults and sample the Hit puck distribution."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    if reset_from_initial_state(env, env_ids):
        return
    arena = _arena(env)
    q = arena.data.default_joint_pos[env_ids].clone()
    dq = torch.zeros_like(q)
    puck_ids = _joint_ids(env, PUCK_JOINT_NAMES)

    count = len(env_ids)
    x = reset_uniform(env, env_ids, -0.7, -0.2)
    y = reset_uniform(env, env_ids, -HIT_WIDTH, HIT_WIDTH)
    vx = torch.zeros(count, device=env.device)
    vy = torch.zeros(count, device=env.device)
    yaw_rate = torch.zeros(count, device=env.device)
    if moving_init:
        invalid = torch.ones(count, dtype=torch.bool, device=env.device)
        while torch.any(invalid):
            # Draw a full batch and only replace invalid rows.  This keeps the
            # rejection loop vectorized and avoids a device-to-host count sync.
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

    q[:, puck_ids] = torch.stack((x, y, torch.zeros_like(x)), dim=-1)
    dq[:, puck_ids] = torch.stack((vx, vy, yaw_rate), dim=-1)
    arena.write_joint_state_to_sim(q, dq, env_ids=env_ids)


def puck_boundary(env: ManagerBasedRlEnv) -> torch.Tensor:
    puck = _arena(env).data.joint_pos[:, _joint_ids(env, PUCK_JOINT_NAMES)]
    return (torch.abs(puck[:, 0]) > TABLE_LENGTH / 2.0) | (
        torch.abs(puck[:, 1]) > TABLE_WIDTH / 2.0
    )


def puck_excessive_speed(env: ManagerBasedRlEnv) -> torch.Tensor:
    velocity = _arena(env).data.joint_vel[:, _joint_ids(env, PUCK_JOINT_NAMES)]
    return torch.linalg.vector_norm(velocity, dim=-1) > 100.0


def puck_rebound(env: ManagerBasedRlEnv) -> torch.Tensor:
    ids = _joint_ids(env, PUCK_JOINT_NAMES)
    puck_q = _arena(env).data.joint_pos[:, ids]
    puck_v = _arena(env).data.joint_vel[:, ids]
    return (puck_q[:, 0] > 0.0) & (puck_v[:, 0] < 0.0)


def done_reason(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Return the termination bit mask: boundary=1, speed=2, rebound=4."""
    return (
        puck_boundary(env).to(torch.int64)
        | (puck_excessive_speed(env).to(torch.int64) << 1)
        | (puck_rebound(env).to(torch.int64) << 2)
    )


def _publish_contact_diagnostics(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    has_hit: torch.Tensor,
    reason: torch.Tensor,
) -> None:
    """Publish diagnostics shared by all single-player task variants."""
    current = policy_contact(env, sensor_name)
    has_hit |= current
    env.extras["air_hockey/contact"] = current.clone()
    env.extras["air_hockey/has_hit"] = has_hit.clone()
    env.extras["air_hockey/done_reason"] = reason


class hit_single_diagnostics:
    """Publish per-step contact and cumulative hit diagnostics in ``extras``."""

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
            env, sensor_name, self.has_hit, done_reason(env)
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self.has_hit[env_ids] = False


def hit_single_env_cfg(
    *,
    moving_init: bool = True,
    num_envs: int = 1,
    interpolation_order: InterpolationOrder = 3,
    custom_reward_function: Callable[[object], torch.Tensor] | None = None,
) -> ManagerBasedRlEnvCfg:
    """Build the 50 Hz HitSingle task configuration (Hit without an opponent)."""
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
        "reset_hit_single": EventTermCfg(
            func=reset_hit_single,
            mode="reset",
            params={"moving_init": moving_init},
        ),
        "hit_diagnostics": EventTermCfg(
            func=hit_single_diagnostics,
            mode="step",
            params={"sensor_name": MALLET_PUCK_CONTACT_SENSOR},
        ),
        "challenge_diagnostics": EventTermCfg(
            func=publish_challenge_diagnostics,
            mode="step",
            params={"task": "hit_single"},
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
        scene=make_single_scene_cfg(num_envs, with_contact_sensor=True),
        observations=observations,
        actions=actions,
        events=events,
        rewards=rewards,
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
