"""Shared simulation settings, reward callbacks and reset helpers."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.sim import MujocoCfg, SimulationCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


PHYSICS_DT = 0.001
POLICY_DECIMATION = 20
MALLET_PUCK_CONTACT_SENSOR = "mallet_puck_contact"
OPPONENT_MALLET_PUCK_CONTACT_SENSOR = "opponent_mallet_puck_contact"


def reset_uniform(env, env_ids, low, high):
    """Per-lane RNG when the environment has one (evaluation), the global Torch RNG otherwise."""
    if not len(env_ids):
        return torch.empty(0, device=env.device)
    generators = getattr(env, '_tournament_generators', None)
    if generators is None:
        return torch.empty(len(env_ids), device=env.device).uniform_(low, high)
    return torch.stack([torch.empty((), device=env.device).uniform_(low, high, generator=generators[i])
                        for i in env_ids.cpu().tolist()])


def reset_from_initial_state(env, env_ids):
    """Consume a caller-supplied physical reset state through the normal reset event."""
    state = getattr(env, '_challenge_initial_state', None)
    if state is None:
        return False
    env.scene['air_hockey'].write_joint_state_to_sim(*state, env_ids=env_ids)
    return True


def _make_simulation_cfg() -> SimulationCfg:
    """Build the shared integrator configuration used by both arena sizes."""
    return SimulationCfg(
        mujoco=MujocoCfg(
            timestep=PHYSICS_DT,
            cone="elliptic",
            impratio=1.0,
            integrator="euler",
            ccd_iterations=50,
            # Newer MuJoCo welds the fixed arena to the mocap root. Parent
            # filtering would then suppress puck-rim contacts; explicit
            # table/robot collision exclusions still apply.
            disableflags=("filterparent",) if mujoco.mj_version() >= 3014000 else (),
        )
    )


CustomRewardFunction = Callable[["ManagerBasedRlEnv"], torch.Tensor]


def zero_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Return the shared zero-reward baseline."""
    return torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)


def custom_reward(
    env: ManagerBasedRlEnv,
    custom_reward_function: CustomRewardFunction,
) -> torch.Tensor:
    """Validate the task-independent opt-in reward callback contract."""
    value = custom_reward_function(env)
    if not isinstance(value, torch.Tensor):
        raise TypeError("custom_reward_function must return a torch.Tensor")
    if value.shape != (env.num_envs,):
        raise ValueError(
            "custom_reward_function must return shape "
            f"({env.num_envs},), got {tuple(value.shape)}"
        )
    if value.device != torch.device(env.device):
        raise ValueError("custom reward must be on the environment device")
    if not bool(torch.isfinite(value).all()):
        raise ValueError("custom reward contains non-finite values")
    return value
