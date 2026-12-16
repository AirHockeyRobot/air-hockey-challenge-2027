# Publishes constraint values and the success flag to env.extras every step. Replaces what
# AirHockeyChallengeWrapper.step wrote into state.info['constraints_value'] / ['success'].

"""Challenge constraint and success diagnostics published by every task."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch

from air_hockey_challenge.utils.cuda_graph import CapturedCall

from air_hockey_challenge.constraints.constraints import CONSTRAINTS
from air_hockey_challenge.environments.mjlab import AIR_HOCKEY_ENTITY_NAME

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


ChallengeTask = Literal["hit_single", "hit", "defend", "prepare", "tournament"]


def _robot_state(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
    arena = env.scene[AIR_HOCKEY_ENTITY_NAME]
    action_term = env.action_manager.get_term("joint_trajectory")
    both = getattr(action_term, "filtered_joint_velocities", None)
    if both is not None:
        q = torch.stack(
            (arena.data.joint_pos[:, :7], arena.data.joint_pos[:, 9:16]), dim=1
        )
        dq = both.reshape(env.num_envs, 2, 7)
    else:
        q = arena.data.joint_pos[:, :7].unsqueeze(1)
        dq = action_term.filtered_joint_velocity.unsqueeze(1)
    return q, dq


def challenge_success(env: ManagerBasedRlEnv, task: ChallengeTask) -> torch.Tensor:
    if task == "tournament":
        return torch.zeros(env.num_envs, dtype=torch.int64, device=env.device)
    arena = env.scene[AIR_HOCKEY_ENTITY_NAME]
    puck_start = 18 if arena.data.joint_pos.shape[1] >= 21 else 9
    puck_pos = arena.data.joint_pos[:, puck_start : puck_start + 3]
    puck_vel = arena.data.joint_vel[:, puck_start : puck_start + 3]
    x, y, vx = puck_pos[:, 0], puck_pos[:, 1], puck_vel[:, 0]
    if task in ("hit", "hit_single"):
        success = (x > 1.948 / 2.0) & (torch.abs(y) < 0.25 / 2.0)
    elif task == "defend":
        success = (x > -0.8) & (x <= -0.2) & (vx < 0.1)
    elif task == "prepare":
        success = (
            (x > -0.8)
            & (x <= -0.2)
            & (torch.abs(y) < 0.39105)
            & (vx < 0.1)
        )
    else:
        raise ValueError(f"unsupported Challenge task: {task}")
    return success.to(torch.int64)


def _flat_diagnostics(q, dq):
    pair = CONSTRAINTS.fun_and_jacobian(q, dq)
    return tuple(group[key] for group in pair for key in CONSTRAINTS.names)


def publish_challenge_diagnostics(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    task: ChallengeTask,
) -> None:
    """Publish the batched constraints and Jacobians and the success flag."""
    del env_ids
    q, dq = _robot_state(env)
    if task == "tournament" and q.is_cuda:
        if not hasattr(env, "_challenge_diagnostics_graph"):
            env._challenge_diagnostics_graph = CapturedCall(_flat_diagnostics)
        outputs = env._challenge_diagnostics_graph(q, dq)
        keys = CONSTRAINTS.names
        values = dict(zip(keys, outputs[:len(keys)], strict=True))
        jacobians = dict(zip(keys, outputs[len(keys):], strict=True))
    else:
        values, jacobians = CONSTRAINTS.fun_and_jacobian(q, dq)
    env.extras["challenge/constraints_value"] = values
    env.extras["challenge/constraints_jacobian"] = jacobians
    env.extras["challenge/success"] = challenge_success(env, task)
