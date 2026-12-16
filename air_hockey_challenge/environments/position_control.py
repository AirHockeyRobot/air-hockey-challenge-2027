"""Batched IIWA trajectory control for the single, double and tournament tasks.

The controller primitives can run independently of MJLab. The action terms
apply the resulting commands over 20 physics substeps per policy step.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
import gc
import math
from typing import TYPE_CHECKING, Literal, TypeAlias

import mujoco_warp as mjwarp
import torch
import warp as wp

from air_hockey_challenge.utils.cuda_graph import CapturedCall
from air_hockey_challenge.utils.universal_joint_plugin import (
    VELOCITY_FILTER_RATIO, universal_joint_control,
)

from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.sim import Simulation, SimulationCfg

from air_hockey_challenge.environments.mjlab import get_iiwa_controller_model

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv


NUM_ROBOT_JOINTS = 7
PHYSICS_DT = 0.001
POLICY_DT = 0.02
POLICY_SUBSTEPS = 20
SAFETY_K = 20.0

IIWA_KP = (1500.0, 1500.0, 1200.0, 1200.0, 1000.0, 1000.0, 500.0)
IIWA_KD = (60.0, 80.0, 60.0, 30.0, 10.0, 1.0, 0.5)
IIWA_KI = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
IIWA_POSITION_LOWER = (-2.96706, -2.0944, -2.96706, -2.0944, -2.96706, -2.0944, -3.05433)
IIWA_POSITION_UPPER = (2.96706, 2.0944, 2.96706, 2.0944, 2.96706, 2.0944, 3.05433)
IIWA_VELOCITY_LIMIT = tuple(
    value * math.pi / 180.0
    for value in (85.0, 85.0, 100.0, 75.0, 130.0, 135.0, 135.0)
)
IIWA_EFFORT_LIMIT = (320.0, 320.0, 176.0, 176.0, 110.0, 40.0, 40.0)
# Initial joint angles used to seed the built-in Hit opponent's inverse kinematics.
DEFAULT_OPPONENT_INIT_Q = (0.0, -0.19606735, 0.0, -1.843639, 0.0, 0.9704222, 0.0)

# Body offsets and quaternions from iiwa_only.xml used by the Torch kinematics.
IIWA_BODY_POS = (
    (0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0),
    (0.0, 0.0, 0.1575),
    (0.0, 0.0, 0.2025),
    (0.0, 0.2045, 0.0),
    (0.0, 0.0, 0.2155),
    (0.0, 0.1845, 0.0),
    (0.0, 0.0, 0.2155),
    (0.0, 0.081, 0.0),
    (0.0, 0.0, 0.585),
)
IIWA_BODY_QUAT = (
    (1.0, 0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.7071067811865476, 0.7071067811865476),
    (0.0, 0.0, 0.7071067811865476, 0.7071067811865476),
    (0.7071067811865476, 0.7071067811865476, 0.0, 0.0),
    (0.0, 0.0, 0.7071067811865476, 0.7071067811865476),
    (0.7071067811865476, 0.7071067811865476, 0.0, 0.0),
    (0.0, 0.0, 0.7071067811865476, 0.7071067811865476),
    (1.0, 0.0, 0.0, 0.0),
)

InterpolationOrder: TypeAlias = Literal[-1, 1, 2, 3, 4, 5] | None


# MJLab actions pack each environment's joint targets into a flat row.
def interpolation_action_dim(order: InterpolationOrder) -> int:
    if order is None:
        return POLICY_SUBSTEPS * 3 * NUM_ROBOT_JOINTS
    if order in (1, 2):
        return NUM_ROBOT_JOINTS
    if order in (-1, 3, 4):
        return 2 * NUM_ROBOT_JOINTS
    if order == 5:
        return 3 * NUM_ROBOT_JOINTS
    raise ValueError(f"unsupported interpolation order: {order}")


def interpolation_action_shape(order: InterpolationOrder) -> tuple[int, ...]:
    if order is None:
        return (POLICY_SUBSTEPS, 3, NUM_ROBOT_JOINTS)
    if order in (1, 2):
        return (NUM_ROBOT_JOINTS,)
    if order in (-1, 3, 4):
        return (2, NUM_ROBOT_JOINTS)
    if order == 5:
        return (3, NUM_ROBOT_JOINTS)
    raise ValueError(f"unsupported interpolation order: {order}")


def _tensor(values: tuple[float, ...], like: torch.Tensor) -> torch.Tensor:
    if like.is_cuda:
        return _cuda_constant(values, like.dtype, like.device)
    return torch.as_tensor(values, dtype=like.dtype, device=like.device)


@lru_cache(maxsize=256)
@torch.inference_mode(False)
def _cuda_constant(values: tuple[float, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Immutable IIWA parameters. Reuse device storage across controller substeps."""
    return torch.as_tensor(values, dtype=dtype, device=device)


# Solve the cubic interpolation coefficients in closed form.
def cubic_trajectory(
    initial_pos: torch.Tensor,
    initial_vel: torch.Tensor,
    target_pos: torch.Tensor,
    target_vel: torch.Tensor,
    *,
    physics_dt: float = PHYSICS_DT,
    policy_dt: float = POLICY_DT,
    substeps: int = POLICY_SUBSTEPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate the cubic at 1..20 ms, including the endpoint."""
    tensors = (initial_pos, initial_vel, target_pos, target_vel)
    if any(value.shape[-1] != NUM_ROBOT_JOINTS for value in tensors):
        raise ValueError("all trajectory endpoints must end in seven IIWA joints")
    if not all(value.shape == initial_pos.shape for value in tensors):
        raise ValueError("all trajectory endpoint tensors must have the same shape")
    if substeps < 1 or abs(physics_dt * substeps - policy_dt) > 1e-12:
        raise ValueError("substeps * physics_dt must equal policy_dt")

    tf = torch.as_tensor(policy_dt, dtype=initial_pos.dtype, device=initial_pos.device)
    a0 = initial_pos
    a1 = initial_vel
    a2 = (
        3.0 * (target_pos - initial_pos) - tf * (2.0 * initial_vel + target_vel)
    ) / tf.square()
    a3 = (
        2.0 * (initial_pos - target_pos) + tf * (initial_vel + target_vel)
    ) / tf.pow(3)
    time = torch.linspace(
        physics_dt,
        policy_dt,
        substeps,
        dtype=initial_pos.dtype,
        device=initial_pos.device,
    )
    time = time.reshape((1,) * (initial_pos.ndim - 1) + (substeps, 1))
    coeff_shape = initial_pos.shape[:-1] + (1, NUM_ROBOT_JOINTS)
    a0, a1, a2, a3 = (value.reshape(coeff_shape) for value in (a0, a1, a2, a3))
    q_ref = ((a3 * time + a2) * time + a1) * time + a0
    dq_ref = (3.0 * a3 * time + 2.0 * a2) * time + a1
    ddq_ref = 6.0 * a3 * time + 2.0 * a2
    return q_ref, dq_ref, ddq_ref


# Linear interpolation of position and velocity gives a constant acceleration.
def linear_trajectory(
    initial_pos: torch.Tensor,
    initial_vel: torch.Tensor,
    target_pos: torch.Tensor,
    target_vel: torch.Tensor,
    *,
    physics_dt: float = PHYSICS_DT,
    policy_dt: float = POLICY_DT,
    substeps: int = POLICY_SUBSTEPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate the linear interpolation (order -1) across 1..20 ms."""
    tensors = (initial_pos, initial_vel, target_pos, target_vel)
    if any(value.shape[-1] != NUM_ROBOT_JOINTS for value in tensors):
        raise ValueError("all trajectory endpoints must end in seven IIWA joints")
    if not all(value.shape == initial_pos.shape for value in tensors):
        raise ValueError("all trajectory endpoint tensors must have the same shape")
    if substeps < 1 or abs(physics_dt * substeps - policy_dt) > 1e-12:
        raise ValueError("substeps * physics_dt must equal policy_dt")

    tf = torch.as_tensor(policy_dt, dtype=initial_pos.dtype, device=initial_pos.device)
    time = torch.linspace(
        physics_dt,
        policy_dt,
        substeps,
        dtype=initial_pos.dtype,
        device=initial_pos.device,
    )
    time = time.reshape((1,) * (initial_pos.ndim - 1) + (substeps, 1))
    coeff_shape = initial_pos.shape[:-1] + (1, NUM_ROBOT_JOINTS)
    p0 = initial_pos.reshape(coeff_shape)
    v0 = initial_vel.reshape(coeff_shape)
    p1 = target_pos.reshape(coeff_shape)
    v1 = target_vel.reshape(coeff_shape)

    pos_slope = (p1 - p0) / tf
    vel_slope = (v1 - v0) / tf

    q_ref = p0 + pos_slope * time
    dq_ref = v0 + vel_slope * time
    # Partial lane resets update trajectory buffers in place.  Materialize the
    # broadcast so every lane/substep owns writable storage.
    ddq_ref = vel_slope.expand_as(q_ref).clone()
    return q_ref, dq_ref, ddq_ref


def _evaluate_ascending_polynomial(
    coefficients: torch.Tensor,
    *,
    physics_dt: float = PHYSICS_DT,
    policy_dt: float = POLICY_DT,
    substeps: int = POLICY_SUBSTEPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate per-joint coefficients ordered from constant to highest power."""
    times = torch.linspace(
        physics_dt,
        policy_dt,
        substeps,
        dtype=coefficients.dtype,
        device=coefficients.device,
    )
    powers = torch.arange(coefficients.shape[1], device=coefficients.device)
    time_powers = times[:, None] ** powers[None, :]
    q_ref = torch.einsum("sk,bkj->bsj", time_powers, coefficients)
    if coefficients.shape[1] == 1:
        return q_ref, torch.zeros_like(q_ref), torch.zeros_like(q_ref)
    d_coeff = coefficients[:, 1:] * powers[1:].reshape(1, -1, 1)
    d_powers = times[:, None] ** torch.arange(
        d_coeff.shape[1], device=coefficients.device
    )[None, :]
    dq_ref = torch.einsum("sk,bkj->bsj", d_powers, d_coeff)
    if d_coeff.shape[1] == 1:
        return q_ref, dq_ref, torch.zeros_like(q_ref)
    dd_powers_index = torch.arange(d_coeff.shape[1], device=coefficients.device)
    dd_coeff = d_coeff[:, 1:] * dd_powers_index[1:].reshape(1, -1, 1)
    dd_powers = times[:, None] ** torch.arange(
        dd_coeff.shape[1], device=coefficients.device
    )[None, :]
    ddq_ref = torch.einsum("sk,bkj->bsj", dd_powers, dd_coeff)
    return q_ref, dq_ref, ddq_ref


def interpolation_trajectory(
    initial_pos: torch.Tensor,
    initial_vel: torch.Tensor,
    initial_acc: torch.Tensor,
    actions: torch.Tensor,
    order: InterpolationOrder,
    *,
    physics_dt: float = PHYSICS_DT,
    policy_dt: float = POLICY_DT,
    substeps: int = POLICY_SUBSTEPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode a flat MJLab action and interpolate it in the selected interpolation order."""
    expected = interpolation_action_dim(order)
    if actions.ndim != 2 or actions.shape != (initial_pos.shape[0], expected):
        raise ValueError(
            f"order {order} expects flat actions shaped "
            f"({initial_pos.shape[0]}, {expected}), got {tuple(actions.shape)}"
        )
    if not (initial_pos.shape == initial_vel.shape == initial_acc.shape):
        raise ValueError("initial position, velocity and acceleration shapes must match")
    if initial_pos.ndim != 2 or initial_pos.shape[1] != NUM_ROBOT_JOINTS:
        raise ValueError("initial states must be shaped (num_envs, 7)")
    if substeps < 1 or abs(physics_dt * substeps - policy_dt) > 1e-12:
        raise ValueError("substeps * physics_dt must equal policy_dt")

    if order is None:
        direct = actions.reshape(
            actions.shape[0], substeps, 3, NUM_ROBOT_JOINTS
        )
        return direct[:, :, 0], direct[:, :, 1], direct[:, :, 2]
    if order == -1:
        target_pos, target_vel = actions.reshape(-1, 2, NUM_ROBOT_JOINTS).unbind(1)
        return linear_trajectory(
            initial_pos,
            initial_vel,
            target_pos,
            target_vel,
            physics_dt=physics_dt,
            policy_dt=policy_dt,
            substeps=substeps,
        )
    if order == 3:
        target_pos, target_vel = actions.reshape(-1, 2, NUM_ROBOT_JOINTS).unbind(1)
        return cubic_trajectory(
            initial_pos,
            initial_vel,
            target_pos,
            target_vel,
            physics_dt=physics_dt,
            policy_dt=policy_dt,
            substeps=substeps,
        )

    tf = torch.as_tensor(policy_dt, dtype=initial_pos.dtype, device=initial_pos.device)
    if order == 1:
        target_pos = actions
        coefficients = torch.stack(
            (initial_pos, (target_pos - initial_pos) / tf), dim=1
        )
    elif order == 2:
        # Select the hold trajectory independently for each lane.
        target_pos = actions
        stationary = torch.linalg.vector_norm(target_pos - initial_pos, dim=-1) < 1e-3
        start_vel = torch.where(stationary[:, None], torch.zeros_like(initial_vel), initial_vel)
        quadratic = (target_pos - initial_pos - start_vel * tf) / tf.square()
        coefficients = torch.stack((initial_pos, start_vel, quadratic), dim=1)
    elif order == 4:
        target_pos, target_vel = actions.reshape(-1, 2, NUM_ROBOT_JOINTS).unbind(1)
        matrix = torch.stack(
            (
                torch.tensor([1, 0, 0, 0, 0], dtype=initial_pos.dtype, device=initial_pos.device),
                torch.stack((tf**0, tf, tf**2, tf**3, tf**4)),
                torch.tensor([0, 1, 0, 0, 0], dtype=initial_pos.dtype, device=initial_pos.device),
                torch.stack((tf * 0, tf**0, 2 * tf, 3 * tf**2, 4 * tf**3)),
                torch.tensor([0, 0, 2, 0, 0], dtype=initial_pos.dtype, device=initial_pos.device),
            )
        )
        rhs = torch.stack((initial_pos, target_pos, initial_vel, target_vel, initial_acc), dim=1)
        coefficients = torch.linalg.solve(matrix, rhs)
    elif order == 5:
        target_pos, target_vel, target_acc = actions.reshape(
            -1, 3, NUM_ROBOT_JOINTS
        ).unbind(1)
        matrix = torch.stack(
            (
                torch.tensor([1, 0, 0, 0, 0, 0], dtype=initial_pos.dtype, device=initial_pos.device),
                torch.stack((tf**0, tf, tf**2, tf**3, tf**4, tf**5)),
                torch.tensor([0, 1, 0, 0, 0, 0], dtype=initial_pos.dtype, device=initial_pos.device),
                torch.stack((tf * 0, tf**0, 2 * tf, 3 * tf**2, 4 * tf**3, 5 * tf**4)),
                torch.tensor([0, 0, 2, 0, 0, 0], dtype=initial_pos.dtype, device=initial_pos.device),
                torch.stack((tf * 0, tf * 0, tf**0 * 2, 6 * tf, 12 * tf**2, 20 * tf**3)),
            )
        )
        rhs = torch.stack(
            (initial_pos, target_pos, initial_vel, target_vel, initial_acc, target_acc),
            dim=1,
        )
        coefficients = torch.linalg.solve(matrix, rhs)
    else:
        raise ValueError(f"unsupported interpolation order: {order}")
    return _evaluate_ascending_polynomial(
        coefficients,
        physics_dt=physics_dt,
        policy_dt=policy_dt,
        substeps=substeps,
    )


# Encode the opponent's position and velocity targets for the requested order.
def endpoint_action(
    order: InterpolationOrder,
    initial_pos: torch.Tensor,
    initial_vel: torch.Tensor,
    target_pos: torch.Tensor,
    target_vel: torch.Tensor,
) -> torch.Tensor:
    """Encode position/velocity endpoints for an internally generated policy."""
    if order is None:
        trajectory = linear_trajectory(initial_pos, initial_vel, target_pos, target_vel)
        return torch.stack(trajectory, dim=2).reshape(initial_pos.shape[0], -1)
    if order in (1, 2):
        return target_pos
    if order in (-1, 3, 4):
        return torch.stack((target_pos, target_vel), dim=1).reshape(initial_pos.shape[0], -1)
    if order == 5:
        return torch.stack(
            (target_pos, target_vel, torch.zeros_like(target_pos)), dim=1
        ).reshape(initial_pos.shape[0], -1)
    raise ValueError(f"unsupported interpolation order: {order}")


def _quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return torch.stack(
        (
            1.0 - 2.0 * (y**2 + z**2),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x**2 + z**2),
            2.0 * (y * z - x * w),
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x**2 + y**2),
        ),
        dim=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def _rot_z(angle: torch.Tensor) -> torch.Tensor:
    c = torch.cos(angle)
    s = torch.sin(angle)
    z = torch.zeros_like(c)
    o = torch.ones_like(c)
    return torch.stack((c, -s, z, s, c, z, z, z, o), dim=-1).reshape(
        angle.shape + (3, 3)
    )


def iiwa_fk_pose_and_jacobian(
    q: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute IIWA EE position, orientation, and geometric position Jacobian."""
    num_envs = q.shape[0]
    device = q.device
    dtype = q.dtype
    r_curr = torch.eye(3, device=device, dtype=dtype).expand(num_envs, 3, 3)
    p_curr = torch.zeros(num_envs, 3, device=device, dtype=dtype)
    origins, axes = [], []
    for i in range(7):
        b_idx = i + 2
        pos_b = _tensor(IIWA_BODY_POS[b_idx], q)
        quat_b = _tensor(IIWA_BODY_QUAT[b_idx], q)
        r_b = _quat_to_matrix(quat_b)
        p_curr = p_curr + torch.matmul(r_curr, pos_b)
        r_curr = torch.matmul(r_curr, r_b)
        origins.append(p_curr)
        axes.append(r_curr[:, :, 2])
        r_curr = torch.matmul(r_curr, _rot_z(q[:, i]))
    pos_ee = _tensor(IIWA_BODY_POS[9], q)
    p_ee = p_curr + torch.matmul(r_curr, pos_ee)
    origins_t = torch.stack(origins, dim=1)
    axes_t = torch.stack(axes, dim=1)
    diff = p_ee.unsqueeze(1) - origins_t
    jac_v = torch.cross(axes_t, diff, dim=-1)
    return p_ee, r_curr, jac_v.transpose(1, 2)


def iiwa_fk_and_jacobian(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute IIWA 7-DoF EE position and geometric position Jacobian."""
    position, _, jacobian = iiwa_fk_pose_and_jacobian(q)
    return position, jacobian


def iiwa_clik(
    desired_pos: torch.Tensor,
    initial_q: torch.Tensor,
    *,
    max_iterations: int = 1000,
    eps: float = 1e-4,
    damp: float = 1e-3,
    max_update_norm: float = 0.1,
    return_iterations: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Solve batched position IK within 95% of the joint range.

    Each lane checks the previous iteration's error and progress, so
    the update from the iteration that first reaches the tolerance is
    still applied.
    """
    q = initial_q.clone()
    lower = _tensor(IIWA_POSITION_LOWER, q)
    upper = _tensor(IIWA_POSITION_UPPER, q)
    lower_limit = (lower + upper) / 2.0 - 0.95 * (upper - lower) / 2.0
    upper_limit = (lower + upper) / 2.0 + 0.95 * (upper - lower) / 2.0
    eye = torch.eye(7, device=q.device, dtype=q.dtype).unsqueeze(0)

    error_norm = torch.full((q.shape[0],), math.inf, dtype=q.dtype, device=q.device)
    progress = torch.zeros_like(error_norm)
    iterations = torch.zeros(q.shape[0], dtype=torch.int32, device=q.device)
    for _ in range(max_iterations):
        active = (error_norm > eps) & (progress <= 20.0)
        if not torch.any(active):
            break
        p_ee, jac = iiwa_fk_and_jacobian(q)
        err = desired_pos - p_ee
        new_error_norm = torch.linalg.vector_norm(err, dim=-1)
        hess = torch.matmul(jac.transpose(1, 2), jac) + damp * eye
        joint_delta = torch.matmul(jac.transpose(1, 2), err.unsqueeze(-1)).squeeze(-1)
        update = torch.linalg.solve(hess, joint_delta)
        update_norm = torch.linalg.vector_norm(update, dim=-1, keepdim=True)
        new_progress = new_error_norm / (update_norm.squeeze(-1) + 1e-16)
        update = torch.where(
            update_norm > max_update_norm, update * (max_update_norm / update_norm), update
        )
        candidate = torch.clamp(q + update, lower_limit, upper_limit)
        q = torch.where(active.unsqueeze(-1), candidate, q)
        error_norm = torch.where(active, new_error_norm, error_norm)
        progress = torch.where(active, new_progress, progress)
        iterations += active.to(iterations.dtype)
    if return_iterations:
        return q, iterations
    return q


def clip_safe_targets(
    previous_command_pos: torch.Tensor,
    desired_pos: torch.Tensor,
    desired_vel: torch.Tensor,
    *,
    physics_dt: float = PHYSICS_DT,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the per-substep position/velocity safety limiter."""
    lower = _tensor(IIWA_POSITION_LOWER, previous_command_pos)
    upper = _tensor(IIWA_POSITION_UPPER, previous_command_pos)
    velocity = _tensor(IIWA_VELOCITY_LIMIT, previous_command_pos)
    min_vel = torch.clamp(-SAFETY_K * (previous_command_pos - lower), -velocity, velocity)
    max_vel = torch.clamp(-SAFETY_K * (previous_command_pos - upper), -velocity, velocity)
    clipped_vel = torch.clamp(desired_vel, min=min_vel, max=max_vel)
    clipped_pos = torch.clamp(
        desired_pos,
        min=previous_command_pos + min_vel * physics_dt,
        max=previous_command_pos + max_vel * physics_dt,
    )
    return clipped_pos, clipped_vel


# The caller supplies the mass-matrix product and bias force from inverse dynamics.
def compute_robot_torque(
    clipped_pos: torch.Tensor,
    clipped_vel: torch.Tensor,
    current_pos: torch.Tensor,
    current_vel: torch.Tensor,
    integral_error: torch.Tensor,
    mass_acceleration: torch.Tensor,
    bias_force: torch.Tensor,
    *,
    physics_dt: float = PHYSICS_DT,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the PID + inverse-dynamics torque and the actuator saturation."""
    kp = _tensor(IIWA_KP, current_pos)
    kd = _tensor(IIWA_KD, current_pos)
    ki = _tensor(IIWA_KI, current_pos)
    new_integral_error = integral_error + ki * (clipped_pos - current_pos) * physics_dt
    unclipped = (
        kp * (clipped_pos - current_pos)
        + kd * (clipped_vel - current_vel)
        + new_integral_error
        + mass_acceleration
        + bias_force
    )
    effort = _tensor(IIWA_EFFORT_LIMIT, current_pos)
    return torch.clamp(unclipped, -effort, effort), unclipped, new_integral_error


def _mass_row_index(row_adr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Lay the sparse mass-matrix products out row by row for a fixed-order sum."""
    counts = row_adr[1:] - row_adr[:-1]
    slot = torch.arange(int(counts.max()), device=row_adr.device)
    valid = slot < counts[:, None]
    index = torch.where(valid, row_adr[:-1, None] + slot, torch.zeros_like(slot))
    return index, None if bool(valid.all()) else valid


def _sum_mass_rows(
    products: torch.Tensor, index: torch.Tensor, valid: torch.Tensor | None
) -> torch.Tensor:
    """Sum each row's products in the same order on every run.

    ``scatter_add_`` adds in a run-dependent order on the GPU, so the torque
    differed in the last bits between two runs with the same seed.
    """
    rows = products[:, index]
    if valid is not None:
        rows = torch.where(valid, rows, torch.zeros_like(rows))
    return rows.sum(dim=-1)


# The controller reads only xmat, M and qfrc_bias of the inverse-dynamics model;
# these stages of forward() compute them (no collision, constraints or solver).
_INVERSE_DYNAMICS_STAGES = ("kinematics", "com_pos", "crb", "com_vel", "rne")


def inverse_dynamics_update(simulation: Simulation) -> Callable[[], None]:
    """Return a call that updates xmat, M and qfrc_bias of ``simulation`` for its qpos/qvel.

    The values equal those of ``simulation.forward()`` bit for bit; the rest of forward()
    is skipped. On CUDA the stages are captured once as a graph, as mjlab does for forward().
    """
    stages = tuple(getattr(mjwarp, name) for name in _INVERSE_DYNAMICS_STAGES)

    def run() -> None:
        for stage in stages:
            stage(simulation.wp_model, simulation.wp_data)

    graph = None
    if simulation.use_cuda_graph:
        gc_enabled = gc.isenabled()
        gc.disable()  # see mjlab's Simulation.create_graph
        try:
            with wp.ScopedDevice(simulation.wp_device):
                with wp.ScopedCapture() as capture:
                    run()
            graph = capture.graph
        finally:
            if gc_enabled:
                gc.enable()

    def update() -> None:
        with wp.ScopedDevice(simulation.wp_device):
            if graph is not None:
                wp.capture_launch(graph)
            else:
                run()

    return update


def _universal_joint_pair(
    rotation_1: torch.Tensor,
    position_1: torch.Tensor,
    velocity_1: torch.Tensor,
    filtered_1: torch.Tensor,
    reference_1: torch.Tensor,
    rotation_2: torch.Tensor,
    position_2: torch.Tensor,
    velocity_2: torch.Tensor,
    filtered_2: torch.Tensor,
    reference_2: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """The universal-joint control of both robots, one call each, for one captured graph."""
    return universal_joint_control(
        rotation_1, position_1, velocity_1, filtered_1, reference_1
    ) + universal_joint_control(rotation_2, position_2, velocity_2, filtered_2, reference_2)


@dataclass
class JointTrajectoryController:
    """Stateful batched controller core used by the single-robot ActionTerm."""

    previous_pos: torch.Tensor
    previous_vel: torch.Tensor
    previous_acc: torch.Tensor
    previous_command_pos: torch.Tensor
    integral_error: torch.Tensor
    interpolation_order: InterpolationOrder = 3
    trajectory: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    substep: int = 0

    @classmethod
    def from_joint_state(
        cls,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
        interpolation_order: InterpolationOrder = 3,
    ) -> JointTrajectoryController:
        zeros = torch.zeros_like(joint_pos)
        return cls(
            previous_pos=joint_pos.clone(),
            previous_vel=joint_vel.clone(),
            previous_acc=zeros.clone(),
            previous_command_pos=joint_pos.clone(),
            integral_error=zeros.clone(),
            interpolation_order=interpolation_order,
        )

    # Use the final reference as the starting state for the next trajectory.
    def process_actions(self, actions: torch.Tensor) -> None:
        self.trajectory = interpolation_trajectory(
            self.previous_pos,
            self.previous_vel,
            self.previous_acc,
            actions,
            self.interpolation_order,
        )
        self.previous_pos = self.trajectory[0][..., -1, :].clone()
        self.previous_vel = self.trajectory[1][..., -1, :].clone()
        self.previous_acc = self.trajectory[2][..., -1, :].clone()
        self.substep = 0

    def next_reference(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.trajectory is None:
            raise RuntimeError("process_actions must be called before next_reference")
        if self.substep >= POLICY_SUBSTEPS:
            raise RuntimeError("all 20 trajectory references have already been consumed")
        reference = tuple(field[..., self.substep, :] for field in self.trajectory)
        self.substep += 1
        return reference

    def clip_targets(
        self, desired_pos: torch.Tensor, desired_vel: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        clipped_pos, clipped_vel = clip_safe_targets(
            self.previous_command_pos, desired_pos, desired_vel
        )
        self.previous_command_pos = clipped_pos.clone()
        return clipped_pos, clipped_vel

    def reset(
        self,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
        env_ids: torch.Tensor | slice,
    ) -> None:
        zeros = torch.zeros_like(joint_pos[env_ids])
        self.previous_pos[env_ids] = joint_pos[env_ids]
        self.previous_vel[env_ids] = joint_vel[env_ids]
        self.previous_acc[env_ids] = zeros
        self.previous_command_pos[env_ids] = joint_pos[env_ids]
        self.integral_error[env_ids] = zeros
        # A vector environment may reset a subset of lanes between policy
        # steps.  Keep the unselected lanes' in-flight references intact and
        # replace only reset lanes with a safe hold trajectory.  The next
        # process_actions call will overwrite every lane as usual.
        if self.trajectory is not None:
            reset_pos = joint_pos[env_ids].unsqueeze(-2).expand(
                -1, POLICY_SUBSTEPS, -1
            )
            self.trajectory[0][env_ids] = reset_pos
            self.trajectory[1][env_ids] = 0.0
            self.trajectory[2][env_ids] = 0.0


@dataclass(kw_only=True)
class JointTrajectoryActionCfg(ActionTermCfg):
    """Configure the single-robot trajectory action (14-D for the cubic order)."""

    interpolation_order: InterpolationOrder = 3

    def build(self, env: ManagerBasedRlEnv) -> JointTrajectoryAction:
        return JointTrajectoryAction(self, env)


# MJLab calls apply_actions once per physics substep.
class JointTrajectoryAction(ActionTerm):
    """MJLab action term that applies the controller on every physics substep."""

    cfg: JointTrajectoryActionCfg
    _entity: Entity

    def __init__(self, cfg: JointTrajectoryActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        robot_names = tuple(f"joint_{index}" for index in range(1, 8))
        universal_names = ("striker_joint_1", "striker_joint_2")
        robot_ids, found_robot = self._entity.find_joints(
            robot_names, preserve_order=True
        )
        universal_ids, found_universal = self._entity.find_joints(
            universal_names, preserve_order=True
        )
        if tuple(found_robot) != robot_names or tuple(found_universal) != universal_names:
            raise ValueError("single Air Hockey entity does not expose the expected joints")
        self._robot_ids = torch.tensor(robot_ids, dtype=torch.long, device=self.device)
        self._universal_ids = torch.tensor(
            universal_ids, dtype=torch.long, device=self.device
        )
        body_ids, body_names = self._entity.find_bodies("striker_joint_link")
        if body_names != ["striker_joint_link"]:
            raise ValueError("striker_joint_link body is required for universal control")
        self._striker_link_body_id = int(
            self._entity.data.indexing.body_ids[body_ids[0]]
        )

        joint_pos = self._entity.data.joint_pos[:, self._robot_ids]
        joint_vel = self._entity.data.joint_vel[:, self._robot_ids]
        self._controller = JointTrajectoryController.from_joint_state(
            joint_pos, joint_vel, cfg.interpolation_order
        )
        self._raw_actions = torch.zeros(
            (self.num_envs, self.action_dim), dtype=torch.float32, device=self.device
        )
        self._filtered_joint_vel = torch.zeros_like(joint_vel)
        self._last_joint_filter_sample = torch.full(
            (self.num_envs,),
            int(getattr(env, "_sim_step_counter", 0)),
            dtype=torch.int64,
            device=self.device,
        )
        self._filtered_universal_vel = torch.zeros(
            (self.num_envs, 2), dtype=torch.float32, device=self.device
        )
        self._previous_universal_pos = self._entity.data.joint_pos[
            :, self._universal_ids
        ].clone()
        self._last_trace: dict[str, torch.Tensor] = {}

        robot_model = get_iiwa_controller_model()
        # The universal-joint control reads the FK of iiwa_only.xml at the
        # current joint angles, i.e. the robot base frame.  The inverse-dynamics
        # forward below already evaluates exactly that model and state.
        self._striker_link_fk_id = robot_model.body("iiwa_1/striker_joint_link").id
        self._inverse_dynamics = Simulation(
            num_envs=self.num_envs,
            cfg=SimulationCfg(),
            model=robot_model,
            device=self.device,
        )
        self._update_inverse_dynamics = inverse_dynamics_update(self._inverse_dynamics)
        self._universal_joint_control = CapturedCall(universal_joint_control)
        wp_model = self._inverse_dynamics.wp_model
        row_adr = torch.as_tensor(
            wp_model.M_mulm_rowadr.numpy(), dtype=torch.long, device=self.device
        )
        self._mass_col = torch.as_tensor(
            wp_model.M_mulm_col.numpy(), dtype=torch.long, device=self.device
        )
        self._mass_adr = torch.as_tensor(
            wp_model.M_mulm_madr.numpy(), dtype=torch.long, device=self.device
        )
        self._mass_index, self._mass_valid = _mass_row_index(row_adr)

    @property
    def action_dim(self) -> int:
        return interpolation_action_dim(self.cfg.interpolation_order)

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def last_trace(self) -> dict[str, torch.Tensor]:
        """Read-only-by-convention snapshot of the latest controller substep."""
        return self._last_trace

    @property
    def filtered_joint_velocity(self) -> torch.Tensor:
        """Filtered IIWA joint velocity, finalized for the current sim state."""
        self.finalize_joint_velocity_filter()
        return self._filtered_joint_vel

    # Filter each physics-step velocity once for both control and observations.
    def _update_joint_velocity_filter(self, sample: int) -> None:
        update = sample > self._last_joint_filter_sample
        robot_raw_vel = self._entity.data.joint_vel[:, self._robot_ids]
        candidate = (
            VELOCITY_FILTER_RATIO * robot_raw_vel
            + (1.0 - VELOCITY_FILTER_RATIO) * self._filtered_joint_vel
        )
        self._filtered_joint_vel = torch.where(
            update.unsqueeze(-1), candidate, self._filtered_joint_vel
        )
        self._last_joint_filter_sample = torch.where(
            update,
            torch.full_like(self._last_joint_filter_sample, sample),
            self._last_joint_filter_sample,
        )

    def finalize_joint_velocity_filter(self) -> None:
        """Consume the post-integration velocity exactly once for observation."""
        counter = getattr(self._env, "_sim_step_counter", 0)
        self._update_joint_velocity_filter(counter)

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape != self._raw_actions.shape:
            raise ValueError(
                f"expected actions shaped {tuple(self._raw_actions.shape)}, "
                f"got {tuple(actions.shape)}"
            )
        self._raw_actions[:] = actions
        self._controller.process_actions(actions)

    def _multiply_robot_mass(self, acceleration: torch.Tensor) -> torch.Tensor:
        mass_values = self._inverse_dynamics.data.M[:, self._mass_adr]
        products = mass_values * acceleration[:, self._mass_col]
        return _sum_mass_rows(products, self._mass_index, self._mass_valid)

    def apply_actions(self) -> None:
        q_ref, dq_ref, ddq_ref = self._controller.next_reference()
        robot_pos = self._entity.data.joint_pos[:, self._robot_ids]
        counter = getattr(self._env, "_sim_step_counter", 0)
        self._update_joint_velocity_filter(max(0, counter - 1))
        clipped_pos, clipped_vel = self._controller.clip_targets(q_ref, dq_ref)
        clipped_acc = ddq_ref

        # The inverse-dynamics forward also gives the rotation for universal-joint control.
        self._inverse_dynamics.data.qpos[:] = robot_pos
        self._inverse_dynamics.data.qvel[:] = self._filtered_joint_vel
        self._update_inverse_dynamics()
        rotation = self._inverse_dynamics.data.xmat[:, self._striker_link_fk_id].clone()
        mass_acceleration = self._multiply_robot_mass(clipped_acc)
        bias = self._inverse_dynamics.data.qfrc_bias
        torque, torque_unclipped, self._controller.integral_error = compute_robot_torque(
            clipped_pos,
            clipped_vel,
            robot_pos,
            self._filtered_joint_vel,
            self._controller.integral_error,
            mass_acceleration,
            bias,
        )
        self._entity.set_joint_effort_target(torque, joint_ids=self._robot_ids)

        universal_pos = self._entity.data.joint_pos[:, self._universal_ids]
        universal_vel = self._entity.data.joint_vel[:, self._universal_ids]
        universal_desired, self._filtered_universal_vel, universal_torque = (
            self._universal_joint_control(
                rotation,
                universal_pos,
                universal_vel,
                self._filtered_universal_vel,
                self._previous_universal_pos,
            )
        )
        self._previous_universal_pos = universal_pos.clone()
        self._entity.set_joint_effort_target(
            universal_torque, joint_ids=self._universal_ids
        )
        self._last_trace = {
            "q_ref": q_ref.detach().clone(),
            "dq_ref": dq_ref.detach().clone(),
            "ddq_ref": ddq_ref.detach().clone(),
            "clipped_pos": clipped_pos.detach().clone(),
            "clipped_vel": clipped_vel.detach().clone(),
            "robot_torque": torque.detach().clone(),
            "robot_torque_unclipped": torque_unclipped.detach().clone(),
            "i_error": self._controller.integral_error.detach().clone(),
            "filtered_universal_velocity": self._filtered_universal_vel.detach().clone(),
            "universal_position_desired": universal_desired.detach().clone(),
            "universal_torque": universal_torque.detach().clone(),
        }

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        robot_pos = self._entity.data.joint_pos[:, self._robot_ids]
        robot_vel = self._entity.data.joint_vel[:, self._robot_ids]
        self._controller.reset(robot_pos, robot_vel, env_ids)
        self._raw_actions[env_ids] = 0.0
        self._filtered_joint_vel[env_ids] = 0.0
        self._last_joint_filter_sample[env_ids] = int(
            getattr(self._env, "_sim_step_counter", 0)
        )
        self._filtered_universal_vel[env_ids] = 0.0
        # The wrap reference of the universal joint restarts at zero.
        self._previous_universal_pos[env_ids] = 0.0
        self._last_trace = {}


@dataclass(kw_only=True)
class DoubleJointTrajectoryActionCfg(ActionTermCfg):
    """Configure the two-robot 14-D position/velocity trajectory action."""

    interpolation_order: InterpolationOrder = 3
    opponent_interpolation_order: InterpolationOrder = -1
    external_opponent: bool = False

    def build(self, env: ManagerBasedRlEnv) -> DoubleJointTrajectoryAction:
        return DoubleJointTrajectoryAction(self, env)


class DoubleJointTrajectoryAction(ActionTerm):
    """ActionTerm controlling two IIWA arms and four universal joints.

    Learner inputs 14-D action for Robot 1; default opponent action is generated
    internally at 50 Hz using deterministic IK.
    """

    cfg: DoubleJointTrajectoryActionCfg
    _entity: Entity

    def __init__(self, cfg: DoubleJointTrajectoryActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        # In double scene, entity joint names are:
        # 0..6: robot 1 joints, 7..8: robot 1 universal joints
        # 9..15: robot 2 joints, 16..17: robot 2 universal joints
        # 18..20: puck joints
        self._robot1_ids = torch.arange(0, 7, dtype=torch.long, device=self.device)
        self._u1_ids = torch.tensor([7, 8], dtype=torch.long, device=self.device)
        self._robot2_ids = torch.arange(9, 16, dtype=torch.long, device=self.device)
        self._u2_ids = torch.tensor([16, 17], dtype=torch.long, device=self.device)

        body_ids, body_names = self._entity.find_bodies("striker_joint_link")
        if len(body_ids) != 2:
            raise ValueError("expected 2 striker_joint_link bodies in double arena")
        self._striker_link1_body_id = int(
            self._entity.data.indexing.body_ids[body_ids[0]]
        )
        self._striker_link2_body_id = int(
            self._entity.data.indexing.body_ids[body_ids[1]]
        )

        joint_pos1 = self._entity.data.joint_pos[:, self._robot1_ids]
        joint_vel1 = self._entity.data.joint_vel[:, self._robot1_ids]
        joint_pos2 = self._entity.data.joint_pos[:, self._robot2_ids]
        joint_vel2 = self._entity.data.joint_vel[:, self._robot2_ids]


        self._prev_pos_1 = joint_pos1.clone()
        self._prev_vel_1 = joint_vel1.clone()
        self._prev_acc_1 = torch.zeros_like(joint_pos1)
        self._prev_cmd_pos_1 = joint_pos1.clone()
        self._i_error_1 = torch.zeros_like(joint_pos1)

        self._prev_pos_2 = joint_pos2.clone()
        self._prev_vel_2 = joint_vel2.clone()
        self._prev_acc_2 = torch.zeros_like(joint_pos2)
        self._prev_cmd_pos_2 = joint_pos2.clone()
        self._i_error_2 = torch.zeros_like(joint_pos2)

        self._trajectory_1: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._trajectory_2: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._substep = 0

        self._opponent_phase = torch.full(
            (self.num_envs,), math.pi / 2.0, dtype=torch.float32, device=self.device
        )
        self._opponent_ik_iterations = torch.zeros(
            self.num_envs, dtype=torch.int32, device=self.device
        )
        init_q_t = _tensor(DEFAULT_OPPONENT_INIT_Q, joint_pos2).expand(self.num_envs, 7)
        self._opponent_prev_joint_pos = init_q_t.clone()
        self._opponent_policy_action = torch.zeros(
            (self.num_envs, 2, 7), dtype=torch.float32, device=self.device
        )

        self._raw_actions = torch.zeros(
            (self.num_envs, self.action_dim), dtype=torch.float32, device=self.device
        )
        self._filtered_joint_vel_1 = torch.zeros_like(joint_vel1)
        self._filtered_joint_vel_2 = torch.zeros_like(joint_vel2)
        self._last_joint_filter_sample = torch.full(
            (self.num_envs,),
            int(getattr(env, "_sim_step_counter", 0)),
            dtype=torch.int64,
            device=self.device,
        )

        self._filtered_u_vel_1 = torch.zeros(
            (self.num_envs, 2), dtype=torch.float32, device=self.device
        )
        self._filtered_u_vel_2 = torch.zeros(
            (self.num_envs, 2), dtype=torch.float32, device=self.device
        )
        self._prev_u_pos_1 = self._entity.data.joint_pos[:, self._u1_ids].clone()
        self._prev_u_pos_2 = self._entity.data.joint_pos[:, self._u2_ids].clone()
        self._last_trace: dict[str, torch.Tensor] = {}

        robot_model = get_iiwa_controller_model()
        # The universal-joint control reads the FK of iiwa_only.xml at the
        # current joint angles, i.e. the robot base frame.  The inverse-dynamics
        # forward below already evaluates exactly that model and state.
        self._striker_link_fk_id = robot_model.body("iiwa_1/striker_joint_link").id
        self._inverse_dynamics = Simulation(
            num_envs=self.num_envs,
            cfg=SimulationCfg(),
            model=robot_model,
            device=self.device,
        )
        self._update_inverse_dynamics = inverse_dynamics_update(self._inverse_dynamics)
        self._universal_joint_pair = CapturedCall(_universal_joint_pair)
        wp_model = self._inverse_dynamics.wp_model
        row_adr = torch.as_tensor(
            wp_model.M_mulm_rowadr.numpy(), dtype=torch.long, device=self.device
        )
        self._mass_col = torch.as_tensor(
            wp_model.M_mulm_col.numpy(), dtype=torch.long, device=self.device
        )
        self._mass_adr = torch.as_tensor(
            wp_model.M_mulm_madr.numpy(), dtype=torch.long, device=self.device
        )
        self._mass_index, self._mass_valid = _mass_row_index(row_adr)

    # The incoming action includes the external opponent's targets after the learner's.
    @property
    def action_dim(self) -> int:
        learner = interpolation_action_dim(self.cfg.interpolation_order)
        opponent = (
            interpolation_action_dim(self.cfg.opponent_interpolation_order)
            if self.cfg.external_opponent
            else 0
        )
        return learner + opponent

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def last_trace(self) -> dict[str, torch.Tensor]:
        # A caller retaining a trace must not see the next substep overwrite it.
        if hasattr(self, "_pair_graph") and self._last_trace is self._pair_graph.worker._last_trace:
            self._last_trace = {k: v.clone() for k, v in self._last_trace.items()}
        return self._last_trace

    @property
    def filtered_joint_velocity(self) -> torch.Tensor:
        """Filtered joint velocity of Robot 1."""
        self.finalize_joint_velocity_filter()
        return self._filtered_joint_vel_1

    @property
    def filtered_joint_velocity_opponent(self) -> torch.Tensor:
        """Filtered joint velocity of Robot 2."""
        self.finalize_joint_velocity_filter()
        return self._filtered_joint_vel_2

    @property
    def filtered_joint_velocities(self) -> torch.Tensor:
        """Concatenated 14-D filtered joint velocity for both robots."""
        self.finalize_joint_velocity_filter()
        return torch.cat((self._filtered_joint_vel_1, self._filtered_joint_vel_2), dim=-1)

    def _update_joint_velocity_filter(self, sample: int) -> None:
        update = sample > self._last_joint_filter_sample
        r1_vel = self._entity.data.joint_vel[:, self._robot1_ids]
        r2_vel = self._entity.data.joint_vel[:, self._robot2_ids]
        candidate_1 = (
            VELOCITY_FILTER_RATIO * r1_vel
            + (1.0 - VELOCITY_FILTER_RATIO) * self._filtered_joint_vel_1
        )
        candidate_2 = (
            VELOCITY_FILTER_RATIO * r2_vel
            + (1.0 - VELOCITY_FILTER_RATIO) * self._filtered_joint_vel_2
        )
        mask = update.unsqueeze(-1)
        self._filtered_joint_vel_1 = torch.where(mask, candidate_1, self._filtered_joint_vel_1)
        self._filtered_joint_vel_2 = torch.where(mask, candidate_2, self._filtered_joint_vel_2)
        self._last_joint_filter_sample = torch.where(
            update,
            torch.full_like(self._last_joint_filter_sample, sample),
            self._last_joint_filter_sample,
        )

    def finalize_joint_velocity_filter(self) -> None:
        counter = getattr(self._env, "_sim_step_counter", 0)
        self._update_joint_velocity_filter(counter)

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape != self._raw_actions.shape:
            raise ValueError(
                f"expected actions shaped {tuple(self._raw_actions.shape)}, "
                f"got {tuple(actions.shape)}"
            )
        self._raw_actions[:] = actions

        learner_dim = interpolation_action_dim(self.cfg.interpolation_order)
        learner_action = actions[:, :learner_dim]
        self._trajectory_1 = interpolation_trajectory(
            self._prev_pos_1,
            self._prev_vel_1,
            self._prev_acc_1,
            learner_action,
            self.cfg.interpolation_order,
        )
        self._prev_pos_1 = self._trajectory_1[0][..., -1, :].clone()
        self._prev_vel_1 = self._trajectory_1[1][..., -1, :].clone()
        self._prev_acc_1 = self._trajectory_1[2][..., -1, :].clone()

        if self.cfg.external_opponent:
            opponent_action = actions[:, learner_dim:]
            self._opponent_policy_action = opponent_action.clone()
        else:
            # Follow a Cartesian trajectory that starts at a phase of pi/2.
            self._opponent_phase += 3.0 * POLICY_DT
            t = self._opponent_phase
            cart_pos = torch.stack(
                (
                    0.1 * torch.sin(t) * torch.cos(t) + 0.65,
                    0.16 * torch.cos(t),
                    torch.full_like(t, 0.1645),
                ),
                dim=-1,
            )
            q_des_2, self._opponent_ik_iterations = iiwa_clik(
                cart_pos,
                self._opponent_prev_joint_pos,
                return_iterations=True,
            )
            dq_des_2 = (q_des_2 - self._opponent_prev_joint_pos) / POLICY_DT
            self._opponent_prev_joint_pos = q_des_2.clone()
            opponent_action = endpoint_action(
                self.cfg.opponent_interpolation_order,
                self._prev_pos_2,
                self._prev_vel_2,
                q_des_2,
                dq_des_2,
            )
            self._opponent_policy_action = torch.stack((q_des_2, dq_des_2), dim=1)

        self._trajectory_2 = interpolation_trajectory(
            self._prev_pos_2,
            self._prev_vel_2,
            self._prev_acc_2,
            opponent_action,
            self.cfg.opponent_interpolation_order,
        )
        self._prev_pos_2 = self._trajectory_2[0][..., -1, :].clone()
        self._prev_vel_2 = self._trajectory_2[1][..., -1, :].clone()
        self._prev_acc_2 = self._trajectory_2[2][..., -1, :].clone()
        self._substep = 0

    def _multiply_robot_mass(self, acceleration: torch.Tensor) -> torch.Tensor:
        mass_values = self._inverse_dynamics.data.M[:, self._mass_adr]
        products = mass_values * acceleration[:, self._mass_col]
        return _sum_mass_rows(products, self._mass_index, self._mass_valid)

    def apply_actions(self) -> None:
        if self._trajectory_1 is None or self._trajectory_2 is None:
            raise RuntimeError("process_actions must be called before apply_actions")
        q_ref_1 = self._trajectory_1[0][..., self._substep, :]
        dq_ref_1 = self._trajectory_1[1][..., self._substep, :]
        ddq_ref_1 = self._trajectory_1[2][..., self._substep, :]

        q_ref_2 = self._trajectory_2[0][..., self._substep, :]
        dq_ref_2 = self._trajectory_2[1][..., self._substep, :]
        ddq_ref_2 = self._trajectory_2[2][..., self._substep, :]
        self._substep += 1

        counter = getattr(self._env, "_sim_step_counter", 0)
        self._update_joint_velocity_filter(max(0, counter - 1))

        refs = (q_ref_1, dq_ref_1, ddq_ref_1, q_ref_2, dq_ref_2, ddq_ref_2)
        if isinstance(self, TournamentJointTrajectoryAction) and q_ref_1.is_cuda:
            if not hasattr(self, "_pair_graph"):
                self._pair_graph = _TournamentControlGraph(self)
            self._pair_graph.run(self, refs)
        else:
            self._control_pair(*refs)

    def _control_pair(self, q_ref_1, dq_ref_1, ddq_ref_1, q_ref_2, dq_ref_2, ddq_ref_2):
        pos_1 = self._entity.data.joint_pos[:, self._robot1_ids]
        pos_2 = self._entity.data.joint_pos[:, self._robot2_ids]

        clipped_pos_1, clipped_vel_1 = clip_safe_targets(self._prev_cmd_pos_1, q_ref_1, dq_ref_1)
        self._prev_cmd_pos_1 = clipped_pos_1.clone()
        clipped_pos_2, clipped_vel_2 = clip_safe_targets(self._prev_cmd_pos_2, q_ref_2, dq_ref_2)
        self._prev_cmd_pos_2 = clipped_pos_2.clone()

        acc_1, acc_2 = ddq_ref_1, ddq_ref_2

        # Robot 1 inverse dynamics and torque
        self._inverse_dynamics.data.qpos[:].copy_(pos_1)
        self._inverse_dynamics.data.qvel[:].copy_(self._filtered_joint_vel_1)
        self._update_inverse_dynamics()
        rot_1 = self._inverse_dynamics.data.xmat[:, self._striker_link_fk_id].clone()
        mass_acc_1 = self._multiply_robot_mass(acc_1)
        bias_1 = self._inverse_dynamics.data.qfrc_bias
        torque_1, unclipped_1, self._i_error_1 = compute_robot_torque(
            clipped_pos_1,
            clipped_vel_1,
            pos_1,
            self._filtered_joint_vel_1,
            self._i_error_1,
            mass_acc_1,
            bias_1,
        )
        self._entity.set_joint_effort_target(torque_1, joint_ids=self._robot1_ids)

        # Robot 2 inverse dynamics and torque
        self._inverse_dynamics.data.qpos[:].copy_(pos_2)
        self._inverse_dynamics.data.qvel[:].copy_(self._filtered_joint_vel_2)
        self._update_inverse_dynamics()
        rot_2 = self._inverse_dynamics.data.xmat[:, self._striker_link_fk_id].clone()
        mass_acc_2 = self._multiply_robot_mass(acc_2)
        bias_2 = self._inverse_dynamics.data.qfrc_bias
        torque_2, unclipped_2, self._i_error_2 = compute_robot_torque(
            clipped_pos_2,
            clipped_vel_2,
            pos_2,
            self._filtered_joint_vel_2,
            self._i_error_2,
            mass_acc_2,
            bias_2,
        )
        self._entity.set_joint_effort_target(torque_2, joint_ids=self._robot2_ids)

        # Universal joints of both robots, in one call.
        # The wrap check of both robots compares against Robot 1's previous angles.
        u_pos_1 = self._entity.data.joint_pos[:, self._u1_ids]
        u_vel_1 = self._entity.data.joint_vel[:, self._u1_ids]
        u_pos_2 = self._entity.data.joint_pos[:, self._u2_ids]
        u_vel_2 = self._entity.data.joint_vel[:, self._u2_ids]
        (
            u_des_1, self._filtered_u_vel_1, u_torque_1,
            u_des_2, self._filtered_u_vel_2, u_torque_2,
        ) = self._universal_joint_pair(
            rot_1, u_pos_1, u_vel_1, self._filtered_u_vel_1, self._prev_u_pos_1,
            rot_2, u_pos_2, u_vel_2, self._filtered_u_vel_2, self._prev_u_pos_1,
        )
        self._prev_u_pos_1 = u_pos_1.clone()
        self._prev_u_pos_2 = u_pos_2.clone()
        self._entity.set_joint_effort_target(u_torque_1, joint_ids=self._u1_ids)
        self._entity.set_joint_effort_target(u_torque_2, joint_ids=self._u2_ids)

        self._last_trace = {
            "q_ref": torch.cat((q_ref_1, q_ref_2), dim=-1).detach().clone(),
            "dq_ref": torch.cat((dq_ref_1, dq_ref_2), dim=-1).detach().clone(),
            "ddq_ref": torch.cat((ddq_ref_1, ddq_ref_2), dim=-1).detach().clone(),
            "clipped_pos": torch.cat((clipped_pos_1, clipped_pos_2), dim=-1).detach().clone(),
            "clipped_vel": torch.cat((clipped_vel_1, clipped_vel_2), dim=-1).detach().clone(),
            "robot_torque": torch.cat((torque_1, torque_2), dim=-1).detach().clone(),
            "robot_torque_unclipped": torch.cat((unclipped_1, unclipped_2), dim=-1).detach().clone(),
            "i_error": torch.cat((self._i_error_1, self._i_error_2), dim=-1).detach().clone(),
            "filtered_universal_velocity": torch.cat((self._filtered_u_vel_1, self._filtered_u_vel_2), dim=-1).detach().clone(),
            "universal_position_desired": torch.cat((u_des_1, u_des_2), dim=-1).detach().clone(),
            "universal_torque": torch.cat((u_torque_1, u_torque_2), dim=-1).detach().clone(),
            "opponent_policy_action": self._opponent_policy_action.detach().clone(),
            "opponent_phase": self._opponent_phase.detach().clone(),
            "opponent_ik_iterations": self._opponent_ik_iterations.detach().clone(),
        }

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        joint_pos1 = self._entity.data.joint_pos[:, self._robot1_ids]
        joint_vel1 = self._entity.data.joint_vel[:, self._robot1_ids]
        joint_pos2 = self._entity.data.joint_pos[:, self._robot2_ids]
        joint_vel2 = self._entity.data.joint_vel[:, self._robot2_ids]

        zeros_1 = torch.zeros_like(joint_pos1[env_ids])
        self._prev_pos_1[env_ids] = joint_pos1[env_ids]
        self._prev_vel_1[env_ids] = joint_vel1[env_ids]
        self._prev_acc_1[env_ids] = zeros_1
        self._prev_cmd_pos_1[env_ids] = joint_pos1[env_ids]
        self._i_error_1[env_ids] = zeros_1

        zeros_2 = torch.zeros_like(joint_pos2[env_ids])
        self._prev_pos_2[env_ids] = joint_pos2[env_ids]
        self._prev_vel_2[env_ids] = joint_vel2[env_ids]
        self._prev_acc_2[env_ids] = zeros_2
        self._prev_cmd_pos_2[env_ids] = joint_pos2[env_ids]
        self._i_error_2[env_ids] = zeros_2

        self._opponent_phase[env_ids] = math.pi / 2.0
        self._opponent_ik_iterations[env_ids] = 0
        init_q = _tensor(DEFAULT_OPPONENT_INIT_Q, joint_pos2)
        self._opponent_prev_joint_pos[env_ids] = init_q
        self._opponent_policy_action[env_ids] = 0.0

        self._raw_actions[env_ids] = 0.0
        self._filtered_joint_vel_1[env_ids] = 0.0
        self._filtered_joint_vel_2[env_ids] = 0.0
        self._last_joint_filter_sample[env_ids] = int(
            getattr(self._env, "_sim_step_counter", 0)
        )

        self._filtered_u_vel_1[env_ids] = 0.0
        self._filtered_u_vel_2[env_ids] = 0.0
        # The wrap references of the universal joints restart at zero.
        self._prev_u_pos_1[env_ids] = 0.0
        self._prev_u_pos_2[env_ids] = 0.0
        # Do not invalidate the shared batched trajectory for a partial reset.
        # Reset lanes receive a safe hold reference while all other lanes keep
        # their current substep and interpolation state.
        if self._trajectory_1 is not None:
            reset_pos_1 = joint_pos1[env_ids].unsqueeze(-2).expand(
                -1, POLICY_SUBSTEPS, -1
            )
            self._trajectory_1[0][env_ids] = reset_pos_1
            self._trajectory_1[1][env_ids] = 0.0
            self._trajectory_1[2][env_ids] = 0.0
        if self._trajectory_2 is not None:
            reset_pos_2 = joint_pos2[env_ids].unsqueeze(-2).expand(
                -1, POLICY_SUBSTEPS, -1
            )
            self._trajectory_2[0][env_ids] = reset_pos_2
            self._trajectory_2[1][env_ids] = 0.0
            self._trajectory_2[2][env_ids] = 0.0
        self._last_trace = {}


# Tournament actions supply the targets for both robots.
@dataclass(kw_only=True)
class TournamentJointTrajectoryActionCfg(ActionTermCfg):
    """Configure externally controlled cubic trajectories for both robots."""

    interpolation_order: tuple[InterpolationOrder, InterpolationOrder] = (3, 3)

    def build(self, env: ManagerBasedRlEnv) -> TournamentJointTrajectoryAction:
        return TournamentJointTrajectoryAction(self, env)


class TournamentJointTrajectoryAction(DoubleJointTrajectoryAction):
    """28-D Tournament adapter: ``[q1, dq1, q2, dq2]``."""

    cfg: TournamentJointTrajectoryActionCfg

    @property
    def action_dim(self) -> int:
        return sum(interpolation_action_dim(order) for order in self.cfg.interpolation_order)

    def process_actions(self, actions: torch.Tensor) -> None:
        if actions.shape != self._raw_actions.shape:
            raise ValueError(
                f"expected actions shaped {tuple(self._raw_actions.shape)}, "
                f"got {tuple(actions.shape)}"
            )
        self._raw_actions[:] = actions
        first_dim = interpolation_action_dim(self.cfg.interpolation_order[0])
        action_1 = actions[:, :first_dim]
        action_2 = actions[:, first_dim:]

        self._trajectory_1 = interpolation_trajectory(
            self._prev_pos_1,
            self._prev_vel_1,
            self._prev_acc_1,
            action_1,
            self.cfg.interpolation_order[0],
        )
        self._prev_pos_1 = self._trajectory_1[0][..., -1, :].clone()
        self._prev_vel_1 = self._trajectory_1[1][..., -1, :].clone()
        self._prev_acc_1 = self._trajectory_1[2][..., -1, :].clone()

        self._trajectory_2 = interpolation_trajectory(
            self._prev_pos_2,
            self._prev_vel_2,
            self._prev_acc_2,
            action_2,
            self.cfg.interpolation_order[1],
        )
        self._prev_pos_2 = self._trajectory_2[0][..., -1, :].clone()
        self._prev_vel_2 = self._trajectory_2[1][..., -1, :].clone()
        self._prev_acc_2 = self._trajectory_2[2][..., -1, :].clone()
        self._opponent_policy_action = action_2.reshape(
            (actions.shape[0],) + interpolation_action_shape(self.cfg.interpolation_order[1])
        ).clone()
        self._substep = 0

class _TournamentControlGraph:
    """Experimental fixed-scene controller. Only the owner advances its CPU filter and clock."""

    _state = (
        "_prev_cmd_pos_1", "_prev_cmd_pos_2", "_i_error_1", "_i_error_2",
        "_filtered_u_vel_1", "_filtered_u_vel_2", "_prev_u_pos_1", "_prev_u_pos_2",
    )
    _inputs = _state + (
        "_filtered_joint_vel_1", "_filtered_joint_vel_2", "_opponent_policy_action",
        "_opponent_phase", "_opponent_ik_iterations",
    )

    def __init__(self, owner):
        from copy import copy
        # The shallow copy shares the fixed scene, effort targets and inverse
        # dynamics scratch buffers. Replay receives new state tensors each time.
        self.worker = copy(owner)
        self.worker._universal_joint_pair = _universal_joint_pair
        self.worker._update_inverse_dynamics = self._inverse
        self.call = CapturedCall(self._run)

    def _inverse(self):
        sim = self.worker._inverse_dynamics
        for stage in _INVERSE_DYNAMICS_STAGES:
            getattr(mjwarp, stage)(sim.wp_model, sim.wp_data)

    def _run(self, *args):
        for name, value in zip(self._inputs, args[6:], strict=True):
            setattr(self.worker, name, value)
        with wp.ScopedStream(wp.stream_from_torch(args[0].device), sync_enter=False, sync_exit=False):
            self.worker._control_pair(*args[:6])
        # Reuse the same buffers as recurrent inputs on the next replay.
        state = args[6:6 + len(self._state)]
        for name, static in zip(self._state, state, strict=True):
            static.copy_(getattr(self.worker, name))
        return state

    def run(self, owner, refs):
        state = self.call.replay(*refs, *(getattr(owner, name) for name in self._inputs))
        if state is None:
            owner._control_pair(*refs)
            return
        for name, value in zip(self._state, state, strict=True):
            setattr(owner, name, value)
        owner._last_trace = self.worker._last_trace
