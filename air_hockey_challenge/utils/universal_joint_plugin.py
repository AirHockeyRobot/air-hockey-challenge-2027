"""Torch implementation of the two-axis universal-joint controller.

All MJLab position-control action terms call this controller each substep.
"""

from __future__ import annotations

import torch

VELOCITY_FILTER_RATIO = 0.273


def universal_joint_control(
    rotation: torch.Tensor,
    universal_pos: torch.Tensor,
    universal_vel: torch.Tensor,
    previous_filtered_vel: torch.Tensor,
    previous_universal_pos: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mallet-upright target and filtered PD torque of the universal joint.

    ``rotation`` must be the striker_joint_link orientation in the robot base
    frame, computed with the FK of ``iiwa_only.xml``.
    """
    if rotation.shape[-2:] != (3, 3):
        raise ValueError("rotation must end in a 3x3 matrix")
    v_x = rotation[..., :, 0]
    v_y = rotation[..., :, 1]
    zero = torch.zeros_like(v_y[..., 0])
    x_desired = torch.stack((-v_y[..., 1], v_y[..., 0], zero), dim=-1)
    q1 = torch.atan2(
        torch.sum(torch.linalg.cross(v_x, x_desired) * v_y, dim=-1),
        torch.sum(v_x * x_desired, dim=-1),
    )
    if previous_universal_pos is not None:
        delta = q1 - previous_universal_pos[..., 0]
        q1 = torch.where(torch.abs(delta) > torch.pi, q1 - torch.sign(delta) * 2.0 * torch.pi, q1)

    w = torch.zeros_like(rotation)
    w[..., 0, 1] = -v_y[..., 2]
    w[..., 0, 2] = v_y[..., 1]
    w[..., 1, 0] = v_y[..., 2]
    w[..., 1, 2] = -v_y[..., 0]
    w[..., 2, 0] = -v_y[..., 1]
    w[..., 2, 1] = v_y[..., 0]
    # The controller of the 2025 edition squares w elementwise.
    w_squared = w.square()
    r = torch.eye(3, dtype=rotation.dtype, device=rotation.device) + w * torch.sin(q1)[..., None, None] + w_squared * (1.0 - torch.cos(q1))[..., None, None]
    v_x_rotated = torch.matmul(r, v_x.unsqueeze(-1)).squeeze(-1)
    y_desired = torch.stack((v_x_rotated[..., 1], -v_x_rotated[..., 0], zero), dim=-1)
    q2 = torch.atan2(
        torch.sum(torch.linalg.cross(v_y, y_desired) * v_x_rotated, dim=-1),
        torch.sum(v_y * y_desired, dim=-1),
    )
    if previous_universal_pos is not None:
        delta = q2 - previous_universal_pos[..., 1]
        q2 = torch.where(torch.abs(delta) > torch.pi, q2 - torch.sign(delta) * 2.0 * torch.pi, q2)

    limit = 0.95 * torch.pi / 2.0
    desired = torch.stack((q1.clamp(-limit, limit), q2.clamp(-limit, limit)), dim=-1)
    filtered_vel = VELOCITY_FILTER_RATIO * universal_vel + (1.0 - VELOCITY_FILTER_RATIO) * previous_filtered_vel
    torque = 4.0 * (desired - universal_pos) - 0.31 * filtered_vel
    return desired, filtered_vel, torque.clamp(-10.0, 10.0)
