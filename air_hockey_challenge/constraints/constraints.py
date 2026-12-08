"""Batched Air Hockey Challenge constraints and analytical Jacobians."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch

from air_hockey_challenge.environments.position_control import (
    IIWA_BODY_POS,
    IIWA_BODY_QUAT,
    IIWA_POSITION_LOWER,
    IIWA_POSITION_UPPER,
    IIWA_VELOCITY_LIMIT,
    NUM_ROBOT_JOINTS,
    _quat_to_matrix,
    _rot_z,
    _tensor,
    iiwa_fk_and_jacobian,
)

ConstraintMap = dict[str, torch.Tensor]

_TABLE_LENGTH = 1.948
_TABLE_WIDTH = 1.038
_MALLET_RADIUS = 0.04815
_ROBOT_BASE_X = -1.51
_EE_DESIRED_HEIGHT = 0.1645
_EE_HEIGHT_TOLERANCE = 0.02
_LINK_MIN_HEIGHT = 0.25


def _validate_state(q: torch.Tensor, dq: torch.Tensor) -> None:
    if q.shape != dq.shape or q.ndim < 1 or q.shape[-1] != NUM_ROBOT_JOINTS:
        raise ValueError(
            "q and dq must have equal shapes ending in seven IIWA joints; "
            f"got {tuple(q.shape)} and {tuple(dq.shape)}"
        )
    if q.device != dq.device or q.dtype != dq.dtype:
        raise ValueError("q and dq must use the same device and dtype")


def _flatten_leading(value: torch.Tensor) -> tuple[torch.Tensor, torch.Size]:
    leading = value.shape[:-1]
    return value.reshape(-1, value.shape[-1]), leading


def iiwa_link_position_and_jacobian(
    q: torch.Tensor, link_index: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the origin and position Jacobian of IIWA link 1..7."""
    if q.ndim != 2 or q.shape[-1] != NUM_ROBOT_JOINTS:
        raise ValueError("q must be shaped (batch, 7)")
    if link_index not in range(1, 8):
        raise ValueError("link_index must be in [1, 7]")

    batch = q.shape[0]
    rotation = torch.eye(3, dtype=q.dtype, device=q.device).expand(batch, 3, 3)
    position = torch.zeros(batch, 3, dtype=q.dtype, device=q.device)
    origins: list[torch.Tensor] = []
    axes: list[torch.Tensor] = []
    link_position: torch.Tensor | None = None

    for index in range(NUM_ROBOT_JOINTS):
        body_index = index + 2
        body_position = _tensor(IIWA_BODY_POS[body_index], q)
        body_rotation = _quat_to_matrix(_tensor(IIWA_BODY_QUAT[body_index], q))
        position = position + torch.matmul(rotation, body_position)
        rotation = torch.matmul(rotation, body_rotation)
        origins.append(position)
        axes.append(rotation[:, :, 2])
        if index + 1 == link_index:
            link_position = position
        rotation = torch.matmul(rotation, _rot_z(q[:, index]))

    assert link_position is not None
    origins_tensor = torch.stack(origins, dim=1)
    axes_tensor = torch.stack(axes, dim=1)
    displacement = link_position.unsqueeze(1) - origins_tensor
    jacobian = torch.cross(axes_tensor, displacement, dim=-1)
    active = torch.arange(NUM_ROBOT_JOINTS, device=q.device) < (link_index - 1)
    jacobian = jacobian * active.reshape(1, -1, 1)
    return link_position, jacobian.transpose(1, 2)


class ConstraintSet:
    """The challenge constraints, evaluated on NumPy arrays or batched Torch tensors.

    Positive values denote violations. Jacobian columns are ordered as
    ``[dc/dq, dc/ddq]`` where the second block differentiates with respect to
    the joint velocity.
    """

    names = ("joint_pos_constr", "joint_vel_constr", "ee_constr", "link_constr")

    def fun(
        self, q: torch.Tensor | np.ndarray, dq: torch.Tensor | np.ndarray
    ) -> ConstraintMap | dict[str, np.ndarray]:
        numpy_input = isinstance(q, np.ndarray)
        if numpy_input != isinstance(dq, np.ndarray):
            raise TypeError("q and dq must both be Torch tensors or NumPy arrays")
        if numpy_input:
            q_tensor = torch.as_tensor(q)
            dq_tensor = torch.as_tensor(dq)
            result = self._fun_torch(q_tensor, dq_tensor)
            return {name: value.numpy() for name, value in result.items()}
        assert isinstance(q, torch.Tensor) and isinstance(dq, torch.Tensor)
        return self._fun_torch(q, dq)

    def jacobian(
        self, q: torch.Tensor | np.ndarray, dq: torch.Tensor | np.ndarray
    ) -> ConstraintMap | dict[str, np.ndarray]:
        numpy_input = isinstance(q, np.ndarray)
        if numpy_input != isinstance(dq, np.ndarray):
            raise TypeError("q and dq must both be Torch tensors or NumPy arrays")
        if numpy_input:
            q_tensor = torch.as_tensor(q)
            dq_tensor = torch.as_tensor(dq)
            result = self._jacobian_torch(q_tensor, dq_tensor)
            return {name: value.numpy() for name, value in result.items()}
        assert isinstance(q, torch.Tensor) and isinstance(dq, torch.Tensor)
        return self._jacobian_torch(q, dq)

    def _fun_torch(self, q: torch.Tensor, dq: torch.Tensor) -> ConstraintMap:
        _validate_state(q, dq)
        q_flat, leading = _flatten_leading(q)
        dq_flat, _ = _flatten_leading(dq)
        lower = _tensor(IIWA_POSITION_LOWER, q_flat) * 0.95
        upper = _tensor(IIWA_POSITION_UPPER, q_flat) * 0.95
        velocity = _tensor(IIWA_VELOCITY_LIMIT, dq_flat) * 0.95

        ee_position, _ = iiwa_fk_and_jacobian(q_flat)
        wrist_position, _ = iiwa_link_position_and_jacobian(q_flat, 7)
        elbow_position, _ = iiwa_link_position_and_jacobian(q_flat, 4)
        x_lower = -_ROBOT_BASE_X - (_TABLE_LENGTH / 2.0 - _MALLET_RADIUS)
        y_lower = -(_TABLE_WIDTH / 2.0 - _MALLET_RADIUS)
        y_upper = -y_lower
        z_lower = _EE_DESIRED_HEIGHT - _EE_HEIGHT_TOLERANCE
        z_upper = _EE_DESIRED_HEIGHT + _EE_HEIGHT_TOLERANCE

        values = {
            "joint_pos_constr": torch.cat((q_flat - upper, lower - q_flat), dim=-1),
            "joint_vel_constr": torch.cat((dq_flat - velocity, -velocity - dq_flat), dim=-1),
            "ee_constr": torch.stack(
                (
                    -ee_position[:, 0] + x_lower,
                    -ee_position[:, 1] + y_lower,
                    ee_position[:, 1] - y_upper,
                    -ee_position[:, 2] + z_lower,
                    ee_position[:, 2] - z_upper,
                ),
                dim=-1,
            ),
            "link_constr": torch.stack(
                (
                    -wrist_position[:, 2] + _LINK_MIN_HEIGHT,
                    -elbow_position[:, 2] + _LINK_MIN_HEIGHT,
                ),
                dim=-1,
            ),
        }
        return {
            name: value.reshape(leading + (value.shape[-1],))
            for name, value in values.items()
        }

    def _jacobian_torch(self, q: torch.Tensor, dq: torch.Tensor) -> ConstraintMap:
        _validate_state(q, dq)
        q_flat, leading = _flatten_leading(q)
        batch = q_flat.shape[0]
        eye = torch.eye(NUM_ROBOT_JOINTS, dtype=q.dtype, device=q.device)
        zeros = torch.zeros_like(eye)
        joint_pos = torch.cat(
            (torch.cat((eye, zeros), dim=-1), torch.cat((-eye, zeros), dim=-1)),
            dim=0,
        ).expand(batch, -1, -1)
        joint_vel = torch.cat(
            (torch.cat((zeros, eye), dim=-1), torch.cat((zeros, -eye), dim=-1)),
            dim=0,
        ).expand(batch, -1, -1)

        _, ee_jacobian = iiwa_fk_and_jacobian(q_flat)
        projection = torch.tensor(
            [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0],
             [0.0, 0.0, -1.0], [0.0, 0.0, 1.0]],
            dtype=q.dtype,
            device=q.device,
        )
        ee_q = torch.matmul(projection, ee_jacobian)
        ee = torch.cat((ee_q, torch.zeros_like(ee_q)), dim=-1)

        _, wrist_jacobian = iiwa_link_position_and_jacobian(q_flat, 7)
        _, elbow_jacobian = iiwa_link_position_and_jacobian(q_flat, 4)
        link_q = torch.stack((-wrist_jacobian[:, 2], -elbow_jacobian[:, 2]), dim=1)
        link = torch.cat((link_q, torch.zeros_like(link_q)), dim=-1)

        jacobians = {
            "joint_pos_constr": joint_pos,
            "joint_vel_constr": joint_vel,
            "ee_constr": ee,
            "link_constr": link,
        }
        return {
            name: value.reshape(leading + value.shape[-2:])
            for name, value in jacobians.items()
        }

    def __iter__(self):
        return iter(self.names)

    def keys(self) -> tuple[str, ...]:
        return self.names

    def get(self, name: str) -> "_NamedConstraint | None":
        return _NamedConstraint(self, name) if name in self.names else None


class _NamedConstraint:
    def __init__(self, constraints: ConstraintSet, name: str):
        self._constraints = constraints
        self.name = name

    def fun(self, q, dq):
        return self._constraints.fun(q, dq)[self.name]

    def jacobian(self, q, dq):
        return self._constraints.jacobian(q, dq)[self.name]


CONSTRAINTS = ConstraintSet()


def constraint_values(q: torch.Tensor, dq: torch.Tensor) -> Mapping[str, torch.Tensor]:
    return CONSTRAINTS.fun(q, dq)  # type: ignore[return-value]


def constraint_jacobians(q: torch.Tensor, dq: torch.Tensor) -> Mapping[str, torch.Tensor]:
    return CONSTRAINTS.jacobian(q, dq)  # type: ignore[return-value]
