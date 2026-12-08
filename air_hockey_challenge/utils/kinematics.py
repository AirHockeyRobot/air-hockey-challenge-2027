"""IIWA connection/link kinematics. Seven controlled joints, not mallet attitude.

Default Jacobian rows are [linear velocity, angular velocity]. The explicitly
named rotation-matrix derivative returns the 12-row representation.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import torch
import mujoco

from air_hockey_challenge.environments.mjlab.air_hockey_constants import get_iiwa_controller_model
from air_hockey_challenge.environments.position_control import (
    IIWA_BODY_POS, IIWA_BODY_QUAT, _quat_to_matrix, _rot_z, _tensor,
)
from air_hockey_challenge.utils.transformations import base_frame


@lru_cache(maxsize=1)
def _model():
    return get_iiwa_controller_model()


def _check(q, link, frame, agent_id):
    if not isinstance(q, (np.ndarray, torch.Tensor)):
        raise TypeError("q must be a NumPy array or Torch tensor")
    if q.ndim < 1 or q.shape[-1] != 7:
        raise ValueError("q must end in seven controlled joints")
    if str(link) not in (*map(str, range(1, 8)), "ee"):
        raise ValueError("link must be 1..7 or ee")
    if frame not in ("robot", "world") or agent_id not in (1, 2):
        raise ValueError("invalid frame or agent_id")
    if isinstance(q, torch.Tensor):
        if not q.is_floating_point() or not torch.isfinite(q).all():
            raise ValueError("q must be finite floating point")
    elif not np.issubdtype(q.dtype, np.floating) or not np.isfinite(q).all():
        raise ValueError("q must be finite floating point")


def _torch_all(q, link):
    leading = q.shape[:-1]
    q = q.reshape(-1, 7)
    r = torch.eye(3, dtype=q.dtype, device=q.device).expand(len(q), 3, 3)
    p = torch.zeros((len(q), 3), dtype=q.dtype, device=q.device)
    origins, axes = [], []
    stop = 7 if str(link) == "ee" else int(link)
    for i in range(stop):
        p = p + (r @ _tensor(IIWA_BODY_POS[i+2], q))
        r = r @ _quat_to_matrix(_tensor(IIWA_BODY_QUAT[i+2], q))
        origins.append(p)
        axes.append(r[:, :, 2])
        r = r @ _rot_z(q[:, i])
    if str(link) == "ee":
        p = p + r @ _tensor(IIWA_BODY_POS[9], q)
    jv = torch.stack([torch.cross(axis, p-origin, dim=-1) for axis, origin in zip(axes, origins)], -1)
    jw = torch.stack(axes, -1)
    padding = torch.zeros((len(q), 3, 7-stop), dtype=q.dtype, device=q.device)
    jac = torch.cat((torch.cat((jv, padding), -1), torch.cat((jw, padding), -1)), -2)
    return p.reshape(*leading, 3), r.reshape(*leading, 3, 3), jac.reshape(*leading, 6, 7)


def _all(q, link="ee", frame="robot", agent_id=1):
    _check(q, link, frame, agent_id)
    if isinstance(q, torch.Tensor):
        p, r, jac = _torch_all(q, link)
    else:
        model = _model()
        data = mujoco.MjData(model)
        name = "iiwa_1/striker_joint_link" if str(link) == "ee" else f"iiwa_1/link_{link}"
        body = model.body(name).id
        poses, rotations, jacs = [], [], []
        for lane in q.reshape(-1, 7):
            data.qpos[:7] = lane
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            j = np.zeros((6, model.nv))
            mujoco.mj_jacBody(model, data, j[:3], j[3:], body)
            poses.append(data.xpos[body].copy())
            rotations.append(data.xmat[body].reshape(3, 3).copy())
            jacs.append(j[:, :7])
        p = np.asarray(poses, dtype=q.dtype).reshape(*q.shape[:-1], 3)
        r = np.asarray(rotations, dtype=q.dtype).reshape(*q.shape[:-1], 3, 3)
        jac = np.asarray(jacs, dtype=q.dtype).reshape(*q.shape[:-1], 6, 7)
    if frame == "world":
        b = base_frame(agent_id, like=q)
        p, r = (b[:3, :3] @ p[..., None])[..., 0]+b[:3, 3], b[:3, :3] @ r
        cat = torch.cat if isinstance(q, torch.Tensor) else np.concatenate
        jac = cat((b[:3, :3] @ jac[..., :3, :], b[:3, :3] @ jac[..., 3:, :]), -2)
    return p, r, jac


def forward_kinematics(q, *, link="ee", frame="robot", agent_id=1):
    p, r, _ = _all(q, link, frame, agent_id)
    return p, r


def jacobian(q, *, link="ee", frame="robot", agent_id=1):
    return _all(q, link, frame, agent_id)[2]


def rotation_matrix_jacobian(q, *, link="ee", frame="robot", agent_id=1):
    """Rows [d position/dq, d row-major rotation matrix/dq], shape (...,12,7)."""
    _, r, j = _all(q, link, frame, agent_id)
    tensor = isinstance(q, torch.Tensor)
    w = j[..., 3:, :].swapaxes(-1, -2)
    zero = w[..., 0]*0
    stack = torch.stack if tensor else np.stack
    skew = stack((zero, -w[..., 2], w[..., 1], w[..., 2], zero, -w[..., 0],
                  -w[..., 1], w[..., 0], zero), -1).reshape(*w.shape[:-1], 3, 3)
    dr = (skew @ r[..., None, :, :]).reshape(*q.shape[:-1], 7, 9).swapaxes(-1, -2)
    return (torch.cat if tensor else np.concatenate)((j[..., :3, :], dr), -2)


@dataclass
class IKResult:
    q: object
    success: object
    iterations: object


def inverse_kinematics(desired_position, *, initial_q, desired_rotation=None,
                       link="ee", frame="robot", agent_id=1):
    """Batched and frame-aware wrapper of the CPU IK of the Classic baseline.

    The source returns only success and q; iterations is None (not measured).
    Torch inputs cross the CPU boundary explicitly and return to their device.
    """
    from baseline.baseline_agent.cpu_kinematics import inverse_kinematics as source_ik
    _check(initial_q, link, frame, agent_id)
    tensor = isinstance(initial_q, torch.Tensor)
    def cpu(x):
        return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    q = cpu(initial_q)
    shape = q.shape[:-1]
    positions = np.broadcast_to(cpu(desired_position), (*shape, 3)).reshape(-1, 3).copy()
    rotations = (None if desired_rotation is None else
                 np.broadcast_to(cpu(desired_rotation), (*shape, 3, 3)).reshape(-1, 3, 3).copy())
    if frame == "world":
        b = np.asarray(base_frame(agent_id))
        positions = (positions-b[:3, 3]) @ b[:3, :3]
        if rotations is not None:
            rotations = b[:3, :3].T @ rotations
    model = _model()
    results = [source_ik(model, mujoco.MjData(model), positions[i],
                         desired_rotation=None if rotations is None else rotations[i],
                         initial_q=lane.copy(), link=str(link))
               for i, lane in enumerate(q.reshape(-1, 7))]
    solution = np.asarray([r[1] for r in results], dtype=q.dtype).reshape(*shape, 7)
    success = np.asarray([r[0] for r in results], dtype=bool).reshape(shape)
    if tensor:
        solution = torch.as_tensor(solution, device=initial_q.device)
        success = torch.as_tensor(success, device=initial_q.device)
    return IKResult(solution, success, None)
