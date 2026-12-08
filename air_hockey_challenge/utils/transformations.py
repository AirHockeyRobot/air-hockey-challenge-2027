"""Backend-preserving rigid transforms; rotations are matrices, not puck yaw."""
from __future__ import annotations
import numpy as np
import torch


def base_frame(agent_id=1, *, like=None):
    if agent_id not in (1, 2):
        raise ValueError("agent_id must be 1 or 2")
    frame = np.eye(4)
    frame[:3, 3] = (-1.51 if agent_id == 1 else 1.51, 0, -.1)
    if agent_id == 2:
        frame[:2, :2] *= -1
    if isinstance(like, torch.Tensor):
        return torch.as_tensor(frame, dtype=like.dtype, device=like.device)
    return frame.astype(like.dtype if isinstance(like, np.ndarray) else np.float64)


def _transform(frame, translation, rotation, inverse):
    tensor = isinstance(translation, torch.Tensor)
    if tensor != isinstance(frame, torch.Tensor) or (rotation is not None and tensor != isinstance(rotation, torch.Tensor)):
        raise TypeError("frame, translation and rotation must use the same backend")
    if frame.shape[-2:] != (4, 4) or translation.shape[-1] != 3:
        raise ValueError("expected (...,4,4) frame and (...,3) translation")
    r, p = frame[..., :3, :3], frame[..., :3, 3]
    if inverse:
        r = r.swapaxes(-1, -2)
        position = (r @ (translation-p)[..., None])[..., 0]
    else:
        position = (r @ translation[..., None])[..., 0] + p
    return position, r.copy() if rotation is None and not tensor else r.clone() if rotation is None else r @ rotation


def robot_to_world(base_frame, translation, rotation=None):
    return _transform(base_frame, translation, rotation, False)


def world_to_robot(base_frame, translation, rotation=None):
    return _transform(base_frame, translation, rotation, True)
