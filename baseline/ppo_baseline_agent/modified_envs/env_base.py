"""The planned joint state behind the 6-D incremental PPO action, batched in Torch.

State and actions stay on their input device, in float32 or float64. ``advance`` is functional:
callers keep the returned state; no input tensor is mutated.
"""
from dataclasses import dataclass, fields

import torch

from air_hockey_challenge.utils.kinematics import forward_kinematics


@dataclass(frozen=True)
class PPOAdapterState:
    """Per-lane planned joints and the FK of the planned position in the robot base frame."""

    interp_pos: torch.Tensor
    interp_vel: torch.Tensor
    last_acceleration: torch.Tensor
    planned_world_pos: torch.Tensor


class PPOAdapter:
    """6-D incremental action at a fixed 20 ms period (the policy bounds are ±30; not clipped here).

    The seventh joint position/velocity target is always zero.
    """

    dt = 0.02

    @staticmethod
    def _check_tensor(value, name, width, like=None):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f'{name} must be a Torch tensor')
        if value.ndim != 2 or value.shape[1] != width or value.shape[0] == 0:
            raise ValueError(f'{name} must have shape (N,{width}), N > 0')
        if value.dtype not in (torch.float32, torch.float64):
            raise ValueError(f'{name} must be float32 or float64')
        if like is not None and (value.shape[0] != like.shape[0]
                                 or value.dtype != like.dtype or value.device != like.device):
            raise ValueError(f'{name} must match batch size, dtype and device')
        if not torch.isfinite(value).all():
            raise ValueError(f'{name} must be finite')

    @classmethod
    def _check_state(cls, state, like=None):
        if not isinstance(state, PPOAdapterState):
            raise TypeError('state must be PPOAdapterState')
        cls._check_tensor(state.interp_pos, 'interp_pos', 6, like)
        for field in fields(state)[1:]:
            cls._check_tensor(getattr(state, field.name), field.name,
                              3 if field.name == 'planned_world_pos' else 6, state.interp_pos)

    @staticmethod
    def _fk(pos):
        q = torch.cat((pos, pos.new_zeros((pos.shape[0], 1))), dim=-1)
        return forward_kinematics(q, frame='robot')[0]

    def advance(self, state, action):
        """Return (next_state, position/velocity targets of shape (N,2,7)).

        Call before physics step; observe the resulting physical public obs
        with next_state afterwards. State is never realigned to measured q/dq
        except by an explicit reset.
        """
        self._check_state(state)
        self._check_tensor(action, 'action', 6, state.interp_pos)
        h = self.dt
        vel = state.interp_vel + action / 10
        jerk = 2 * (vel - state.interp_vel - state.last_acceleration * h) / (h**2)
        pos = (state.interp_pos + state.interp_vel * h
               + .5 * state.last_acceleration * (h**2) + (1 / 6) * jerk * (h**3))
        acceleration = state.last_acceleration + jerk * h
        next_state = PPOAdapterState(pos, vel, acceleration, self._fk(pos))
        zero = pos.new_zeros((pos.shape[0], 1))
        targets = torch.stack((torch.cat((pos, zero), dim=-1),
                               torch.cat((vel, zero), dim=-1)), dim=1)
        return next_state, targets
