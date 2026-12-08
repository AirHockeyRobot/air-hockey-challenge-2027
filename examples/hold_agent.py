"""Minimal agents that hold the robot still: a scalar agent and its batched counterpart."""
import numpy as np
import torch
from air_hockey_challenge.framework.agent_base import AgentBase
from air_hockey_challenge.environments.position_control import interpolation_action_shape


class HoldAgent(AgentBase):
    def reset(self):
        pass

    def draw_action(self, observation):
        order = self.env_info['interpolation_orders'][self.agent_id-1]
        shape = interpolation_action_shape(order)
        result = np.zeros(shape, dtype=np.float32)
        if order is None:
            result[:, 0] = observation[6:13]
        elif len(shape) == 1:
            result[:] = observation[6:13]
        else:
            result[0] = observation[6:13]
        return result

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        if state:
            raise ValueError('HoldAgent has no persistent state')


class BatchedHoldAgent(HoldAgent):
    batched = True

    def episode_start(self, *, env_ids=None):
        # Stateless: explicitly safe for any subset of lanes.
        pass

    def draw_action(self, observation):
        order = self.env_info['interpolation_orders'][self.agent_id-1]
        shape = interpolation_action_shape(order)
        result = torch.zeros((len(observation),)+shape, device=observation.device, dtype=observation.dtype)
        if order is None:
            result[:, :, 0] = observation[:, None, 6:13]
        elif len(shape) == 1:
            result[:] = observation[:, 6:13]
        else:
            result[:, 0] = observation[:, 6:13]
        return result
