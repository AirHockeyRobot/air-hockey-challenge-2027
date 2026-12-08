"""Single-environment NumPy wrapper over ``ChallengeEnv``: ``reset()`` and ``step(action) -> (obs, reward, absorbing, info)``."""
from __future__ import annotations

import copy
from types import SimpleNamespace
import numpy as np
import torch
import mujoco

from air_hockey_challenge.environments.mjlab.air_hockey_constants import get_iiwa_controller_model
from air_hockey_challenge.framework.challenge_env import EnvInfo, make_challenge_env


def _numpy(value):
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().numpy().copy()
        return array[0] if array.ndim and array.shape[0] == 1 else array
    if isinstance(value, dict):
        return {key: _numpy(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_numpy(item) for item in value]
    return value


class AirHockeyChallengeWrapper:
    """One environment of a challenge task, with NumPy observations and actions.

    Call reset after any task terminates, including Tournament. Reward callbacks receive this wrapper, the old
    observation, the requested action, the terminal observation and absorbing. They never receive a post-reset
    state.
    """

    def __init__(self, env, custom_reward_function=None, interpolation_order=3, **kwargs):
        num_envs = kwargs.pop("num_envs", 1)
        if num_envs != 1:
            raise ValueError("AirHockeyChallengeWrapper requires num_envs=1")
        native = make_challenge_env(env, num_envs=1, interpolation_order=interpolation_order, **kwargs)
        try:
            self._attach(native, custom_reward_function)
        except BaseException:
            native.close()
            raise

    def _attach(self, env, reward_callback):
        self.native_env = env
        self.env_name = env.env_name
        self._reward_callback = reward_callback
        self._observation = None
        self._needs_reset = True
        values = copy.deepcopy(dict(env.env_info))
        model = values["robot"].get("robot_model")
        if model is None:
            model = get_iiwa_controller_model()
            values["robot"]["robot_model"] = model
        if values["robot"].get("robot_data") is None:
            values["robot"]["robot_data"] = mujoco.MjData(model)
        self.env_info = EnvInfo(values)
        self.base_env = env.base_env
        rl_info = values["rl_info"]
        self.info = SimpleNamespace(**rl_info) if isinstance(rl_info, dict) else rl_info
        env.base_env.cfg.auto_reset = False

    def _obs(self):
        if self.env_name == "tournament":
            return np.concatenate([self.native_env.agent_observation(i)[0].cpu().numpy()
                                   for i in (1, 2)]).copy()
        return self.native_env.agent_observation(1)[0].cpu().numpy().copy()

    def reset(self, state=None, *, seed=None):
        initial = None
        if state is not None:
            if self.env_name == 'tournament':
                raise ValueError('specified initial states currently support point tasks')
            if isinstance(state, dict):
                initial = {name: np.asarray(state[name]).reshape(1, -1) for name in ('joint_pos', 'joint_vel')}
            else:
                obs = np.asarray(state)
                if obs.shape not in ((20,), (23,)) or not np.isfinite(obs).all():
                    raise ValueError('point reset observation must have 20 or 23 finite values')
                arena = self.native_env.base_env.scene['air_hockey']
                q = arena.data.default_joint_pos[:1].cpu().numpy().copy()
                dq = np.zeros_like(q)
                q[0, :7], dq[0, :7] = obs[6:13], obs[13:20]
                base = self.env_info['robot']['base_frame'][0]
                q[0, -3:-1] = base[:2, :2] @ obs[:2] + base[:2, 3]
                q[0, -1] = obs[2] + np.arctan2(base[1, 0], base[0, 0])
                dq[0, -3:-1], dq[0, -1] = base[:2, :2] @ obs[3:5], obs[5]
                initial = {'joint_pos': q, 'joint_vel': dq}
        self.native_env.reset(seed=seed, initial_state=initial)
        self._needs_reset = False
        self._observation = self._obs()
        return self._observation.copy()

    def step(self, action):
        if self._needs_reset:
            raise RuntimeError("reset is required before the next step")
        old = self._observation.copy()
        _, reward, terminated, truncated, info = self.native_env.step(action)
        observation = self._obs()
        done = bool((terminated | truncated).item())
        scalar_info = _numpy(info)
        scalar_info.update(terminated=bool(terminated.item()), truncated=bool(truncated.item()))
        if self.env_name == "hit" and isinstance(scalar_info.get("constraints_value"), list):
            scalar_info["constraints_value"] = scalar_info["constraints_value"][0]
        if self.env_name == "tournament":
            # The CPU wrapper exposes the total, including every-third-fault points.
            scalar_info["score"] = scalar_info["tournament/score"]
            scalar_info["faults"] = scalar_info["tournament/faults"]
        result = float(reward.item())
        if self._reward_callback is not None:
            absorbing = bool(terminated.item())
            result = float(self._reward_callback(self, old, copy.deepcopy(action), observation.copy(), absorbing))
            if not np.isfinite(result):
                raise ValueError("the reward callback returned a nonfinite reward")
        self._observation = observation
        self._needs_reset = done
        return observation.copy(), result, done, scalar_info

    def close(self):
        self.native_env.close()

    def render(self, record=False, **kwargs):
        return self.native_env.render(record=record, **kwargs)

    stop = close

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
