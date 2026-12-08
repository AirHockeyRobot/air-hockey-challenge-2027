"""ChallengeCore: drives the agents (scalar NumPy per lane or batched Torch), times their actions and manages resets."""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import nullcontext
import time
from typing import Any

import numpy as np
import torch

from air_hockey_challenge.environments.position_control import InterpolationOrder
from air_hockey_challenge.framework.challenge_env import ChallengeEnv


@dataclass
class TransitionBatch:
    observation: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    next_observation: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    info: dict[str, Any]
    computation_time: np.ndarray


class ChallengeCore:
    """Drive scalar NumPy agents or a batched Torch agent against MJLab."""

    def __init__(
        self,
        agent,
        env: ChallengeEnv,
        *,
        opponent_agent=None,
        time_limit: float | None = None,
        recorder=None,
        auto_reset: bool = False,
        max_episode_steps: int | None = None,
    ):
        """Drive agents against a challenge environment.

        ``time_limit`` applies the challenge rule: an agent whose ``draw_action`` takes longer than the
        limit (seconds) repeats its previous position command with zero velocity; the initial previous action holds
        the reset pose. Other action components, such as acceleration, retain their previous values.
        ``auto_reset`` resets lanes that terminated (or reached ``max_episode_steps``, reported as truncation); the
        environments themselves leave resets to the caller.
        Extra position/velocity/acceleration rows of the agent outputs are trimmed to the controller's action
        shape. Agent preprocessors
        run once on initial and next observations, outside the timed draw call. Use ``step(final=True)`` on the last
        evaluation step to avoid starting another point, and ``close()`` to release both agents' resources.
        """
        self.agent = agent
        self.opponent_agent = opponent_agent
        self.env = env
        self.time_limit = time_limit
        self.auto_reset = auto_reset
        self.max_episode_steps = max_episode_steps
        self._episode_steps = np.zeros(env.num_envs, dtype=np.int64)
        self.recorder = recorder
        if recorder is not None:
            recorder.manifest['time_limit'] = time_limit
            recorder.manifest['core'] = {'auto_reset': auto_reset, 'max_episode_steps': max_episode_steps}
            recorder.manifest['core_auto_reset'] = auto_reset
            recorder.manifest['core_max_episode_steps'] = max_episode_steps
        self.requested_actions = [None, None]
        self.timeout_masks = [None, None]
        self._previous_actions: list[torch.Tensor | None] = [None, None]
        self._observation: dict[str, torch.Tensor] | None = None
        self._processed_observations = [None, None]
        self._closed = False
        self._finished = False
        self._active_lanes = np.ones(env.num_envs, dtype=bool)

    def reset(self, *, seed: int | None = None, initial_state=None):
        if self._closed:
            raise RuntimeError("cannot reset a closed core")
        if self.recorder is not None:
            self.recorder.before_reset(seed)
        self._active_lanes[:] = True
        if initial_state is None:
            self._observation, info = self.env.reset(seed=seed)
        else:
            self._observation, info = self.env.reset(seed=seed, initial_state=initial_state)
            if self.recorder is not None:
                self.recorder.initial_state = self._copy_value(initial_state)
        self._reset_agents(self.agent)
        if self.opponent_agent is not None:
            self._reset_agents(self.opponent_agent)
        self._prepare_observations(self.agent, 0)
        if self.opponent_agent is not None:
            self._prepare_observations(self.opponent_agent, 1)
        self._previous_actions = [None, None]
        self._episode_steps[:] = 0
        self._finished = False
        if self.time_limit is not None:
            self._init_previous_actions()
        if self.recorder is not None:
            self.recorder.after_reset()
        return self._observation, info

    def step(self, *, final: bool = False, active_lanes=None) -> TransitionBatch:
        if self._observation is None:
            raise RuntimeError("reset must be called before step")
        if self._closed or self._finished:
            raise RuntimeError("reset must be called before continuing a finished evaluation")
        self._active_lanes = (np.ones(self.env.num_envs, dtype=bool) if active_lanes is None
                              else np.asarray(active_lanes, dtype=bool).copy())
        if self._active_lanes.shape != (self.env.num_envs,) or not self._active_lanes.any():
            raise ValueError('active_lanes must select at least one lane')
        if not self._active_lanes.all() and getattr(self.agent, 'batched', False):
            raise ValueError('masked point evaluation requires scalar agents per lane')
        old = self.env.agent_observation(1).detach().cpu().numpy().copy()
        if self.recorder is not None:
            self.recorder.before_actions(agent_observations=self._processed_observations)
        action_1, time_1 = self._draw(self.agent, 1)
        if self.opponent_agent is not None:
            action_2, time_2 = self._draw(self.opponent_agent, 2)
            env_action = (action_1, action_2)
            computation = np.stack((time_1, time_2), axis=-1)
            recorded_action = np.concatenate(
                (self.env.encode_action(action_1, self._order(0)).cpu().numpy(),
                 self.env.encode_action(action_2, self._order(1)).cpu().numpy()),
                axis=-1,
            )
        else:
            env_action = action_1
            computation = time_1
            recorded_action = self.env.encode_action(action_1, self._order(0)).cpu().numpy()
        # Composition can call an external Hit opponent. Record the RNG boundary
        # after all agents have finished, immediately before physical integration.
        encoded = self.env._compose_action(env_action)
        if self.opponent_agent is None and self.env.opponent_agent is not None:
            self.requested_actions[1] = self.env.last_opponent_request.copy()
            self.timeout_masks[1] = np.zeros(self.env.num_envs, dtype=bool)
            computation = np.stack((time_1, np.full(self.env.num_envs, self.env.last_opponent_duration)), axis=-1)
            recorded_action = encoded.detach().cpu().numpy().copy()
        if self.recorder is not None:
            self.recorder.before_step(self.requested_actions, self.timeout_masks, computation)
        observations, reward, terminated, truncated, info = self.env.step_encoded(encoded)
        self._observation = observations
        # Manager resets may mutate shared tensor buffers. The transition always
        # returns the terminal observation and flags produced by this step.
        new = self.env.agent_observation(1).detach().cpu().numpy().copy()
        reward, terminated, truncated = reward.clone(), terminated.clone(), truncated.clone()
        self._episode_steps += 1
        if self.max_episode_steps is not None:
            horizon = torch.as_tensor(self._episode_steps >= self.max_episode_steps, device=terminated.device)
            horizon_lanes = torch.nonzero(horizon & ~(terminated | truncated), as_tuple=False).flatten()
            truncated = truncated | (horizon & ~terminated)
            self.env.capture.capture_terminal(horizon_lanes, force=True)
            info['challenge/terminal'] = self.env.capture.terminal
        info = self._copy_value(info)
        self._prepare_observations(self.agent, 0)
        if self.opponent_agent is not None:
            self._prepare_observations(self.opponent_agent, 1)
        done = (terminated | truncated).detach().cpu().numpy()
        reset_ids = np.flatnonzero(done) if self.auto_reset and not final else np.empty(0, dtype=np.int64)
        if len(reset_ids):
            lanes = torch.as_tensor(reset_ids, device=terminated.device, dtype=torch.long)
            self._observation, _ = self.env.reset(env_ids=lanes)
            self._episode_steps[reset_ids] = 0
        agent_done = np.zeros(self.env.num_envs, dtype=bool)
        agent_done[reset_ids] = True
        self._reset_done_agents(self.agent, agent_done)
        if self.opponent_agent is not None:
            self._reset_done_agents(self.opponent_agent, agent_done)
        if len(reset_ids):
            self._prepare_observations(self.agent, 0, reset_ids)
            if self.opponent_agent is not None:
                self._prepare_observations(self.opponent_agent, 1, reset_ids)
        self._reset_previous_action_lanes(agent_done)
        info['challenge/reset_env_ids'] = reset_ids.copy()
        info['challenge/agent_reset_env_ids'] = reset_ids.copy()
        info['challenge/final_step'] = bool(final)
        info["computation_time"] = computation
        transition = TransitionBatch(
            observation=old,
            action=recorded_action,
            reward=reward.detach().cpu().numpy(),
            next_observation=new,
            terminated=terminated.detach().cpu().numpy(),
            truncated=truncated.detach().cpu().numpy(),
            info=info,
            computation_time=computation,
        )
        if self.recorder is not None:
            self.recorder.after_step(transition)
        self._finished = bool(final)
        return transition

    @staticmethod
    def _copy_value(value):
        if isinstance(value, torch.Tensor):
            return value.clone()
        if isinstance(value, np.ndarray):
            return value.copy()
        if isinstance(value, dict):
            return {key: ChallengeCore._copy_value(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(ChallengeCore._copy_value(item) for item in value)
        return value

    @staticmethod
    def _rng_context(agent):
        factory = getattr(agent, 'rng_context', None)
        return factory() if factory is not None else nullcontext()

    @staticmethod
    def _preprocess(agent, observation):
        with ChallengeCore._rng_context(agent):
            for preprocessor in getattr(agent, 'preprocessors', ()):
                observation = preprocessor(observation)
        return observation

    def _prepare_observations(self, agent, side, lanes=None):
        """Preprocess each initial/next observation once, including terminals."""
        observation = self.env.agent_observation(side + 1).detach()
        ids = np.arange(self.env.num_envs) if lanes is None else np.asarray(lanes)
        ids = ids[self._active_lanes[ids]]
        if not len(ids):
            return
        if getattr(agent, 'batched', False):
            index = torch.as_tensor(ids, device=observation.device, dtype=torch.long)
            processed = self._preprocess(agent, observation[index].clone())
        else:
            observations = observation.cpu().numpy()
            processed = np.stack([
                np.asarray(self._preprocess(agent[lane] if isinstance(agent, (list, tuple)) else agent,
                                            observations[lane].copy())).copy()
                for lane in ids
            ])
        if lanes is None and len(ids) == self.env.num_envs:
            self._processed_observations[side] = self._copy_value(processed)
        else:
            cache = self._processed_observations[side]
            if isinstance(cache, torch.Tensor):
                index = torch.as_tensor(ids, device=cache.device, dtype=torch.long)
                cache[index] = torch.as_tensor(processed, device=cache.device, dtype=cache.dtype)
            else:
                cache[ids] = np.asarray(processed)

    def _draw(self, agent, agent_index: int) -> tuple[np.ndarray, np.ndarray]:
        observation = self._processed_observations[agent_index - 1]
        if observation is None:
            self._prepare_observations(agent, agent_index - 1)
            observation = self._processed_observations[agent_index - 1]
        if isinstance(agent, (tuple, list)):
            if len(agent) != self.env.num_envs:
                raise ValueError("scalar agent list length must equal num_envs")
            actions_list, times = [], []
            observations = np.asarray(observation)
            for lane, lane_agent in enumerate(agent):
                if not self._active_lanes[lane]:
                    shape = (self.env.num_envs,) + tuple(self.env.env_info['action_shape'][agent_index - 1])
                    actions_list.append(self._safe_hold_action(agent_index - 1, shape)[lane])
                    times.append(0.)
                    continue
                with self._rng_context(lane_agent):
                    state = observations[lane].copy()
                    result, elapsed = self._timed_scalar_action(lane_agent, state)
                    times.append(elapsed)
                result = np.asarray(result)
                if not self._active_lanes.all():
                    native = tuple(self.env.env_info['action_shape'][agent_index - 1])
                    result = self._select_action(result[None], agent_index - 1, batch_size=1)[0].reshape(native)
                actions_list.append(result.copy())
            actions = np.asarray(actions_list)
            durations = np.asarray(times, dtype=np.float64)
        elif getattr(agent, "batched", False):
            observation = self._copy_value(observation)
            cuda = isinstance(observation, torch.Tensor) and observation.is_cuda
            if cuda:
                torch.cuda.synchronize(observation.device)
            with self._rng_context(agent):
                start = time.perf_counter()
                result = agent.draw_action(observation)
                if cuda:
                    torch.cuda.synchronize(observation.device)
                elapsed = time.perf_counter() - start
            actions = torch.as_tensor(result).detach().cpu().numpy()
            durations = np.full(self.env.num_envs, elapsed, dtype=np.float64)
        else:
            actions_list, times = [], []
            observations = np.asarray(observation)
            for lane in range(self.env.num_envs):
                if not self._active_lanes[lane]:
                    shape = (self.env.num_envs,) + tuple(self.env.env_info['action_shape'][agent_index - 1])
                    actions_list.append(self._safe_hold_action(agent_index - 1, shape)[lane])
                    times.append(0.)
                    continue
                with self._rng_context(agent):
                    state = observations[lane].copy()
                    result, elapsed = self._timed_scalar_action(agent, state)
                    times.append(elapsed)
                result = np.asarray(result)
                if not self._active_lanes.all():
                    native = tuple(self.env.env_info['action_shape'][agent_index - 1])
                    result = self._select_action(result[None], agent_index - 1, batch_size=1)[0].reshape(native)
                actions_list.append(result.copy())
            actions = np.asarray(actions_list)
            durations = np.asarray(times, dtype=np.float64)
        if self._active_lanes.all():
            actions = self._select_action(np.asarray(actions), agent_index - 1)
        self.requested_actions[agent_index-1] = actions.copy()
        actions = self._timeout_fallback(actions, durations, agent_index - 1)
        return actions, durations

    @staticmethod
    def _timed_scalar_action(agent, state):
        # Remote agents report the time of the socket round trip; it is not timed a second time.
        timed = getattr(agent, "draw_action_timed", None)
        if timed is not None:
            elapsed, action = timed(state)
            return action, elapsed
        start = time.perf_counter()
        action = agent.draw_action(state)
        return action, time.perf_counter() - start

    def _select_action(self, actions, side, *, batch_size=None):
        """Select agent output rows before encoding the native controller input."""
        count = self.env.num_envs if batch_size is None else batch_size
        native = tuple(self.env.env_info['action_shape'][side])
        if actions.shape == native and count == 1:
            actions = actions[None]
        expected = (count,) + native
        flat = (count, int(np.prod(native)))
        if actions.shape in (expected, flat):
            return actions.copy()
        # Agents commonly return [position, velocity, acceleration]
        # although their configured controller consumes only the first rows.
        if len(native) >= 2 and actions.ndim == len(expected) and actions.shape[0] == count:
            if actions.shape[2:] == native[1:] and actions.shape[1] >= native[0]:
                return actions[:, :native[0]].copy()
        if len(native) == 1 and actions.ndim == 3 and actions.shape[0] == count:
            if actions.shape[1] >= 1 and actions.shape[2:] == native:
                return actions[:, 0].copy()
        raise ValueError(f'action for side {side + 1} must select shape {expected} or {flat}; got {actions.shape}')

    def _timeout_fallback(self, actions, durations, side):
        """Apply the deadline rule to selected actions; also used during replay."""
        actions = np.asarray(actions).copy()
        durations = np.asarray(durations)
        late = np.zeros(self.env.num_envs, dtype=bool)
        previous = self._previous_actions[side]
        if self.time_limit is not None and previous is None:
            previous = torch.from_numpy(self._safe_hold_action(side, actions.shape))
        if self.time_limit is not None and previous is not None:
            late = durations > self.time_limit
            if late.any():
                actions = actions.copy()
                actions[late] = previous.cpu().numpy().astype(actions.dtype).reshape(actions.shape)[late]
                # The velocity rows of the repeated command are set to zero; position-only orders have none.
                order = self._order(side)
                if order not in (1, 2):
                    native = actions.reshape((self.env.num_envs,) + tuple(self.env.env_info["action_shape"][side]))
                    if order is None:
                        native[late, :, 1, :] = 0
                    else:
                        native[late, 1, :] = 0
        self.timeout_masks[side] = late
        self._previous_actions[side] = torch.as_tensor(actions).clone()
        return actions

    @staticmethod
    def _episode_start(agent) -> None:
        with ChallengeCore._rng_context(agent):
            if hasattr(agent, "episode_start"):
                agent.episode_start()
            else:
                agent.reset()

    def _reset_agents(self, agent) -> None:
        if isinstance(agent, (tuple, list)):
            if len(agent) != self.env.num_envs:
                raise ValueError("scalar agent list length must equal num_envs")
            for lane_agent in agent:
                self._episode_start(lane_agent)
        else:
            self._episode_start(agent)

    def _reset_done_agents(self, agent, done: np.ndarray) -> None:
        lanes = np.flatnonzero(done)
        if not len(lanes):
            return
        if isinstance(agent, (tuple, list)):
            for lane in lanes:
                self._episode_start(agent[int(lane)])
        elif getattr(agent, "batched", False) and len(lanes) < self.env.num_envs:
            hook = getattr(agent, "episode_start", None)
            if hook is None:
                hook = getattr(agent, "reset", None)
            if hook is None:
                raise RuntimeError("batched agent has no episode_start/reset hook")
            try:
                with self._rng_context(agent):
                    hook(env_ids=lanes)
            except TypeError as error:
                raise RuntimeError(
                    "batched agents must support episode_start(env_ids=...) for partial point resets"
                ) from error
        elif self.env.num_envs > 1 and len(lanes) < self.env.num_envs:
            raise RuntimeError(
                "a shared scalar agent cannot be reset for only part of a vectorized environment"
            )
        else:
            self._episode_start(agent)

    def close(self):
        """Stop each agent once; the caller retains ownership of the environment."""
        if self._closed:
            return
        self._closed = True
        visited, errors = set(), []
        for group in (self.agent, self.opponent_agent):
            for agent in group if isinstance(group, (tuple, list)) else (group,):
                if agent is None or id(agent) in visited:
                    continue
                visited.add(id(agent))
                stop = getattr(agent, 'stop', None)
                if stop is not None:
                    try:
                        with self._rng_context(agent):
                            stop()
                    except Exception as error:
                        errors.append(error)
        if errors:
            raise ExceptionGroup('agent cleanup failed', errors)

    stop = close

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def _safe_hold_action(self, index: int, action_shape: tuple[int, ...]) -> np.ndarray:
        observation = self.env.agent_observation(index + 1).detach().cpu().numpy()
        q = observation[:, 6:13]
        order = self._order(index)
        native = self.env.env_info["action_shape"][index]
        hold = np.zeros((self.env.num_envs,) + tuple(native), dtype=np.float32)
        if order is None:
            hold[:, :, 0, :] = q[:, None, :]
        elif order in (1, 2):
            hold[:] = q
        else:
            hold[:, 0, :] = q
        return hold.reshape(action_shape)

    def _reset_previous_action_lanes(self, done: np.ndarray) -> None:
        lanes = np.flatnonzero(done)
        if not len(lanes):
            return
        for index, previous in enumerate(self._previous_actions):
            if previous is None:
                continue
            shape = tuple(previous.shape)
            hold = torch.from_numpy(self._safe_hold_action(index, shape)).to(dtype=previous.dtype)
            previous[lanes] = hold[lanes]

    def _init_previous_actions(self) -> None:
        for index in range(2 if self.opponent_agent is not None else 1):
            native = tuple(self.env.env_info["action_shape"][index])
            shape = (self.env.num_envs,) + native
            self._previous_actions[index] = torch.from_numpy(self._safe_hold_action(index, shape)).clone()

    def _order(self, index: int) -> InterpolationOrder:
        order = self.env.interpolation_order
        if isinstance(order, tuple):
            return order[index]
        if index == 1:
            return self.env.base_env.action_manager.get_term(
                "joint_trajectory"
            ).cfg.opponent_interpolation_order
        return order
