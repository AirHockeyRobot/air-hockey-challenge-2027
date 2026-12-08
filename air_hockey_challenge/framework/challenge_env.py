"""Batched challenge environment with episode resets, action encoding and rendering."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Iterator
from typing import Any, Literal
import time

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.sim.sim_data import TorchArray

from air_hockey_challenge.environments.tasks.env_defend import defend_env_cfg
from air_hockey_challenge.environments.tasks.env_hitting import hit_env_cfg
from air_hockey_challenge.environments.tasks.env_hitting_single import hit_single_env_cfg
from air_hockey_challenge.environments.position_control import (
    InterpolationOrder,
    interpolation_action_dim,
    interpolation_action_shape,
)
from air_hockey_challenge.environments.tasks.env_prepare import prepare_env_cfg
from air_hockey_challenge.environments.tasks.env_tournament import tournament_env_cfg
from air_hockey_challenge.constraints.constraints import CONSTRAINTS

ChallengeEnvName = Literal["hit_single", "hit", "defend", "prepare", "tournament"]


def __getattr__(name):
    if name == "AirHockeyChallengeWrapper":
        from air_hockey_challenge.framework.air_hockey_challenge_wrapper import AirHockeyChallengeWrapper
        return AirHockeyChallengeWrapper
    raise AttributeError(name)


class EnvInfo(Mapping[str, Any]):
    """Stable, dictionary-readable metadata; top-level keys are read-only."""

    def __init__(self, values: Mapping[str, Any]):
        self._values = dict(values)

    def __getitem__(self, key: str) -> Any:
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)


class RLInfo(dict):
    """RL metadata (``horizon``, ``gamma``, spaces, ``dt``), readable by key or by attribute."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error


class ContinuousSpace:
    """Minimal box space: ``low``, ``high``, ``shape``, ``sample()`` and ``contains()``."""

    def __init__(self, low, high):
        self.low = np.asarray(low, dtype=np.float64).copy()
        self.high = np.asarray(high, dtype=np.float64).copy()
        self.shape = self.low.shape
        self.dtype = self.low.dtype

    def sample(self):
        return np.random.uniform(self.low, self.high)

    def contains(self, value):
        value = np.asarray(value)
        return value.shape == self.shape and bool(np.all((value >= self.low) & (value <= self.high)))


def _base_frame(x: float, rotated: bool = False) -> np.ndarray:
    frame = np.eye(4, dtype=np.float64)
    frame[0, 3] = x
    frame[2, 3] = -0.1
    if rotated:
        frame[:2, :2] = np.array([[-1.0, 0.0], [0.0, -1.0]])
    return frame


def build_env_info(
    env_name: ChallengeEnvName,
    interpolation_order: InterpolationOrder | tuple[InterpolationOrder, InterpolationOrder],
) -> EnvInfo:
    n_agents = 2 if env_name in ("hit", "tournament") else 1
    orders = interpolation_order if isinstance(interpolation_order, tuple) else (interpolation_order,)
    return EnvInfo({
        "env_name": env_name,
        "n_agents": n_agents,
        "dt": 0.02,
        "table": {"length": 1.948, "width": 1.038, "goal_width": 0.25},
        "puck": {"radius": 0.03165},
        "mallet": {"radius": 0.04815},
        "robot": {
            "n_joints": 7,
            "ee_desired_height": 0.1645,
            "universal_height": 0.0645,
            "control_frequency": 50,
            "joint_pos_limit": np.array(
                [[-2.96706, -2.0944, -2.96706, -2.0944, -2.96706, -2.0944, -3.05433],
                 [2.96706, 2.0944, 2.96706, 2.0944, 2.96706, 2.0944, 3.05433]],
                dtype=np.float64,
            ),
            "joint_vel_limit": np.array(
                [[-85, -85, -100, -75, -130, -135, -135],
                 [85, 85, 100, 75, 130, 135, 135]],
                dtype=np.float64,
            ) * np.pi / 180.0,
            "base_frame": [_base_frame(-1.51)]
            + ([_base_frame(1.51, rotated=True)] if n_agents == 2 else []),
        },
        "puck_pos_ids": np.arange(0, 3),
        "puck_vel_ids": np.arange(3, 6),
        "joint_pos_ids": np.arange(6, 13),
        "joint_vel_ids": np.arange(13, 20),
        "opponent_ee_ids": np.arange(20, 23) if n_agents == 2 else np.array([], dtype=int),
        "constraints": CONSTRAINTS,
        "action_shape": [interpolation_action_shape(order) for order in orders],
        "rl_info": {"horizon": 45_000 if env_name == "tournament" else 500, "gamma": 0.99},
    })


def _copied(value):
    if isinstance(value, (torch.Tensor, TorchArray)):
        return value.detach().cpu().numpy().copy()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: _copied(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_copied(item) for item in value]
    return value


class _TerminalCapture:
    """Preserve public terminal observations before in-place lane resets."""

    def __init__(self, facade):
        self.facade = facade
        self.env = facade.base_env
        self.active = False
        self.terminal = {}
        self.original_recorder = self.env.recorder_manager
        self.env.recorder_manager = self

    def __getattr__(self, key):
        return getattr(self.original_recorder, key)

    def begin(self):
        self.active = True
        self.terminal = {}

    def record_pre_reset(self, env_ids):
        if self.active:
            self.capture_terminal(env_ids)
        self.original_recorder.record_pre_reset(env_ids)

    def capture_terminal(self, env_ids, *, force=False):
        if not self.active and not force:
            return
        ids = np.asarray(_copied(env_ids), dtype=int)
        if not len(ids):
            return
        snapshot = self.snapshot(ids)
        info = _copied(self.env.extras)
        for offset, lane in enumerate(ids):
            self.terminal[int(lane)] = {
                "state": {key: value[offset].copy() for key, value in snapshot.items()},
                "info": info,
                "reference": _copied(self.env.action_manager.get_term('joint_trajectory').last_trace),
            }

    def snapshot(self, env_ids=None):
        ids = np.arange(self.env.num_envs) if env_ids is None else np.asarray(_copied(env_ids), dtype=int)
        qpos = _copied(self.env.sim.data.qpos)[ids]
        qvel = _copied(self.env.sim.data.qvel)[ids]
        # Reconstructing observations from qpos loses both source-fix coordinate
        # transforms and the pre-integration end-effector sample. The
        # public observation is already computed by step/reset; copying it does
        # not advance filters, sensor history, or the running simulator.
        observations = np.stack([
            _copied(self.facade.agent_observation(side + 1))[ids]
            for side in range(self.facade.env_info['n_agents'])
        ], axis=1)
        return {'qpos': qpos, 'qvel': qvel, 'agent_observation': observations}


class ChallengeEnv:
    """A challenge task as a batched environment around an MJLab ``ManagerBasedRlEnv``."""

    def __init__(
        self,
        env: ManagerBasedRlEnv,
        env_name: ChallengeEnvName,
        interpolation_order: InterpolationOrder | tuple[InterpolationOrder, InterpolationOrder],
        opponent_agent: object | None = None,
        independent_rng: bool = False,
        rng_seed: int | None = None,
    ):
        self.base_env = env
        self._renderer = None
        self.env_name = env_name
        self.interpolation_order = interpolation_order
        self.opponent_agent = opponent_agent
        self.independent_rng = independent_rng
        self.rng_seed = None
        if independent_rng:
            self._seed_tournament_rng(rng_seed)
        values = dict(build_env_info(env_name, interpolation_order))
        term = env.action_manager.get_term("joint_trajectory")
        orders = interpolation_order if isinstance(interpolation_order, tuple) else (
            (interpolation_order, term.cfg.opponent_interpolation_order)
            if env_name == "hit" else (interpolation_order,)
        )
        values.update({
            "interpolation_orders": tuple(orders),
            "action_shape": [interpolation_action_shape(order) for order in orders],
            "dt": env.step_dt,
        })
        acc_limit = np.asarray([85, 85, 100, 75, 130, 135, 135], dtype=np.float64) * np.pi / 180.0 * 10.0
        values["robot"]["joint_acc_limit"] = np.stack((-acc_limit, acc_limit))
        # Agents receive standalone CPU kinematics handles, never handles into the batched simulator.
        import mujoco
        from air_hockey_challenge.environments.mjlab.air_hockey_constants import get_iiwa_controller_model
        model = get_iiwa_controller_model()
        values["robot"]["robot_model"] = model
        values["robot"]["robot_data"] = mujoco.MjData(model)
        low = np.r_[0, -1, -np.pi, -20, -20, -100,
                    values["robot"]["joint_pos_limit"][0], values["robot"]["joint_vel_limit"][0]]
        high = np.r_[3.02, 1, np.pi, 20, 20, 100,
                     values["robot"]["joint_pos_limit"][1], values["robot"]["joint_vel_limit"][1]]
        if values["n_agents"] == 2:
            low, high = np.r_[low, 1.5, -1.5, -1.5], np.r_[high, 4.5, 1.5, 1.5]
        sim_model = env.sim.mj_model
        actuator_ids = []
        for arm in range(1, values["n_agents"] + 1):
            for joint in range(1, 8):
                suffix = f"iiwa_{arm}/joint_{joint}"
                matches = [i for i in range(sim_model.nu)
                           if sim_model.joint(int(sim_model.actuator_trnid[i, 0])).name.endswith(suffix)]
                if len(matches) != 1:
                    raise ValueError(f"expected one actuator for {suffix}")
                actuator_ids.extend(matches)
        controls = sim_model.actuator_ctrlrange[actuator_ids]
        values["rl_info"] = RLInfo(
            horizon=45_000 if env_name == "tournament" else 500, gamma=.99,
            observation_space=ContinuousSpace(low, high),
            action_space=ContinuousSpace(controls[:, 0], controls[:, 1]),
            dt=env.step_dt,
        )
        self.env_info = EnvInfo(values)
        self._closed = False
        self._observations: dict[str, torch.Tensor] | None = None
        self.capture = _TerminalCapture(self)
        env._challenge_capture = self.capture
        self.last_encoded_action = None

    @property
    def num_envs(self) -> int:
        return self.base_env.num_envs

    @property
    def device(self) -> str:
        return self.base_env.device

    def close(self) -> None:
        if not self._closed:
            try:
                if self._renderer is not None:
                    self._renderer.close()
            finally:
                self.base_env.close()
                self._closed = True

    def render(self, record=False, *, lane=0, width=1280, height=720):
        from air_hockey_challenge.utils.replay_dataset import StateRenderer
        if self._closed:
            raise RuntimeError('environment is closed')
        if not 0 <= lane < self.num_envs:
            raise ValueError('render lane out of range')
        if self._renderer is not None and (width, height) != (self._renderer.width, self._renderer.height):
            self._renderer.close()
            self._renderer = None
        if self._renderer is None:
            self._renderer = StateRenderer(self.base_env.sim.mj_model, width=width, height=height)
        q = self.base_env.sim.data.qpos[lane].detach().cpu().numpy()
        dq = self.base_env.sim.data.qvel[lane].detach().cpu().numpy()
        return self._renderer.frame(q, dq, record=record, simulation_time=float(self.base_env.sim.data.time[lane]))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def reset(self, *, seed: int | None = None, env_ids: torch.Tensor | None = None, initial_state=None):
        if initial_state is not None:
            if self.env_name == 'tournament':
                raise ValueError('explicit initial states are a point-task reset protocol')
            arena = self.base_env.scene['air_hockey']
            ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
            q = torch.as_tensor(initial_state['joint_pos'], device=self.device, dtype=arena.data.default_joint_pos.dtype)
            dq = torch.as_tensor(initial_state['joint_vel'], device=self.device, dtype=q.dtype)
            expected = (len(ids), arena.data.default_joint_pos.shape[-1])
            if q.shape != expected or dq.shape != expected or not torch.isfinite(q).all() or not torch.isfinite(dq).all():
                raise ValueError(f'initial joint state must contain finite arrays shaped {expected}')
            self.base_env._challenge_initial_state = (q.clone(), dq.clone())
        try:
            return self._reset(seed=seed, env_ids=env_ids)
        finally:
            self.base_env._challenge_initial_state = None

    def _reset(self, *, seed=None, env_ids=None):
        if self.independent_rng and seed is not None:
            self._seed_tournament_rng(seed, env_ids=env_ids)
        observations, extras = self.base_env.reset(seed=seed, env_ids=env_ids)
        self._observations = observations
        if self.opponent_agent is not None:
            ids = (
                torch.arange(self.num_envs, device=self.device, dtype=torch.long)
                if env_ids is None
                else env_ids
            )
            self._reset_opponents(ids)
        return observations, self._step_info(extras)

    def _seed_tournament_rng(self, seed, env_ids=None):
        seed = int(np.random.SeedSequence().generate_state(1)[0]) if seed is None else int(seed)
        self.rng_seed = seed
        generators = getattr(self.base_env, "_tournament_generators", None)
        if generators is None:
            generators = [torch.Generator(device=self.device) for _ in range(self.num_envs)]
            self.base_env._tournament_generators = generators
        lanes = range(self.num_envs) if env_ids is None else torch.as_tensor(env_ids).cpu().tolist()
        for lane in lanes:
            generators[lane].manual_seed((seed + lane) % (2**63))

    def step(self, action):
        raw_action = self._compose_action(action)
        return self.step_encoded(raw_action)

    def step_encoded(self, raw_action):
        """Execute a recorded controller input, without calling an external agent."""
        self.last_encoded_action = torch.as_tensor(raw_action, dtype=torch.float32, device=self.device).clone()
        raw_action = self.last_encoded_action
        self.capture.begin()
        try:
            return self._step_encoded(raw_action)
        finally:
            self.capture.active = False

    def _step_encoded(self, raw_action):
        observations, reward, terminated, truncated, extras = self.base_env.step(raw_action)
        self._observations = observations
        if not self.base_env.cfg.auto_reset:
            self.capture.capture_terminal(torch.nonzero(terminated | truncated, as_tuple=False).flatten())
        if self.opponent_agent is not None:
            self._reset_done_opponents(terminated | truncated)
        info = self._step_info(extras)
        info['challenge/terminal'] = self.capture.terminal
        return observations, reward, terminated, truncated, info

    @staticmethod
    def _episode_start(agent: object) -> None:
        reset = getattr(agent, "episode_start", None)
        if reset is None:
            reset = getattr(agent, "reset", None)
        if reset is not None:
            reset()

    def _reset_done_opponents(self, done: torch.Tensor) -> None:
        lanes = torch.nonzero(done, as_tuple=False).flatten()
        if not len(lanes):
            return
        self._reset_opponents(lanes)

    def _reset_opponents(self, lanes: torch.Tensor) -> None:
        if isinstance(self.opponent_agent, (tuple, list)):
            if len(self.opponent_agent) != self.num_envs:
                raise ValueError("opponent agent list length must equal num_envs")
            for lane in lanes.tolist():
                self._episode_start(self.opponent_agent[lane])
        elif getattr(self.opponent_agent, "batched", False) and len(lanes) < self.num_envs:
            hook = getattr(self.opponent_agent, "episode_start", None)
            if hook is None:
                hook = getattr(self.opponent_agent, "reset", None)
            if hook is None:
                raise RuntimeError("batched opponent has no episode_start/reset hook")
            try:
                hook(env_ids=lanes.detach().cpu().numpy())
            except TypeError as error:
                raise RuntimeError(
                    "batched opponents must support episode_start(env_ids=...) for partial resets"
                ) from error
        elif self.num_envs > 1 and len(lanes) < self.num_envs:
            raise RuntimeError(
                "a shared scalar opponent cannot be reset for only part of a vectorized environment"
            )
        else:
            self._episode_start(self.opponent_agent)

    def agent_observation(self, agent_id: int = 1) -> torch.Tensor:
        if self._observations is None:
            raise RuntimeError("reset must be called before requesting observations")
        if self.env_name in ("hit", "tournament"):
            full = self._observations["agents" if self.env_name == "hit" else "actor"]
            return full[:, :23] if agent_id == 1 else full[:, 23:46]
        return self._observations["actor"]

    def _compose_action(self, action) -> torch.Tensor:
        if self.env_name == "tournament":
            if not isinstance(action, (tuple, list)) or len(action) != 2:
                tensor = torch.as_tensor(action, dtype=torch.float32, device=self.device)
                expected = self.base_env.action_manager.total_action_dim
                if tensor.shape == (self.num_envs, expected):
                    return tensor
                raise ValueError("Tournament action must be a two-agent tuple or a flat batch")
            orders = self.interpolation_order
            assert isinstance(orders, tuple)
            return torch.cat(
                (self.encode_action(action[0], orders[0]), self.encode_action(action[1], orders[1])),
                dim=-1,
            )

        order = self.interpolation_order
        assert not isinstance(order, tuple)
        learner = self.encode_action(action, order)
        if self.env_name != "hit" or self.opponent_agent is None:
            return learner
        opponent_order = self.base_env.action_manager.get_term(
            "joint_trajectory"
        ).cfg.opponent_interpolation_order
        observation_tensor = self.agent_observation(2).detach()
        if observation_tensor.is_cuda:
            torch.cuda.synchronize(observation_tensor.device)
        start = time.perf_counter()
        if isinstance(self.opponent_agent, (tuple, list)):
            if len(self.opponent_agent) != self.num_envs:
                raise ValueError("opponent agent list length must equal num_envs")
            observation = observation_tensor.cpu().numpy()
            opponent_actions = [
                agent.draw_action(observation[lane])
                for lane, agent in enumerate(self.opponent_agent)
            ]
        elif getattr(self.opponent_agent, "batched", False):
            opponent_actions = self.opponent_agent.draw_action(observation_tensor)
        else:
            observation = observation_tensor.cpu().numpy()
            opponent_actions = [
                self.opponent_agent.draw_action(observation[lane])
                for lane in range(self.num_envs)
            ]
        opponent_source = (
            opponent_actions
            if isinstance(opponent_actions, torch.Tensor)
            else np.asarray(opponent_actions)
        )
        if observation_tensor.is_cuda:
            torch.cuda.synchronize(observation_tensor.device)
        self.last_opponent_duration = time.perf_counter()-start
        self.last_opponent_request = torch.as_tensor(opponent_source).detach().cpu().numpy().copy()
        opponent = self.encode_action(opponent_source, opponent_order)
        return torch.cat((learner, opponent), dim=-1)

    def encode_action(self, action, order: InterpolationOrder) -> torch.Tensor:
        tensor = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        native = interpolation_action_shape(order)
        flat_dim = interpolation_action_dim(order)
        if tensor.shape == native and self.num_envs == 1:
            tensor = tensor.unsqueeze(0)
        if tensor.shape == (self.num_envs,) + native:
            return tensor.reshape(self.num_envs, flat_dim)
        if tensor.shape == (self.num_envs, flat_dim):
            return tensor
        raise ValueError(
            f"order {order} action must be {(self.num_envs,) + native} or "
            f"({self.num_envs}, {flat_dim}); got {tuple(tensor.shape)}"
        )

    def _step_info(self, extras: dict) -> dict:
        info = dict(extras)
        values = extras.get("challenge/constraints_value")
        jacobians = extras.get("challenge/constraints_jacobian")
        if values is not None:
            if self.env_info["n_agents"] == 1:
                info["constraints_value"] = {name: value[:, 0] for name, value in values.items()}
                info["constraints_jacobian"] = {name: value[:, 0] for name, value in jacobians.items()}
            else:
                info["constraints_value"] = [
                    {name: value[:, agent] for name, value in values.items()}
                    for agent in range(2)
                ]
                info["constraints_jacobian"] = [
                    {name: value[:, agent] for name, value in jacobians.items()}
                    for agent in range(2)
                ]
        if "challenge/success" in extras:
            info["success"] = extras["challenge/success"]
        return info


def _make_challenge_env(
    env: ChallengeEnvName,
    *,
    interpolation_order: InterpolationOrder | tuple[InterpolationOrder, InterpolationOrder] = 3,
    opponent_agent: object | None = None,
    opponent_interpolation_order: InterpolationOrder = -1,
    custom_reward_function: Callable[[object], torch.Tensor] | None = None,
    num_envs: int = 1,
    device: str = "cpu",
    independent_rng: bool = False,
    rng_seed: int | None = None,
    **kwargs,
) -> ChallengeEnv:

    if env == "tournament":
        orders = interpolation_order if isinstance(interpolation_order, tuple) else (interpolation_order, interpolation_order)
        cfg = tournament_env_cfg(
            num_envs=num_envs,
            interpolation_order=orders,
            custom_reward_function=custom_reward_function,
            **kwargs,
        )
        base_env = ManagerBasedRlEnv(cfg, device=device)
        return ChallengeEnv(
            base_env,
            env,
            orders,
            independent_rng=independent_rng,
            rng_seed=rng_seed,
        )
    if isinstance(interpolation_order, tuple):
        raise ValueError(f"{env} accepts one learner interpolation order")
    common = {
        "num_envs": num_envs,
        "interpolation_order": interpolation_order,
        "custom_reward_function": custom_reward_function,
    }
    if env == "hit_single":
        cfg = hit_single_env_cfg(**common, **kwargs)
    elif env == "defend":
        cfg = defend_env_cfg(**common, **kwargs)
    elif env == "prepare":
        cfg = prepare_env_cfg(**common, **kwargs)
    elif env == "hit":
        cfg = hit_env_cfg(
            **common,
            opponent_interpolation_order=opponent_interpolation_order,
            external_opponent=opponent_agent is not None,
            **kwargs,
        )
    else:
        raise ValueError(f"unsupported Challenge environment: {env}")
    base_env = ManagerBasedRlEnv(cfg, device=device)
    return ChallengeEnv(
        base_env,
        env,
        interpolation_order,
        opponent_agent=opponent_agent,
    )


def make_challenge_env(env: ChallengeEnvName, *, interpolation_order=3, opponent_agent=None,
                       opponent_interpolation_order=-1, custom_reward_function=None,
                       num_envs=1, device="cpu",
                       independent_rng=False, rng_seed=None, **kwargs):
    """Public factory with an explicit, replayable construction contract."""
    result = _make_challenge_env(
        env, interpolation_order=interpolation_order, opponent_agent=opponent_agent,
        opponent_interpolation_order=opponent_interpolation_order,
        custom_reward_function=custom_reward_function, num_envs=num_envs, device=device, **kwargs,
        independent_rng=independent_rng, rng_seed=rng_seed,
    )
    result.creation = {
        "task": env, "interpolation_order": interpolation_order,
        "opponent_interpolation_order": opponent_interpolation_order,
        "external_opponent": opponent_agent is not None, "num_envs": num_envs,
        "device": str(result.device), "kwargs": kwargs,
        "independent_rng": independent_rng, "rng_seed": result.rng_seed,
    }
    result.reward_callback = custom_reward_function
    return result
