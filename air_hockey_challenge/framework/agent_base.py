"""The Agent base class, its checkpoints, and the numeric bundle format shared with the recordings."""

from __future__ import annotations

from abc import ABC, abstractmethod
import copy
import hashlib
import json
import random
import threading
from enum import Enum
from functools import wraps
from pathlib import Path
from typing import Any

import numpy as np
import torch

class AgentBase(ABC):
    def __init__(self, env_info: dict[str, Any], agent_id: int = 1, **kwargs):
        del kwargs
        if agent_id not in (1, 2):
            raise ValueError("agent_id must be 1 or 2")
        self.env_info = env_info
        self.agent_id = agent_id
        self._preprocessors = []
        # Agent-owned CPU handles are never aliases of the running simulator.
        from air_hockey_challenge.environments.mjlab.air_hockey_constants import get_iiwa_controller_model
        import mujoco
        robot = env_info.get('robot', {})
        supplied_model = robot.get('robot_model')
        self.robot_model = copy.deepcopy(supplied_model) if supplied_model is not None else get_iiwa_controller_model()
        supplied_data = robot.get('robot_data')
        self.robot_data = copy.deepcopy(supplied_data) if supplied_data is not None else mujoco.MjData(self.robot_model)
        if 'robot' in env_info:
            self.env_info = dict(env_info)
            self.env_info['robot'] = dict(robot, robot_model=self.robot_model, robot_data=self.robot_data)

    @abstractmethod
    def reset(self) -> None:
        """Reset all agent-local episode state."""

    @abstractmethod
    def draw_action(self, observation: np.ndarray):
        """Return the action for one observation, shaped as ``env_info["action_shape"]``."""

    def episode_start(self, *, env_ids=None) -> None:
        if env_ids is not None:
            raise TypeError("batched agents must implement episode_start(env_ids=...)")
        self.reset()

    @property
    def preprocessors(self):
        """Ordered observation transforms, applied before ``draw_action``."""
        return getattr(self, "_preprocessors", [])

    def add_preprocessor(self, preprocessor) -> None:
        if not callable(preprocessor):
            raise TypeError("preprocessor must be callable")
        if not hasattr(self, "_preprocessors"):
            self._preprocessors = []
        self._preprocessors.append(preprocessor)

    def stop(self) -> None:
        """Release agent-owned resources after evaluation; override when needed."""

    def state_dict(self) -> dict:
        raise NotImplementedError("agent must explicitly declare its serializable state")

    def load_state_dict(self, state: dict) -> None:
        raise NotImplementedError("agent must explicitly restore its declared state")

    def save(self, path) -> None:
        """Save numeric state, preprocessor state and Python/NumPy/Torch CPU RNG.

        Call from the evaluation thread, between draw_action calls. Executable
        preprocessors must be recreated by the supplied builder when loading.
        """
        preprocessors = []
        for item in self.preprocessors:
            stateful = hasattr(item, "state_dict") and hasattr(item, "load_state_dict")
            if not stateful and not hasattr(item, "__code__"):
                raise TypeError("stateful preprocessors must implement state_dict/load_state_dict")
            if not stateful and (item.__closure__ or item.__name__ == '<lambda>'
                                 or getattr(item, '__self__', None) is not None):
                raise TypeError("checkpoint preprocessors must be named functions or stateful objects")
            preprocessors.append({'type': _callable_id(item),
                                  'state': item.state_dict() if stateful else None})
        payload = {'agent': self.state_dict(), 'preprocessors': preprocessors,
                   'rng': {'python': random.getstate(), 'numpy': np.random.get_state(),
                           'torch': torch.random.get_rng_state()}}
        _save_bundle(path, payload, metadata={
            "kind": "challenge_agent", "class": type(self).__qualname__,
            "module": type(self).__module__, "agent_id": self.agent_id,
            "agent_checkpoint_version": 2,
        })

    @classmethod
    def load_agent(cls, path, env_info, agent_id=None, *, builder=None, device="cpu", restore_rng=True, **kwargs):
        """Rebuild handles, then restore state; omitted agent_id uses the saved side.

        Set restore_rng=False to skip restoring process-global CPU random streams.
        Agent checkpoints do not restore the simulation or a Core's lifecycle.
        """
        state, metadata = _load_bundle(path, device=device)
        if metadata.get("kind") != "challenge_agent":
            raise ValueError("not an agent state bundle")
        # The caller selects executable code, never metadata from a file.
        agent = (builder or cls)(env_info, agent_id=metadata.get('agent_id', 1) if agent_id is None else agent_id, **kwargs)
        try:
            if (metadata.get('class'), metadata.get('module')) != (type(agent).__qualname__, type(agent).__module__):
                raise ValueError('checkpoint Agent type does not match the supplied builder')
            version = metadata.get('agent_checkpoint_version')
            if version == 2:
                if [_callable_id(p) for p in agent.preprocessors] != [p['type'] for p in state['preprocessors']]:
                    raise ValueError('builder must recreate the saved preprocessor pipeline')
                agent.load_state_dict(state['agent'])
                for item, saved in zip(agent.preprocessors, state['preprocessors']):
                    if saved['state'] is not None:
                        item.load_state_dict(saved['state'])
                if restore_rng:
                    random.setstate(state['rng']['python'])
                    np.random.set_state(state['rng']['numpy'])
                    torch.random.set_rng_state(state['rng']['torch'].cpu())
            else:
                raise ValueError(f'unsupported agent checkpoint version: {version}')
        except BaseException:
            agent.stop()
            raise
        return agent

    def get_puck_state(self, observation: np.ndarray):
        return self.get_puck_pos(observation), self.get_puck_vel(observation)

    def get_joint_state(self, observation: np.ndarray):
        return self.get_joint_pos(observation), self.get_joint_vel(observation)

    def get_puck_pos(self, observation: np.ndarray) -> np.ndarray:
        return observation[..., self.env_info["puck_pos_ids"]]

    def get_puck_vel(self, observation: np.ndarray) -> np.ndarray:
        return observation[..., self.env_info["puck_vel_ids"]]

    def get_joint_pos(self, observation: np.ndarray) -> np.ndarray:
        return observation[..., self.env_info["joint_pos_ids"]]

    def get_joint_vel(self, observation: np.ndarray) -> np.ndarray:
        return observation[..., self.env_info["joint_vel_ids"]]

    def get_ee_pose(self, observation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from baseline.baseline_agent.cpu_kinematics import forward_kinematics
        q = self.get_joint_pos(observation)
        if isinstance(q, torch.Tensor):
            q = q.detach().cpu().numpy()
        q = np.asarray(q)
        poses = [forward_kinematics(self.robot_model, self.robot_data, row) for row in q.reshape(-1, 7)]
        positions, orientations = zip(*poses)
        return (np.asarray(positions).reshape(q.shape[:-1] + (3,)),
                np.asarray(orientations).reshape(q.shape[:-1] + (3, 3)))


def _callable_id(item):
    target = item if hasattr(item, '__code__') else type(item)
    return f'{target.__module__}:{target.__qualname__}'


# Built-in agents explicitly select their component graph. Only numeric/tree
# attributes are captured; executable types and shared links come from __init__.
_AGENT_HANDLES = {'env_info', 'robot_model', 'robot_data', 'agent_id', '_preprocessors'}


def _component_state(components):
    import mujoco
    nodes, handles = {}, {}
    for name, (obj, excluded) in components.items():
        excluded = _AGENT_HANDLES | set(excluded)
        values = {}
        for key, value in vars(obj).items():
            if key in excluded:
                continue
            if isinstance(value, Enum):
                values[key] = {'enum': True, 'value': value.value}
            else:
                _encode_tree(value, {})  # Fail on unknown handles, never silently discard them.
                values[key] = {'enum': False, 'value': copy.deepcopy(value)}
        nodes[name] = {'type': _callable_id(obj), 'values': values}
        model, data = getattr(obj, 'robot_model', None), getattr(obj, 'robot_data', None)
        if model is not None and data is not None:
            spec = mujoco.mjtState.mjSTATE_INTEGRATION
            value = np.empty(mujoco.mj_stateSize(model, spec))
            mujoco.mj_getState(model, data, value, spec)
            handles[name] = value
    return {'schema': 'builtin_agent.v1', 'nodes': nodes, 'mujoco': handles}


def _restore_components(state, components):
    import mujoco
    if state.get('schema') != 'builtin_agent.v1' or set(state['nodes']) != set(components):
        raise ValueError('incompatible built-in Agent state schema/components')
    for name, (obj, excluded) in components.items():
        saved = state['nodes'][name]
        if saved['type'] != _callable_id(obj):
            raise ValueError(f'incompatible Agent component: {name}')
        for key in list(vars(obj)):
            if key not in _AGENT_HANDLES | set(excluded) and key not in saved['values']:
                delattr(obj, key)
        for key, entry in saved['values'].items():
            if (key in _AGENT_HANDLES | set(excluded) or key.startswith('__')
                    or callable(getattr(type(obj), key, None))):
                raise ValueError(f'cannot restore Agent handle: {name}.{key}')
            value = copy.deepcopy(entry['value'])
            current = getattr(obj, key, None)
            if entry['enum']:
                if not isinstance(current, Enum):
                    raise ValueError(f'missing enum schema for {name}.{key}')
                value = type(current)(value)
            # Retain shared agent_params dictionaries referenced by tactics.
            if isinstance(current, dict) and isinstance(value, dict):
                current.clear()
                current.update(value)
            else:
                setattr(obj, key, value)
        if name in state['mujoco']:
            spec = mujoco.mjtState.mjSTATE_INTEGRATION
            model, data = obj.robot_model, obj.robot_data
            values = state['mujoco'][name]
            if values.shape != (mujoco.mj_stateSize(model, spec),):
                raise ValueError(f'incompatible CPU model for {name}')
            mujoco.mj_setState(model, data, values, spec)
            mujoco.mj_forward(model, data)


def _tracker_components(tracker, prefix='tracker'):
    return {prefix: (tracker, {'system'}), prefix + '.system': (tracker.system, {'table'}),
            prefix + '.table': (tracker.system.table, set())}


def _agent_locked(function):
    @wraps(function)
    def wrapped(self, *args, **kwargs):
        with self._planning_lock:
            return function(self, *args, **kwargs)
    return wrapped


class _PlanningAgent(AgentBase):
    """Numeric checkpoints at planning boundaries; threads are reconstructed.

    Asynchronous wall-clock scheduling remains nondeterministic. The snapshot
    preserves the current queue and planner state, not a future thread schedule.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._planning_lock = threading.RLock()
        self._planning_stop = threading.Event()
        self.plan_thread = None

    def stop(self):
        self._planning_stop.set()
        thread = self.plan_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join()
        self.plan_thread = None

    def _state_components(self):
        return {
            'agent': (self, {'bezier_planner', 'optimizer', 'puck_tracker', 'plan_thread',
                             '_planning_lock', '_planning_stop'}),
            'bezier': (self.bezier_planner, set()), 'optimizer': (self.optimizer, set()),
            **_tracker_components(self.puck_tracker),
        }

    @_agent_locked
    def state_dict(self):
        state = _component_state(self._state_components())
        state['worker_active'] = self.plan_thread is not None and self.plan_thread.is_alive()
        return state

    def load_state_dict(self, state):
        self.stop()
        with self._planning_lock:
            _restore_components(state, self._state_components())
            self._planning_stop.clear()
            self.plan_thread = threading.Thread(target=self._plan_trajectory_thread, daemon=True)
            if state['worker_active']:
                self.plan_thread.start()


# Internal state codec shared by AgentBase and rollout I/O. The bundle format
# stays at v1; executable agent classes are always selected by the caller.
def _file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _encode_tree(value, arrays):
    if isinstance(value, (np.ndarray, torch.Tensor)):
        tensor = isinstance(value, torch.Tensor)
        array = value.detach().cpu().numpy() if tensor else value
        if array.dtype.kind not in "biufc":
            raise TypeError("only numeric arrays can be serialized")
        key = f"array_{len(arrays)}"
        arrays[key] = array.copy()
        return {"type": "tensor" if tensor else "array", "key": key}
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("state dictionary keys must be strings")
        return {"type": "dict", "items": {key: _encode_tree(item, arrays) for key, item in value.items()}}
    if isinstance(value, (list, tuple)):
        return {"type": "tuple" if isinstance(value, tuple) else "list",
                "items": [_encode_tree(item, arrays) for item in value]}
    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not np.isfinite(value):
            raise ValueError("nonfinite JSON scalar")
        return {"type": "scalar", "value": value}
    raise TypeError(f"unsupported state type: {type(value).__name__}")


def _decode_tree(tree, arrays, *, device="cpu"):
    kind = tree["type"]
    if kind in ("array", "tensor"):
        value = arrays[tree["key"]].copy()
        if value.dtype.kind not in "biufc":
            raise ValueError("non-numeric array in bundle")
        return torch.from_numpy(value).to(device) if kind == "tensor" else value
    if kind == "scalar":
        return tree["value"]
    if kind == "dict":
        return {key: _decode_tree(item, arrays, device=device) for key, item in tree["items"].items()}
    if kind in ("list", "tuple"):
        values = [_decode_tree(item, arrays, device=device) for item in tree["items"]]
        return tuple(values) if kind == "tuple" else values
    raise ValueError(f"unsupported tree type: {kind}")


def _save_bundle(path, value, *, metadata=None):
    path = Path(path)
    arrays = {}
    tree = _encode_tree(value, arrays)
    path.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(path/"arrays.npz", **arrays)
    payload = {"schema_version": 1, "tree": tree, "metadata": metadata or {},
               "arrays_sha256": _file_hash(path/"arrays.npz")}
    (path/"manifest.json").write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n")


def _load_bundle(path, *, device="cpu"):
    path = Path(path)
    payload = json.loads((path/"manifest.json").read_text())
    if payload["schema_version"] != 1:
        raise ValueError("unsupported bundle version")
    if _file_hash(path/"arrays.npz") != payload["arrays_sha256"]:
        raise ValueError("array checksum mismatch")
    with np.load(path/"arrays.npz", allow_pickle=False) as arrays:
        value = _decode_tree(payload["tree"], arrays, device=device)
    return value, payload["metadata"]
