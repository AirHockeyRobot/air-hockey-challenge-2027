"""Export the per-game files (dataset, computation times, constraints, violations) from a numeric recording.

``dataset.pkl`` is written for the participants; the recording and its replay never load it.
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import pickle

import numpy as np

from air_hockey_challenge.environments.position_control import interpolation_action_shape
from air_hockey_challenge.utils.replay_dataset import Recording


def _action_shapes(manifest):
    order = manifest["creation"].get("interpolation_order", 3)
    orders = order if isinstance(order, (list, tuple)) else (order, order)
    if len(orders) != 2:
        raise ValueError("tournament recordings require two interpolation orders")
    return tuple(interpolation_action_shape(value) for value in orders)


def _public_states(value, lanes, field):
    value = np.asarray(value)
    if value.shape != (lanes, 2, 23):
        raise ValueError(f"{field} must contain both 23-D tournament observations")
    return value.reshape(lanes, 46)


def _json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"unsupported JSON value: {type(value).__name__}")


def export_tournament_artifacts(recording_path, output_dir, scorer, save_away_data=False,
                                team_names=("Home", "Away")):
    """Write the ``Game_i/<team>`` files (Home/Away by default).

    Read the recording once. Each dataset item is the six-tuple
    ``(state, (action_1, action_2), reward, next_state, absorbing, last)`` with
    both public views concatenated into 46-D states. Actions are the executed
    commands, including timeout fallback, restored to each interpolation shape.
    Terminal observations replace reset observations for finished lanes.

    ``absorbing`` denotes environment termination. ``last`` also includes
    truncation and the final recorded step, even for a deliberately short match:
    the exported dataset ends there without claiming a physical termination.
    Home and Away receive the same match dataset and their own diagnostics.
    """
    recording = Recording(recording_path)
    if len(team_names) != 2 or any(not name or Path(name).name != name or name in (".", "..")
                                    for name in team_names):
        raise ValueError("team_names must contain two nonempty directory names")
    if team_names[0] == team_names[1]:
        raise ValueError("team_names must be distinct to preserve both sides' diagnostics")
    manifest = recording.manifest
    if manifest["creation"]["task"] != "tournament":
        raise ValueError("tournament artifacts require a tournament recording")
    lanes = int(manifest["fingerprint"]["num_envs"])
    steps = int(manifest["steps"])
    if lanes < 1 or steps < 1:
        raise ValueError("cannot export an empty tournament")
    shapes = _action_shapes(manifest)
    widths = tuple(int(np.prod(shape)) for shape in shapes)
    datasets = [[] for _ in range(lanes)]
    times = []
    constraints = [defaultdict(list), defaultdict(list)]
    sides = (0, 1) if save_away_data else (0,)

    for record in recording:
        state = _public_states(record["observation"], lanes, "observation")
        next_state = _public_states(record["post"]["agent_observation"], lanes, "post").copy()
        terminal = np.asarray(record["terminal_valid"], dtype=bool)
        if terminal.shape != (lanes,):
            raise ValueError("terminal_valid lane count mismatch")
        next_state[terminal] = _public_states(
            record["terminal"]["agent_observation"], lanes, "terminal"
        )[terminal]
        action = np.asarray(record["executed_action"])
        if action.shape != (lanes, sum(widths)):
            raise ValueError("executed action does not match the recorded interpolation orders")
        rewards = np.asarray(record["reward"])
        absorbing = np.asarray(record["terminated"], dtype=bool)
        last = absorbing | np.asarray(record["truncated"], dtype=bool) | (record["step"] == steps - 1)
        for lane in range(lanes):
            actions = (action[lane, :widths[0]].reshape(shapes[0]).copy(),
                       action[lane, widths[0]:].reshape(shapes[1]).copy())
            datasets[lane].append((state[lane].copy(), actions, float(rewards[lane]),
                                   next_state[lane].copy(), bool(absorbing[lane]), bool(last[lane])))
        computation = np.asarray(record["computation_time"])
        if computation.shape != (lanes, 2):
            raise ValueError("tournament computation times must have two columns")
        times.append(computation.copy())
        for side in sides:
            for name, values in record["info"]["constraints_value"][side].items():
                if Path(name).name != name or name in (".", "..", "computation_time"):
                    raise ValueError(f"invalid constraint artifact name: {name!r}")
                constraints[side][name].append(np.asarray(values).copy())

    times = np.stack(times)
    for side in sides:
        constraints[side] = {name: np.stack(values) for name, values in constraints[side].items()}
    output = Path(output_dir)
    for lane, dataset in enumerate(datasets):
        for side in sides:
            path = output / f"Game_{lane}" / team_names[side]
            path.mkdir(parents=True, exist_ok=True)
            with (path / "dataset.pkl").open("wb") as stream:
                pickle.dump(dataset, stream, protocol=pickle.HIGHEST_PROTOCOL)
            np.save(path / "computation_time.npy", times[:, lane, side], allow_pickle=False)
            for name, values in constraints[side].items():
                np.save(path / f"{name}.npy", values[:, lane], allow_pickle=False)
            (path / "violations.json").write_text(
                json.dumps(scorer.violations(side, lane), indent=4, default=_json_scalar, allow_nan=False) + "\n"
            )
