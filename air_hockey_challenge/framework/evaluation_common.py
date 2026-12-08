"""Scoring rules, report records and penalty accounting shared by the point and tournament evaluations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

PENALTY_POINTS = {
    "joint_pos_constr": 2., "ee_constr": 3., "link_constr": 3., "joint_vel_constr": 1.,
    "computation_time_minor": .5, "computation_time_middle": 1., "computation_time_major": 2.,
}
TASK_WEIGHTS = {"hit": .4, "defend": .4, "prepare": .2}


@dataclass
class TaskEvaluationResult:
    success: float
    penalty: float
    color: int
    episodes: int
    violations: dict[str, int]


@dataclass
class PointEvaluationReport:
    tasks: dict[str, TaskEvaluationResult]
    score: float
    max_penalty: float
    color: int
    output_dir: str


@dataclass
class TournamentEvaluationReport:
    scores: list[list[int]]
    faults: list[list[int]]
    penalties: list[list[float]]
    winners: list[int]
    overall_winner: int
    output_dir: str


def _time_penalty(values):
    maximum = float(values.max(initial=0.))
    mean = float(values.mean()) if values.size else 0.
    if maximum > .2 or mean > .02:
        return 2., "computation_time_major"
    if maximum > .1:
        return 1., "computation_time_middle"
    if maximum > .02:
        return .5, "computation_time_minor"
    return 0., None


def _run_directory(log_dir, prefix):
    path = Path(log_dir)/f"{prefix}-{datetime.now():%Y-%m-%d_%H-%M-%S_%f}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def _constraint_penalty_by_blocks(constraint_history, computation_time, block_size=500):
    if not computation_time:
        raise ValueError("at least one step required")
    steps = len(computation_time)
    num_envs = computation_time[0].shape[0]
    penalties = np.zeros(num_envs, dtype=np.float64)
    times = np.stack(computation_time)
    for start in range(0, steps, block_size):
        stop = min(start+block_size, steps)
        for name, history in constraint_history.items():
            block = np.stack(history[start:stop])
            penalties += np.any(block > 0., axis=(0, 2))*PENALTY_POINTS[name]
        for lane in range(num_envs):
            penalties[lane] += _time_penalty(times[start:stop, lane])[0]
    return penalties


def to_numpy(value):
    """Tensors (from the core) and arrays (from recordings) alike."""
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def time_violation_text(values):
    """Text of a computation-time violation (None when within limits)."""
    values = np.asarray(values, dtype=np.float64)
    maximum = float(values.max(initial=0.))
    mean = float(values.mean()) if values.size else 0.
    if maximum > .2 or mean > .02:
        return "max computation_time > 0.2s" if maximum > .2 else "mean computation_time > 0.02s"
    if maximum > .1:
        return "max computation_time > 0.1s"
    if maximum > .02:
        return "max computation_time > 0.02s"
    return None


def block_violations(constraint_history, computation_time, lane, first_block=0, block_size=500):
    """Violations of one lane per 500-step window, as written to ``violations.json``.

    ``constraint_history`` maps a constraint name to a list of per-step arrays ``(num_envs, k)``;
    ``computation_time`` is a list of per-step ``(num_envs,)`` arrays.  Returns ``{"Episode <block>": [text, ...]}``.
    """
    entries = {}
    times = np.stack(computation_time)[:, lane]
    for start in range(0, len(computation_time), block_size):
        found = []
        for name, history in constraint_history.items():
            block = np.stack(history[start:start+block_size])[:, lane]
            if np.any(block > 0.):
                found.append(name + " violated")
        text = time_violation_text(times[start:start+block_size])
        if text:
            found.append(text)
        if found:
            entries["Episode " + str((first_block + start // block_size) * 1.0)] = found
    return entries


def violation_summary(entries, constraint_names, penalty_sum):
    """The ``Violation Summary``: counts per constraint, computation time, total and penalty points."""
    stats = {}
    for episode in entries.values():
        for el in episode:
            if "computation" in el:
                stats["Computation Time"] = stats.get("Computation Time", 0) + 1
            for name in constraint_names:
                if name in el:
                    stats[name] = stats.get(name, 0) + 1
    stats["Total"] = sum(stats.values())
    stats["Penalty Points"] = penalty_sum
    return stats


