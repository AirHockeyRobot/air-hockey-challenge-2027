"""Point-task scoring and evaluation (``run.py -e hit defend prepare``).

Episodes run as lanes of one batched environment; each episode ends on its termination or after 500 policy steps.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import asdict
import json
import os
from pathlib import Path
import pickle

import numpy as np
import torch

from air_hockey_challenge.framework.challenge_core import ChallengeCore
from air_hockey_challenge.framework.challenge_env import make_challenge_env
from air_hockey_challenge.utils.replay_dataset import RolloutRecorder, transition_payload
from air_hockey_challenge.framework.agent_base import _file_hash
from air_hockey_challenge.framework.randomness import GameRandomStream, ScopedAgent
from air_hockey_challenge.framework.evaluation_common import (
    PENALTY_POINTS,
    TASK_WEIGHTS,
    PointEvaluationReport,
    TaskEvaluationResult,
    _run_directory,
    _time_penalty,
    time_violation_text,
    to_numpy,
)

HORIZON = 500

class PointScorer:
    """Deduplicate per episode; quota selection is completion step then lane."""
    def __init__(self, num_envs, quota, *, task):
        self.quota, self.task = quota, task
        self.flags = {name: np.zeros(num_envs, bool) for name in PENALTY_POINTS if "constr" in name}
        self.times = [[] for _ in range(num_envs)]
        self.successes, self.penalty = [], 0.
        self.violations = defaultdict(int)
        self.episode_violations = {}

    @property
    def finished(self):
        return len(self.successes) >= self.quota

    def consume(self, record):
        info = record["info"]
        values = info["constraints_value"]
        if isinstance(values, list):
            values = values[0]  # Point Hit evaluates only the learner.
        active = np.asarray(record.get('evaluation_active', np.ones_like(self.flags['joint_pos_constr'])), dtype=bool)
        for name, flags in self.flags.items():
            flags |= active & np.any(to_numpy(values[name]) > 0., axis=-1)
        durations = to_numpy(record["computation_time"])
        if durations.ndim == 2:
            durations = durations[:, 0]
        for lane, duration in enumerate(durations):
            if active[lane]:
                self.times[lane].append(float(duration))
        done = to_numpy(record["terminated"]) | to_numpy(record["truncated"])
        counted = np.zeros_like(done)
        for lane in np.flatnonzero(done & active):
            if not self.finished:
                counted[lane] = True
                self.successes.append(int(to_numpy(info["success"])[lane]))
                found = []
                for name, flags in self.flags.items():
                    if flags[lane]:
                        self.penalty += PENALTY_POINTS[name]
                        self.violations[name] += 1
                        found.append(name + " violated")
                amount, name = _time_penalty(np.asarray(self.times[lane]))
                self.penalty += amount
                if name:
                    self.violations[name] += 1
                    found.append(time_violation_text(self.times[lane]))
                if found:
                    episode = record.get('evaluation_episode_ids', np.arange(len(done)))[lane] if 'evaluation_episode_ids' in record else len(self.successes) - 1
                    self.episode_violations["Episode " + str(int(episode))] = found
            for flags in self.flags.values():
                flags[lane] = False
            self.times[lane].clear()
        return counted

    def result(self):
        if not self.finished:
            raise ValueError("episode quota incomplete; no completed score")
        return TaskEvaluationResult(float(np.mean(self.successes)), self.penalty,
                                    0 if self.penalty <= 500 else 1 if self.penalty <= 1500 else 2,
                                    len(self.successes), dict(self.violations))


def _point_report(tasks, output_dir):
    maximum = max(tasks.values(), key=lambda result: result.penalty)
    score = sum(value.success*TASK_WEIGHTS["hit" if name == "hit_single" else name]
                for name, value in tasks.items())
    return PointEvaluationReport(tasks, score, maximum.penalty, maximum.color, str(output_dir))


def evaluate_agent(agent_builder, log_dir, env_list=("hit", "defend", "prepare"), *,
                   n_episodes=1080, num_envs=1, seed=None, interpolation_order=3,
                   device="cpu", render=False, _output_dir=None, **agent_kwargs):
    if n_episodes < 1 or num_envs < 1:
        raise ValueError("n_episodes and num_envs must be positive")
    if not env_list or len(set(env_list)) != len(env_list) or not set(env_list) <= {"hit", "hit_single", "defend", "prepare"}:
        raise ValueError("provide unique supported point tasks")
    if {"hit", "hit_single"} <= set(env_list):
        raise ValueError("hit and hit_single cannot both contribute to one total")
    output = Path(_output_dir) if _output_dir is not None else _run_directory(log_dir, "eval")
    output.mkdir(parents=True, exist_ok=True)
    seed = int(np.random.SeedSequence().generate_state(1)[0]) if seed is None else int(seed)
    results = {}
    for index, task in enumerate(env_list):
        task_seed = (seed + index * 1_000_003) % (2**32)
        directory = output/task
        directory.mkdir(exist_ok=False)
        recording_path = directory/'recording'
        recording_path.mkdir()
        options = dict(interpolation_order=interpolation_order, device=device, independent_rng=True)
        bank = generate_initial_states(task, n_episodes, task_seed, options)
        manifest = {'schema': 'air_hockey.point_collection.v1', 'complete': False, 'task': task,
                    'quota': n_episodes, 'seed': task_seed, 'horizon': HORIZON, 'num_envs': num_envs, 'batches': []}
        def write_manifest():
            (recording_path/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        write_manifest()
        batches, violations = [], {}
        for first in range(0, n_episodes, num_envs):
            count = min(num_envs, n_episodes-first)
            episode_ids = np.arange(first, first+count)
            member = f'batch_{first:06d}'
            with make_challenge_env(task, num_envs=count, **options) as env, ExitStack() as resources:
                agents = []
                for episode in episode_ids:
                    stream = GameRandomStream(task_seed + int(episode), device)
                    with stream.activate():
                        agent = agent_builder(env.env_info, **agent_kwargs)
                    scoped = ScopedAgent(agent, stream)
                    resources.callback(_stop_point_agent, scoped)
                    if getattr(agent, 'batched', False):
                        raise TypeError('point evaluation builder must return a scalar Agent')
                    agents.append(scoped)
                core = ChallengeCore(agents, env, auto_reset=False, max_episode_steps=HORIZON)
                # Core now owns Agent cleanup; construction failures above still
                # release every already constructed Agent through ExitStack.
                resources.pop_all()
                resources.callback(core.close)
                scorer = PointScorer(count, count, task=task)
                active = np.ones(count, dtype=bool)
                with RolloutRecorder(env, recording_path/member, evaluation={
                    'kind': 'point', 'task': task, 'quota': count, 'episode_ids': episode_ids.tolist(),
                }) as recorder:
                    core.recorder = recorder
                    recorder.manifest.update(core={'auto_reset': False, 'max_episode_steps': HORIZON}, time_limit=None)
                    core.reset(seed=task_seed+first, initial_state={key: bank[key][episode_ids] for key in ('joint_pos','joint_vel')})
                    while active.any():
                        transition = core.step(active_lanes=active)
                        record = recorder.last_record
                        record.update(evaluation_active=active.copy(), evaluation_episode_ids=episode_ids.copy())
                        counted = scorer.consume(record)
                        record['evaluation_counted'] = counted
                        active &= ~counted
                        for lane in np.flatnonzero(counted):
                            _stop_point_agent(agents[lane])
                        # MJLab requires terminal lanes to reset before the
                        # next batched step. They remain inactive padding:
                        # no new Agent episode, policy call or scored sample.
                        padding = np.flatnonzero((transition.terminated | transition.truncated) & ~active) if active.any() else []
                        if len(padding):
                            core._observation, _ = env.reset(env_ids=torch.as_tensor(padding, device=env.device))
                            core._episode_steps[padding] = 0
                            record.update(transition_payload(env, transition.reward, transition.terminated,
                                transition.truncated, transition.info, next_observation=transition.next_observation))
                        if render:
                            env.render()
                batches.append(scorer.result())
                violations.update(scorer.episode_violations)
            manifest['batches'].append({'path': member, 'episode_ids': episode_ids.tolist(),
                                       'manifest_sha256': _file_hash(recording_path/member/'manifest.json')})
            write_manifest()
        results[task] = _combine_point_results(batches)
        manifest['complete'] = True
        write_manifest()
        _export_point_artifacts(recording_path, directory, violations, results[task])
    report = _point_report(results, output)
    (output/"results.json").write_text(json.dumps(asdict(report), indent=2)+"\n")
    return report


def _stop_point_agent(agent):
    with agent.rng_context():
        stop = getattr(agent, 'stop', None)
        if stop is not None:
            stop()


def generate_initial_states(task, count, seed, options=None):
    """Freeze all initial physical states before constructing any policy."""
    if count < 1:
        raise ValueError('initial state count must be positive')
    options = dict(device='cpu', interpolation_order=3, independent_rng=True) if options is None else options
    bank = {'joint_pos': [], 'joint_vel': [], 'observation': []}
    with make_challenge_env(task, num_envs=1, **options) as env:
        for episode in range(count):
            env.reset(seed=seed+episode)
            arena = env.base_env.scene['air_hockey']
            bank['joint_pos'].append(arena.data.joint_pos[0].cpu().numpy().copy())
            bank['joint_vel'].append(arena.data.joint_vel[0].cpu().numpy().copy())
            bank['observation'].append(env.agent_observation(1)[0].cpu().numpy().copy())
    return {key: np.stack(value) for key, value in bank.items()}


def _combine_point_results(results):
    episodes = sum(r.episodes for r in results)
    penalty = sum(r.penalty for r in results)
    violations = defaultdict(int)
    for result in results:
        for key, value in result.violations.items():
            violations[key] += value
    return TaskEvaluationResult(sum(round(r.success*r.episodes) for r in results)/episodes, penalty,
        0 if penalty <= 500 else 1 if penalty <= 1500 else 2, episodes, dict(violations))


def _export_point_artifacts(recording_path, output, violations, result):
    from air_hockey_challenge.utils.replay_dataset import Recording, point_batches
    from air_hockey_challenge.environments.position_control import interpolation_action_shape
    episodes = defaultdict(list)
    for member in point_batches(recording_path):
        recording = Recording(member)
        shape = interpolation_action_shape(recording.manifest['fingerprint']['interpolation_orders'][0])
        for record in recording:
            constraints = record['info']['constraints_value']
            if isinstance(constraints, list):
                constraints = constraints[0]
            for lane in np.flatnonzero(record['evaluation_active']):
                episode = int(record['evaluation_episode_ids'][lane])
                terminal = record['terminal_valid'][lane]
                state = record['observation'][lane, 0].copy()
                nxt = record['terminal' if terminal else 'post']['agent_observation'][lane, 0].copy()
                action = record['executed_action'][lane, :int(np.prod(shape))].reshape(shape).copy()
                item = (state, action, float(record['reward'][lane]), nxt,
                        bool(record['terminated'][lane]), bool(record['evaluation_counted'][lane]))
                duration = record['computation_time'][lane]
                duration = float(np.asarray(duration).reshape(-1)[0])
                episodes[episode].append((item, duration, {k: v[lane].copy() for k,v in constraints.items()},
                                           int(record['info']['success'][lane])))
    rows = [row for episode in sorted(episodes) for row in episodes[episode]]
    with (output/'dataset.pkl').open('wb') as handle:
        pickle.dump([row[0] for row in rows], handle, protocol=pickle.HIGHEST_PROTOCOL)
    np.save(output/'computation_time.npy', [row[1] for row in rows], allow_pickle=False)
    np.save(output/'success.npy', [row[3] for row in rows], allow_pickle=False)
    for key in rows[0][2]:
        np.save(output/f'{key}.npy', np.stack([row[2][key] for row in rows]), allow_pickle=False)
    np.save(output/'episode_id.npy', np.concatenate([np.full(len(episodes[i]),i) for i in sorted(episodes)]), allow_pickle=False)
    summary = {key: value for key, value in result.violations.items() if 'constr' in key}
    timed = sum(value for key, value in result.violations.items() if 'computation' in key)
    if timed:
        summary['Computation Time'] = timed
    summary['Total'] = sum(summary.values())
    (output/'violations.json').write_text(json.dumps({**violations, 'violation summary': summary}, indent=4)+'\n')


def evaluate(agent_builder, log_dir, env_list, n_episodes=1080, n_cores=-1, seed=None,
             quiet=True, render=False, interpolation_order=3, **kwargs):
    """
    Run the evaluation of an agent on a set of point environments (called by ``run.py``).

    Args:
        agent_builder ((env_info, **kwargs) -> Agent): returns an agent given the env_info and ``**kwargs``.
        log_dir (str): the output directory (``run.py`` passes a new ``eval-<time>`` directory).
        env_list (list): environments the agent is tested on.
        n_episodes (int, 1080): episodes per environment.
        n_cores (int, -1): unused; the episodes are lanes of one batched environment.
        seed (int, None): seed of the environment reset.
        quiet (bool, True): unused.
        render (bool, False): display lane 0 through a private CPU viewer; DISPLAY is required.
        interpolation_order (int, 3): interpolation of the position controller.
        kwargs (any): passed to the agent builder; ``device`` selects the simulation device and
            ``num_envs`` the number of parallel lanes.
    """
    del n_cores, quiet
    kwargs = dict(kwargs)
    device = kwargs.pop("device", None) or ("cuda:0" if __import__("torch").cuda.is_available() else "cpu")
    num_envs = kwargs.pop("num_envs", 1 if render else min(n_episodes, 64))
    path = str(log_dir)  # run.py already creates a new eval-<time> directory for every run
    report = evaluate_agent(agent_builder, path, list(env_list), n_episodes=n_episodes, num_envs=num_envs, seed=seed,
                            interpolation_order=interpolation_order, device=device, render=render, _output_dir=path, **kwargs)
    results = {}
    for task, result in report.tasks.items():
        results[task] = {"Success": result.success, "Penalty": result.penalty, "Color": result.color}
    maximum = max(report.tasks, key=lambda name: report.tasks[name].penalty)
    results["Total Score"] = {"Score": report.score, "Max Penalty": report.tasks[maximum].penalty,
                              "Color": report.tasks[maximum].color}
    with open(os.path.join(path, "results.json"), "w") as f:
        json.dump(results, f, indent=4)
    summary = "=================================================\n"
    for task, result in report.tasks.items():
        summary += "Environment: ".ljust(20) + f"{task}\n" + "Number of Episodes: ".ljust(20) + f"{n_episodes}\n"
        summary += "Success: ".ljust(20) + f"{result.success:.4f}\n" + "Penalty: ".ljust(20) + f"{result.penalty}\n"
        summary += "Number of Violations: \n"
        for key, value in result.violations.items():
            summary += f"  {key}".ljust(20) + f"{value}\n"
        summary += "-------------------------------------------------\n"
    print(summary)
    return results
