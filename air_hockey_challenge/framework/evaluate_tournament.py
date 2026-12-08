"""Tournament scoring and evaluation: local games (``run_tournament``) and games of containerized agents.

The games are played as lanes of one batched environment; ``n_cores`` is accepted and unused.
Agents that take longer than 20 ms repeat their previous position command with zero velocity.
Each side writes ``result_<team>.json`` and, per game, ``Game_<i>/<team>/`` with its dataset and diagnostics.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from statistics import mode
from pathlib import Path
import json
import io
import tarfile
import time

import numpy as np
import yaml

from air_hockey_challenge.framework.challenge_core import ChallengeCore
from air_hockey_challenge.framework.challenge_env import make_challenge_env
from air_hockey_challenge.framework.evaluation_common import (
    TournamentEvaluationReport,
    _constraint_penalty_by_blocks,
    block_violations,
    to_numpy as _np,
    violation_summary,
)
from air_hockey_challenge.framework.randomness import build_game_agents, GameRandomStream, ScopedAgent
from air_hockey_challenge.utils.tournament_agent_wrapper import (
    RemoteTournamentAgentWrapper, RemoteVsLocalTournamentAgentWrapper, _TournamentAgentSide,
)
from air_hockey_challenge.utils.replay_dataset import RolloutRecorder


class TournamentScorer:
    def __init__(self, num_envs):
        self.constraints = [defaultdict(list), defaultdict(list)]
        self.times = [[], []]
        self.penalties = np.zeros((num_envs, 2))
        self.steps, self.last_info = 0, None
        self.violation_log = [[{} for _ in range(num_envs)] for _ in range(2)]
        self.constraint_names = [(), ()]
        self._block = 0

    def consume(self, record):
        self.last_info = record["info"]
        for side in range(2):
            for name, values in self.last_info["constraints_value"][side].items():
                self.constraints[side][name].append(_np(values))
            self.times[side].append(_np(record["computation_time"])[:, side])
        self.steps += 1
        if self.steps % 500 == 0:
            self._flush()

    def _flush(self):
        if not self.times[0]:
            return
        for side in range(2):
            self.constraint_names[side] = tuple(self.constraints[side])
            self.penalties[:, side] += _constraint_penalty_by_blocks(self.constraints[side], self.times[side])
            for lane in range(self.penalties.shape[0]):
                self.violation_log[side][lane].update(
                    block_violations(self.constraints[side], self.times[side], lane, self._block))
        self._block += 1
        self.constraints = [defaultdict(list), defaultdict(list)]
        self.times = [[], []]

    def violations(self, side, lane):
        """Per-game violation dict: ``Episode <block>`` entries plus ``Violation Summary``."""
        self._flush()
        entries = dict(self.violation_log[side][lane])
        entries["Violation Summary"] = violation_summary(
            entries, self.constraint_names[side], self.penalties[lane, side])
        return entries

    def result(self, output_dir=""):
        if self.last_info is None:
            raise ValueError("no tournament steps")
        self._flush()
        scores = _np(self.last_info["tournament/score"])
        faults = _np(self.last_info["tournament/match_faults"])
        allowed = 1.5*(self.steps/500.)
        winners = np.zeros(len(scores), dtype=np.int64)
        winners[(scores[:, 0] > scores[:, 1]) & (self.penalties[:, 0] <= allowed)] = 1
        winners[(scores[:, 1] > scores[:, 0]) & (self.penalties[:, 1] <= allowed)] = 2
        return TournamentEvaluationReport(scores.tolist(), faults.tolist(), self.penalties.tolist(),
                                           winners.tolist(), int(mode(winners.tolist())), str(output_dir))


def _default_device():
    import torch
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _play(build_lane_agents, n_games, steps_per_game, seed, interpolation_order, device, time_limit, output_dir, save_away_data=False, team_names=("Home", "Away"), render=False):
    if n_games < 1 or not 1 <= steps_per_game <= 45_000:
        raise ValueError("positive n_games and 1..45000 steps_per_game required")
    seed = int(np.random.SeedSequence().generate_state(1)[0]) if seed is None else int(seed)
    recording_path = Path(output_dir) / "recording"
    if recording_path.exists():
        raise FileExistsError(f"recording already exists: {recording_path}; use a new log directory")
    with make_challenge_env("tournament", interpolation_order=interpolation_order, num_envs=n_games, device=device,
                            independent_rng=True, rng_seed=seed) as env:
        first, second = build_lane_agents(env.env_info, seed, env.device)
        scorer = TournamentScorer(n_games)
        core = ChallengeCore(first, env, opponent_agent=second, time_limit=time_limit, auto_reset=True)
        try:
            with RolloutRecorder(env, recording_path, evaluation={
                "kind": "tournament", "steps_per_game": steps_per_game,
                "seed_protocol": "seed + game_index; independent environment and scalar-agent streams",
            }) as recorder:
                core.recorder = recorder
                recorder.manifest.update(time_limit=time_limit, core_auto_reset=True, core_max_episode_steps=None,
                                         core={"auto_reset": True, "max_episode_steps": None})
                core.reset(seed=seed)
                for step in range(steps_per_game):
                    core.step(final=step == steps_per_game - 1)
                    scorer.consume(recorder.last_record)
                    if render:
                        env.render(lane=0)
            from air_hockey_challenge.framework.tournament_artifacts import export_tournament_artifacts
            export_tournament_artifacts(recording_path, output_dir, scorer, save_away_data=save_away_data,
                                        team_names=team_names)
        finally:
            core.close()
        return scorer


def _convert(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


def _result_json(scorer, report, name_1, name_2, side):
    """``result_<name>.json`` of one side (0 = Home/agent 1, 1 = Away/agent 2)."""
    violations = [scorer.violations(side, lane) for lane in range(len(report.scores))]
    summaries = defaultdict(list)
    for game in violations:
        for key, value in game["Violation Summary"].items():
            summaries[key].append(value)
    result = {"Winner": ["Draw", name_1, name_2][report.overall_winner],
              "Mean Violations": {k: float(np.mean(v)) for k, v in summaries.items()}, "Games": {}}
    for lane, (score, faults) in enumerate(zip(report.scores, report.faults)):
        result["Games"][f"Game-{lane}"] = {
            "Winner": ["Draw", name_1, name_2][report.winners[lane]],
            "Final score": {name_1: score[0], name_2: score[1]},
            "Goals scored": {name_1: score[0] - faults[1] // 3, name_2: score[1] - faults[0] // 3},
            "Faults": {name_1: faults[0], name_2: faults[1]},
            "Constraint penalty points": report.penalties[lane][side],
            ("Constraint violation summary" if side == 0 else "Constraint violations"): violations[lane]["Violation Summary"],
        }
    return result


def _write_results(scorer, log_dir, names, save_away_data):
    if names[0] == names[1]:
        raise ValueError("result team names must be distinct")
    report = scorer.result(log_dir)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    for side in (0, 1) if save_away_data else (0,):
        path = Path(log_dir) / f"result_{names[side]}.json"
        path.write_text(json.dumps(_result_json(scorer, report, *names, side), indent=4, default=_convert))
    return report


def run_tournament(build_agent_1, log_dir, build_agent_2=None, agent_2_kwargs={}, steps_per_game=45000,
                   n_episodes=1, n_cores=-1, seed=None, quiet=True, render=False, save_away_data=False, **kwargs):
    """
    Run tournament games between two agents which are built by build_agent_1 and build_agent_2.

    The agent_1 keyword arguments are passed via ``**kwargs`` (``interpolation_order`` also selects the control of
    Robot 1, ``device`` selects the simulation device) and those of agent_2 via ``agent_2_kwargs``.  If
    ``build_agent_2`` is None the ``PPOBaselineAgent`` plays Robot 2.  Writes ``result_Home.json`` (and
    ``result_Away.json`` with ``save_away_data``) to ``log_dir`` and returns the Home report.

    Args:
        build_agent_1 ((env_info, **kwargs) -> Agent): builds agent 1.
        log_dir (str): the log directory.
        build_agent_2 ((env_info, **kwargs) -> Agent, None): builds agent 2.
        agent_2_kwargs (dict, {}): arguments for the second agent.
        steps_per_game (int, 45000): steps of a single game.
        n_episodes (int, 1): number of games, played as batch lanes.
        n_cores (int, -1): unused; the games are lanes of one batched environment.
        seed (int, None): game i uses seed+i for agent construction and its independent environment stream.
        quiet (bool, True): unused.
        render (bool, False): display lane 0 through a private CPU viewer; DISPLAY is required.
        save_away_data (bool, False): also write the result of agent 2.
    """
    del n_cores, quiet
    kwargs = dict(kwargs)
    device = kwargs.pop("device", None) or _default_device()
    interpolation_order = [3, 3]
    if "interpolation_order" in kwargs:
        interpolation_order[0] = kwargs["interpolation_order"]
    if "interpolation_order" in agent_2_kwargs:
        interpolation_order[1] = agent_2_kwargs["interpolation_order"]

    def build(env_info, game_seed, game_device):
        if build_agent_2 is None:
            from baseline.ppo_baseline_agent.agent import PPOBaselineAgent
            second_builder = lambda info: PPOBaselineAgent(info, 2)
        else:
            second_builder = lambda info: build_agent_2(info, **agent_2_kwargs)
        return build_game_agents(lambda info: build_agent_1(info, **kwargs), second_builder,
                                 env_info, n_episodes, game_seed, game_device)

    scorer = _play(build, n_episodes, steps_per_game, seed, tuple(interpolation_order), device, .02,
                   log_dir, save_away_data=save_away_data,
                   **({'render': True} if render else {}))
    return _write_results(scorer, log_dir, ("Home", "Away"), save_away_data)


_AGENT_CONFIG = "/src/2027-challenge/air_hockey_agent/agent_config.yml"


def _remote_team_names(names):
    """Use distinct team names so each side gets its own results."""
    teams = (names[0], "Away") if len(names) == 1 else tuple(names)
    if teams[0] == teams[1]:
        return (f"{teams[0]}_Home", f"{teams[1]}_Away")
    return teams


def _image_interpolation(client, image):
    """Read the interpolation order from the image and remove the inspection container."""
    container = client.containers.create(image)
    try:
        chunks, _ = container.get_archive(_AGENT_CONFIG)
        with tarfile.open(fileobj=io.BytesIO(b"".join(chunks))) as archive:
            member = next((item for item in archive.getmembers()
                           if item.isfile() and Path(item.name).name == "agent_config.yml"), None)
            if member is None:
                raise ValueError(f"agent_config.yml missing from image {image!r}")
            with archive.extractfile(member) as stream:
                config = yaml.safe_load(stream) or {}
        if not isinstance(config, dict):
            raise ValueError(f"agent_config.yml must be a mapping in image {image!r}")
        return config.get("interpolation_order", 3)
    finally:
        container.remove()


def _finish_container(client, container, log_path):
    """Capture final logs and clean only a container created by this match."""
    import docker

    errors = []
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("ab") as output:
            for chunk in client.api.logs(container.id, stream=True, follow=False):
                output.write(chunk)
    except docker.errors.NotFound:
        pass
    except Exception as error:
        errors.append(error)
    try:
        client.api.stop(container.id, timeout=5)
    except docker.errors.NotFound:
        pass
    except Exception as error:
        # A created-but-not-started container still needs removal below.
        if container.status != "created":
            errors.append(error)
    finally:
        deadline = time.monotonic() + 5.
        while True:
            try:
                container.remove(force=True)
                break
            except docker.errors.NotFound:
                break
            except docker.errors.APIError as error:
                # With automatic removal enabled, stop() can return while the
                # daemon is still removing the container. Retry until removal completes.
                if (error.status_code == 409 and "already in progress" in str(error.explanation)
                        and time.monotonic() < deadline):
                    time.sleep(.05)
                    continue
                errors.append(error)
                break
            except Exception as error:
                errors.append(error)
                break
    if errors:
        raise ExceptionGroup("remote container cleanup failed", errors)


def _run_remote(names, log_dir, build_agent_2, agent_2_kwargs, steps_per_game, n_episodes,
                n_cores, seed, quiet, render, save_away_data, *, device, image_prefix,
                startup_timeout, port_base, container_kwargs):
    del n_cores, quiet
    if n_episodes < 1 or not 1 <= steps_per_game <= 45_000:
        raise ValueError("positive n_episodes and 1..45000 steps_per_game required")
    if startup_timeout <= 0 or not 1 <= port_base <= 65535 - 2 * n_episodes + 1:
        raise ValueError("positive startup_timeout and a valid port range required")
    if any(not isinstance(name, str) or not name or Path(name).name != name or name in (".", "..")
           for name in names):
        raise ValueError("team names must be nonempty directory names; use image_prefix for the registry path")
    if (Path(log_dir) / "recording").exists():
        raise FileExistsError(f"recording already exists: {Path(log_dir) / 'recording'}")
    mixed = len(names) == 1
    teams = _remote_team_names(names)
    options = dict(container_kwargs or {})
    host_options = dict(options.pop("host_config", {}))
    import docker

    with ExitStack() as resources:
        client = docker.from_env()
        resources.callback(client.close)
        orders = [_image_interpolation(client, image_prefix + name) for name in names]
        if None in orders:
            # The protocol limit: a 20-substep (20, 3, 7) command is
            # 3360 bytes and cannot arrive in the single recv(1024).
            raise ValueError("remote agents cannot use interpolation_order: null; the protocol reads "
                             "one 1024-byte reply per action, smaller than a 20-substep trajectory")
        if mixed:
            orders.append(agent_2_kwargs.get("interpolation_order", 3))

        def build(env_info, game_seed, game_device):
            first, second = [], []
            for lane in range(n_episodes):
                stream = GameRandomStream(game_seed + lane, game_device)
                with stream.activate():
                    ports = [port_base + lane] if mixed else [port_base + 2 * lane, port_base + 2 * lane + 1]
                    for name, team, port in zip(names, teams, ports):
                        host_config = client.api.create_host_config(
                            port_bindings={port: port}, auto_remove=True, **host_options)
                        created = client.api.create_container(
                            image_prefix + name, detach=True, ports=[port], host_config=host_config,
                            command=f"python 2027-challenge/run.py -e tournament_server --host 0.0.0.0 --port {port}",
                            **options)
                        container = client.containers.get(created)
                        logfile = "out.log" if mixed else f"out_{team}.log"
                        resources.callback(_finish_container, client, container, Path(log_dir) / f"Game_{lane}" / logfile)
                        container.start()
                    local = None
                    try:
                        if mixed:
                            if build_agent_2 is None:
                                from baseline.ppo_baseline_agent.agent import PPOBaselineAgent
                                local = PPOBaselineAgent(env_info, 2)
                            else:
                                local = build_agent_2(env_info, **agent_2_kwargs)
                            wrapper = RemoteVsLocalTournamentAgentWrapper(
                                "localhost", ports[0], local, connect_timeout=startup_timeout)
                        else:
                            wrapper = RemoteTournamentAgentWrapper(
                                "localhost", ports[0], "localhost", ports[1], connect_timeout=startup_timeout)
                    except BaseException:
                        stop = getattr(local, "stop", None)
                        if stop is not None:
                            stop()
                        raise
                    for group, side in ((first, 1), (second, 2)):
                        agent = ScopedAgent(_TournamentAgentSide(wrapper, side), stream)
                        resources.callback(agent.stop)
                        group.append(agent)
            return first, second

        scorer = _play(build, n_episodes, steps_per_game, seed, tuple(orders), device or _default_device(),
                       .02, log_dir,
                       save_away_data=save_away_data, team_names=teams, **({'render': True} if render else {}))
        return _write_results(scorer, log_dir, teams, save_away_data)


def run_remote_vs_local_tournament(name_1, log_dir, build_agent_2=None, agent_2_kwargs={},
                                   steps_per_game=45000, n_episodes=1, n_cores=-1, seed=None,
                                   quiet=True, render=False, save_away_data=False, *, device=None,
                                   image_prefix="", startup_timeout=60., port_base=8000,
                                   container_kwargs=None):
    """Play the image ``name_1`` (Home, in its own container) against a local agent (Away, the PPO baseline by default).

    Keyword-only options select the simulator device, image name prefix (for example a
    registry path; empty by default), connection deadline, port range and Docker API options.
    Each game gets its own port and container. Logs are saved once on exit.
    ``n_cores`` is accepted; games run as independent MJLab batch lanes.
    """
    return _run_remote((name_1,), log_dir, build_agent_2, dict(agent_2_kwargs), steps_per_game,
                       n_episodes, n_cores, seed, quiet, render, save_away_data, device=device,
                       image_prefix=image_prefix, startup_timeout=startup_timeout,
                       port_base=port_base, container_kwargs=container_kwargs)


def run_remote_tournament(name_1, name_2, log_dir, steps_per_game=45000, n_episodes=1,
                          n_cores=-1, seed=None, quiet=True, render=False, save_away_data=False, *,
                          device=None, image_prefix="", startup_timeout=60.,
                          port_base=8000, container_kwargs=None):
    """Play two images against each other, each in its own container; the images must already exist.

    See ``run_remote_vs_local_tournament`` for the keyword-only options.
    For identical image names, team labels gain _Home/_Away to preserve both
    sides' scores, diagnostics and logs; the image references do not change.
    Returns the report in addition to writing the result JSONs.
    """
    return _run_remote((name_1, name_2), log_dir, None, {}, steps_per_game, n_episodes, n_cores,
                       seed, quiet, render, save_away_data, device=device, image_prefix=image_prefix,
                       startup_timeout=startup_timeout, port_base=port_base, container_kwargs=container_kwargs)
