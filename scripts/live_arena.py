#!/usr/bin/env python3
"""Live arena: watch a tournament match and its score in the browser.

    # two local agents: agent (air_hockey_agent/agent_builder.py) | baseline (Classic) | ppo
    python scripts/live_arena.py local --home agent --away ppo
    # two Docker images in the local daemon (image = prefix + name)
    python scripts/live_arena.py remote my-solution:latest air-hockey-mjlab:local
    # a finished match
    python scripts/live_arena.py replay logs/arena-local-<time>/recording

Open the printed address (default http://localhost:8080). The match is played on this machine by
the tournament entry points ``run_tournament`` / ``run_remote_tournament`` with their rules,
scoring, result files and recording; this script only shows one game (batch lane) and its score
through a viser web page, so it also works without a display, e.g. on a remote machine or next to
Docker. Replay shows recorded states only: no agent is run and no physics is stepped.

How it attaches: with ``render=True`` the tournament calls ``env.render(lane=0)`` after every policy
step. While a match is shown, ``broadcast`` replaces ``ChallengeEnv.render`` with a function that
sends the state and the environment's ``tournament/score``, ``tournament/goals`` and
``tournament/match_faults`` to the page, and restores it afterwards.
"""

from __future__ import annotations

import argparse
import copy
import html
import importlib
import json
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Same view as StateRenderer in air_hockey_challenge/utils/replay_dataset.py:
# look-at (0, 0, .1), distance 3.2, azimuth 90 deg, elevation -45 deg.
CAMERA_LOOK_AT = (0., 0., .1)
CAMERA_POSITION = (0., -3.2*np.cos(np.pi/4), .1 + 3.2*np.sin(np.pi/4))
SPEEDS = (.25, .5, 1., 2., 4., 8.)

# Local agents: name -> (module with build_agent, display name).
AGENTS = {
    "agent": ("air_hockey_agent.agent_builder", "Your agent"),
    "baseline": ("baseline.baseline_agent.baseline_agent", "Classic baseline"),
    "ppo": ("baseline.ppo_baseline_agent.agent", "PPO baseline"),
}


# Scoreboard ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Score:
    """Score of one lane as kept by the Tournament environment (Home first)."""
    score: tuple[int, int] = (0, 0)
    goals: tuple[int, int] = (0, 0)
    faults: tuple[int, int] = (0, 0)

    @classmethod
    def from_info(cls, info, lane):
        """Read ``tournament/score``, ``tournament/goals`` and ``tournament/match_faults`` of ``lane``."""
        def pair(key):
            value = info.get(key)
            if value is None:
                return (0, 0)
            row = value[lane]
            row = row.tolist() if hasattr(row, "tolist") else list(row)
            return int(row[0]), int(row[1])
        return cls(pair("tournament/score"), pair("tournament/goals"), pair("tournament/match_faults"))


def match_clock(seconds):
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    return f"{minutes:02d}:{seconds:02d}"


def scoreboard_html(teams, score, *, clock="00:00", total="15:00", status="", step=None, steps=None):
    """Self-contained HTML of the scoreboard (no external resources)."""
    home, away = (html.escape(str(name)) for name in teams)
    progress = f"step {step:,} / {steps:,}" if step is not None and steps else ""
    status = html.escape(status)
    cell = "padding:2px 8px;text-align:center"
    return f"""
<div style="font-family:system-ui,sans-serif;border-radius:8px;padding:10px 12px;
            background:#141a22;color:#eef2f7;line-height:1.3">
  <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
    <div style="flex:1;text-align:center;font-weight:600;color:#ff8a7a;overflow-wrap:anywhere">{home}</div>
    <div style="font-size:34px;font-weight:700;font-variant-numeric:tabular-nums;white-space:nowrap">
      {score.score[0]} : {score.score[1]}</div>
    <div style="flex:1;text-align:center;font-weight:600;color:#7ab8ff;overflow-wrap:anywhere">{away}</div>
  </div>
  <table style="width:100%;margin-top:6px;font-size:13px;color:#c5ceda;border-collapse:collapse">
    <tr><td style="{cell}">{score.goals[0]}</td><td style="{cell};color:#8a96a6">goals</td>
        <td style="{cell}">{score.goals[1]}</td></tr>
    <tr><td style="{cell}">{score.faults[0]}</td><td style="{cell};color:#8a96a6">faults</td>
        <td style="{cell}">{score.faults[1]}</td></tr>
  </table>
  <div style="display:flex;justify-content:space-between;margin-top:6px;font-size:12px;color:#8a96a6">
    <span style="font-variant-numeric:tabular-nums">{clock} / {total}</span><span>{progress}</span>
  </div>
  <div style="margin-top:4px;font-size:13px;font-weight:600;color:#ffd479">{status}</div>
</div>"""


class ArenaBoard:
    """A viser server showing one lane of a match with its scoreboard.

    ``show`` is cheap to call every policy step: frames are dropped unless ``due``
    (at most ``fps`` per second). The playback controls are read through ``paused``
    and ``speed``.
    """

    def __init__(self, mj_model, *, teams=("Home", "Away"), mode="LIVE", host="127.0.0.1", port=8080,
                 fps=30., steps=None, step_dt=.02):
        import mujoco
        import viser
        from mjviser import ViserMujocoScene

        if fps <= 0:
            raise ValueError("fps must be positive")
        self._mujoco = mujoco
        self.model = copy.deepcopy(mj_model)
        self.data = mujoco.MjData(self.model)
        self.teams, self.mode, self.steps, self.step_dt = tuple(teams), mode, steps, float(step_dt)
        self._period, self._last = 1./fps, -np.inf
        self._lock = threading.Lock()
        self._score, self._step, self._status = Score(), 0, mode

        self.host, self.port = host, port
        self.server = viser.ViserServer(host=host, port=port, label="Air Hockey Arena", verbose=False)
        self.server.initial_camera.position = CAMERA_POSITION
        self.server.initial_camera.look_at = CAMERA_LOOK_AT
        self.scene = ViserMujocoScene(self.server, self.model, num_envs=1)
        gui = self.server.gui
        gui.add_markdown("### Air Hockey Arena")
        self._board = gui.add_html(self._html())
        self._pause = gui.add_checkbox("Pause", initial_value=False)
        self._speed = gui.add_dropdown("Speed", tuple(f"{s:g}x" for s in SPEEDS), initial_value="1x")
        self.show(self.data.qpos.copy(), force=True)

    @property
    def paused(self):
        return bool(self._pause.value)

    @property
    def speed(self):
        return float(self._speed.value.rstrip("x"))

    def due(self):
        return time.monotonic() - self._last >= self._period

    def show(self, qpos, *, step=None, score=None, force=False):
        """Display ``qpos`` (and update the scoreboard) if a frame is due or ``force``."""
        if not force and not self.due():
            return False
        with self._lock:
            self._last = time.monotonic()
            qpos = np.asarray(qpos, dtype=np.float64)
            if qpos.shape != (self.model.nq,):
                raise ValueError(f"qpos has shape {qpos.shape}, the model expects ({self.model.nq},)")
            self.data.qpos[:] = qpos
            self._mujoco.mj_kinematics(self.model, self.data)
            self.scene.update_from_mjdata(self.data)
            if step is not None:
                self._step = int(step)
            if score is not None:
                self._score = score
            self._board.content = self._html()
        return True

    def set_status(self, status):
        with self._lock:
            self._status = status
            self._board.content = self._html()

    def _html(self):
        total = match_clock(self.steps*self.step_dt) if self.steps else "--:--"
        return scoreboard_html(self.teams, self._score, clock=match_clock(self._step*self.step_dt), total=total,
                               status=self._status, step=self._step, steps=self.steps)

    @property
    def url(self):
        host = "localhost" if self.host in ("0.0.0.0", "127.0.0.1") else self.host
        return f"http://{host}:{self.port}"

    def close(self):
        self.server.stop()


class Pacer:
    """Keep a step loop at ``board.speed`` times real time; rebases when the speed changes or after a pause."""

    def __init__(self, board, step_dt):
        self.board, self.step_dt = board, float(step_dt)
        self._anchor = None

    def reset(self):
        self._anchor = None

    def tick(self, step):
        board = self.board
        if board.paused:
            while board.paused:
                time.sleep(.05)
            self._anchor = None
        speed = board.speed
        now = time.monotonic()
        if self._anchor is None or self._anchor[2] != speed:
            self._anchor = (now, step, speed)
            return
        wall, first, _ = self._anchor
        delay = wall + (step - first)*self.step_dt/speed - now
        if delay > 0:
            time.sleep(delay)
        elif delay < -.5:
            self._anchor = (now, step, speed)  # The match is slower than real time; do not try to catch up.


# Live matches -------------------------------------------------------------------------------------

def agent_builder(name):
    if name not in AGENTS:
        raise ValueError(f"unknown agent {name!r}; choose from {sorted(AGENTS)}")
    return importlib.import_module(AGENTS[name][0]).build_agent


@contextmanager
def broadcast(make_board, *, lane=0, realtime=True):
    """Show lane ``lane`` of every ``render=True`` tournament step on the board ``make_board(env)``.

    The board is built on the first step. ``realtime`` paces the match to the board's speed
    (the agents' computation time is measured inside the step and is not affected). The yielded
    session dict holds ``board`` and the number of ``steps`` seen.
    """
    from air_hockey_challenge.framework.challenge_env import ChallengeEnv

    original = ChallengeEnv.render
    session = {"board": None, "steps": 0, "pacer": None}
    watched = int(lane)

    def render(env, record=False, *, lane=0, width=1280, height=720):
        del record, lane, width, height  # The tournament always asks for lane 0; the arena chooses its own lane.
        board = session["board"]
        if board is None:
            if not 0 <= watched < env.num_envs:
                raise ValueError(f"lane {watched} out of range for {env.num_envs} games")
            board = session["board"] = make_board(env)
            session["pacer"] = Pacer(board, board.step_dt)
        session["steps"] = step = session["steps"] + 1
        last = board.steps is not None and step >= board.steps
        if last or board.due():
            base = env.base_env
            board.show(base.sim.data.qpos[watched].detach().cpu().numpy(), step=step,
                       score=Score.from_info(base.extras, watched), force=last)
        if realtime and not last:
            session["pacer"].tick(step)

    ChallengeEnv.render = render
    try:
        yield session
    finally:
        ChallengeEnv.render = original


def board_factory(teams, steps_per_game, **options):
    """``make_board`` for ``broadcast``: a board on the environment's model and step interval."""
    def make(env):
        base = env.base_env
        return ArenaBoard(base.sim.mj_model, teams=teams, steps=steps_per_game,
                          step_dt=float(getattr(base, "step_dt", .02)), **options)
    return make


def final_status(report, lane, teams, steps_per_game):
    score, penalty, winner = report.scores[lane], report.penalties[lane], report.winners[lane]
    result = "Draw" if winner == 0 else f"{teams[winner - 1]} wins"
    text = f"FINISHED - {result} {score[0]}:{score[1]} (penalty points {penalty[0]:g} / {penalty[1]:g})"
    if steps_per_game != 45_000:
        text += " - short match, not an official result"
    return text


def _distinct(home, away):
    return (home, away) if home != away else (f"{home} (Home)", f"{away} (Away)")


def _watch(run, teams, steps_per_game, lane, realtime, board_options, log_dir):
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir/"arena.json").write_text(json.dumps({"teams": list(teams), "lane": lane}, indent=2) + "\n")
    with broadcast(board_factory(teams, steps_per_game, **board_options), lane=lane, realtime=realtime) as session:
        try:
            report = run()
        except BaseException as error:
            if session["board"] is not None:
                session["board"].set_status(f"ERROR - {type(error).__name__}: {error}")
            raise
    board = session["board"]
    board.set_status(final_status(report, lane, teams, steps_per_game))
    return board, report


def watch_local(home, away, log_dir, *, steps_per_game=45_000, n_games=1, lane=0, seed=None, device=None,
                realtime=True, **board_options):
    """Play two local agents (names from ``AGENTS``) with ``run_tournament`` and show the match.

    Results and the recording are written to ``log_dir`` as by ``run.py -e tournament``
    (``result_Home.json``, ``result_Away.json``, ``recording/``) plus ``arena.json`` with the
    display names. Returns ``(board, report)``; the board keeps serving until ``board.close()``.
    """
    from air_hockey_challenge.framework.evaluate_tournament import run_tournament

    build_home, build_away = agent_builder(home), agent_builder(away)
    run = lambda: run_tournament(build_home, str(log_dir), build_agent_2=build_away, agent_2_kwargs={"agent_id": 2},
                                 steps_per_game=steps_per_game, n_episodes=n_games, seed=seed, render=True,
                                 save_away_data=True, **({"device": device} if device else {}))
    teams = _distinct(AGENTS[home][1], AGENTS[away][1])
    return _watch(run, teams, steps_per_game, lane, realtime, board_options, log_dir)


def watch_remote(home, away, log_dir, *, image_prefix, steps_per_game=45_000, n_games=1, lane=0, seed=None,
                 device=None, realtime=True, startup_timeout=60., port_base=8000, **board_options):
    """Play two Docker images ``image_prefix + name`` with ``run_remote_tournament`` and show the match.

    The images must already be in the local Docker daemon; the simulation runs on this machine and
    each agent in its own container, as in ``scripts/docker_tournament_test.py``.
    """
    from air_hockey_challenge.framework.evaluate_tournament import run_remote_tournament

    run = lambda: run_remote_tournament(home, away, str(log_dir), steps_per_game, n_games, seed=seed, render=True,
                                        save_away_data=True, device=device, image_prefix=image_prefix,
                                        startup_timeout=startup_timeout, port_base=port_base)
    return _watch(run, _distinct(home, away), steps_per_game, lane, realtime, board_options, log_dir)


# Replay -------------------------------------------------------------------------------------------

def load_match(recording_dir, *, lane=0):
    """Return ``(mj_model, step_dt, frames)``; each frame is ``(qpos, Score)`` of ``lane``."""
    from air_hockey_challenge.utils.replay_dataset import Recording, recreate, state_frames

    recording = Recording(recording_dir)
    if not 0 <= lane < recording.manifest["fingerprint"]["num_envs"]:
        raise ValueError("lane out of range")
    try:
        # The MuJoCo model is recreated on CPU, as for MP4 rendering of a recording.
        with recreate(recording, device="cpu") as env:
            model = copy.deepcopy(env.base_env.sim.mj_model)
    except TypeError:
        model = _display_model(recording.manifest["creation"])
    frames = [(frame["qpos"].copy(), Score.from_info(frame["info"], lane))
              for frame in state_frames(recording_dir, lane=lane)]
    if not frames:
        raise ValueError("recording contains no frames for this lane")
    if frames[0][0].shape != (model.nq,):
        raise ValueError(f"recorded states have {frames[0][0].shape[0]} positions, the model has {model.nq}")
    return model, float(recording.manifest["dt"]), frames


def _display_model(creation):
    """Model for a recording whose environment options this checkout does not have.

    A recording made with extra environment options (e.g. a modified evaluation environment) cannot be
    recreated here. Only the geometry and kinematic tree matter for showing recorded positions, so the
    standard model of the same task is used instead.
    """
    from air_hockey_challenge.framework.challenge_env import make_challenge_env

    order = creation.get("interpolation_order", 3)
    with make_challenge_env(creation.get("task", "tournament"), num_envs=1, device="cpu",
                            interpolation_order=tuple(order) if isinstance(order, list) else order) as env:
        return copy.deepcopy(env.base_env.sim.mj_model)


def team_names(recording_dir, lane=0):
    """Display names from ``arena.json``, else from ``result_<team>.json``, else Home/Away."""
    try:
        teams = json.loads((Path(recording_dir).parent/"arena.json").read_text())["teams"]
        if len(teams) == 2:
            return tuple(teams)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    for path in sorted(Path(recording_dir).parent.glob("result_*.json")):
        try:
            names = tuple(json.loads(path.read_text())["Games"][f"Game-{lane}"]["Final score"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if len(names) == 2:
            return names
    return ("Home", "Away")


def replay_status(recording_dir, lane, teams, last):
    """Winner from ``result_*.json`` (mapped to the display names), else just the final score."""
    final = f"{last.score[0]}:{last.score[1]}"
    for path in sorted(Path(recording_dir).parent.glob("result_*.json")):
        try:
            game = json.loads(path.read_text())["Games"][f"Game-{lane}"]
            names, winner = list(game["Final score"]), game["Winner"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if winner == "Draw":
            return f"REPLAY - Draw {final}"
        if winner in names:
            return f"REPLAY - {teams[names.index(winner)]} wins {final}"
    return f"REPLAY - final {final}"


def open_replay(recording_dir, *, lane=0, teams=None, **board_options):
    """Load the match and serve its first frame; returns ``(board, frames, finished_status)`` for ``play``."""
    model, step_dt, frames = load_match(recording_dir, lane=lane)
    teams = tuple(teams) if teams else team_names(recording_dir, lane)
    board = ArenaBoard(model, teams=teams, mode="REPLAY", steps=len(frames), step_dt=step_dt, **board_options)
    return board, frames, replay_status(recording_dir, lane, teams, frames[-1][1])


def play(board, frames, finished, *, loop=False, stop=None):
    """Play ``frames`` on ``board`` until ``stop`` (a threading.Event) is set.

    The board gets a frame slider in addition to pause and speed; at the end the last
    frame is held with the ``finished`` status (or the match restarts with ``loop``).
    """
    last_index = len(frames) - 1
    seek = board.server.gui.add_slider("Frame", min=0, max=last_index, step=1, initial_value=0)
    state = {"index": 0, "jump": None}

    @seek.on_update
    def _(event):
        if event.client is not None:  # Moved by a viewer; server-side updates have no client.
            state["jump"] = int(seek.value)

    pacer, done = Pacer(board, step_dt=board.step_dt), False
    board.set_status("REPLAY")
    while stop is None or not stop.is_set():
        jump, state["jump"] = state["jump"], None
        if jump is not None:
            state["index"], done = jump, False
            pacer.reset()
            board.set_status("REPLAY")
        index = state["index"]
        qpos, score = frames[index]
        at_end = index >= last_index
        if board.paused:  # Keep following the slider while paused; never block in the pacer here.
            if jump is not None:
                board.show(qpos, step=index + 1, score=score, force=True)
            pacer.reset()
            time.sleep(.05)
            continue
        if board.show(qpos, step=index + 1, score=score, force=at_end or index == 0 or jump is not None):
            seek.value = index
        if at_end:
            if loop:
                state["index"] = 0
                pacer.reset()
                continue
            if not done:
                board.set_status(finished)
                done = True
            time.sleep(.05)
            continue
        pacer.tick(index)
        state["index"] = index + 1


# Command line -------------------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    view = argparse.ArgumentParser(add_help=False)
    view.add_argument("--host", default="127.0.0.1", help="page address; 0.0.0.0 lets other machines watch")
    view.add_argument("--port", type=int, default=8080, help="page port; agent containers use 8000 and up")
    view.add_argument("--fps", type=float, default=30., help="maximum frames sent to the page per second")
    view.add_argument("--lane", type=int, default=0, help="game (batch lane) to show")
    match = argparse.ArgumentParser(add_help=False)
    match.add_argument("--steps", type=int, default=45_000, help="policy steps per game (45000 = full match)")
    match.add_argument("--games", type=int, default=1, help="games, played as batch lanes")
    match.add_argument("--seed", type=int)
    match.add_argument("--device", help="simulation device, e.g. cpu or cuda:0 (default: CUDA if available)")
    match.add_argument("--log-dir", type=Path, help="default: logs/arena-<mode>-<time>")
    match.add_argument("--no-realtime", action="store_true", help="run as fast as possible instead of at page speed")
    commands = parser.add_subparsers(dest="mode", required=True)
    local = commands.add_parser("local", parents=[view, match], help="two local agents")
    local.add_argument("--home", choices=sorted(AGENTS), default="agent")
    local.add_argument("--away", choices=sorted(AGENTS), default="ppo")
    remote = commands.add_parser("remote", parents=[view, match], help="two Docker images in the local daemon")
    remote.add_argument("home", help="Home name (image = prefix + name)")
    remote.add_argument("away", help="Away name")
    remote.add_argument("--prefix", default="", help="image name prefix, for example a registry path (default: none)")
    remote.add_argument("--port-base", type=int, default=8000, help="first agent container port")
    remote.add_argument("--startup-timeout", type=float, default=60.)
    replay = commands.add_parser("replay", parents=[view], help="a finished match")
    replay.add_argument("recording", type=Path, help="the recording/ directory of a tournament run")
    replay.add_argument("--teams", nargs=2, metavar=("HOME", "AWAY"), help="default: from arena.json / result_*.json")
    replay.add_argument("--loop", action="store_true")
    args = parser.parse_args(argv)
    if args.mode != "replay" and args.log_dir is None:
        args.log_dir = ROOT/"logs"/datetime.now().strftime(f"arena-{args.mode}-%Y-%m-%d_%H-%M-%S")
    return args


def main(argv=None):
    args = parse_args(argv)
    view = dict(host=args.host, port=args.port, fps=args.fps)
    address = f"http://{'localhost' if args.host in ('0.0.0.0', '127.0.0.1') else args.host}:{args.port}"
    stop, board = threading.Event(), None
    try:
        if args.mode == "replay":
            print(f"Loading {args.recording}, then serving {address}", flush=True)
            board, frames, finished = open_replay(args.recording, lane=args.lane, teams=args.teams, **view)
            print(f"Replay on {address}; Ctrl-C to quit.", flush=True)
            play(board, frames, finished, loop=args.loop, stop=stop)
            return 0
        match = dict(steps_per_game=args.steps, n_games=args.games, lane=args.lane, seed=args.seed,
                     device=args.device, realtime=not args.no_realtime)
        print(f"Arena on {address} (the view starts with the first step). Results: {args.log_dir}", flush=True)
        if args.mode == "local":
            board, report = watch_local(args.home, args.away, args.log_dir, **match, **view)
        else:
            board, report = watch_remote(args.home, args.away, args.log_dir, image_prefix=args.prefix,
                                         startup_timeout=args.startup_timeout, port_base=args.port_base,
                                         **match, **view)
        print(f"Match finished: scores {report.scores}, penalties {report.penalties}. "
              f"The page stays open; Ctrl-C to quit.", flush=True)
        stop.wait()
    except KeyboardInterrupt:
        stop.set()
    finally:
        if board is not None:
            board.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
