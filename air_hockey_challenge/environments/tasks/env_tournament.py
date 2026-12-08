"""Tournament task configuration, rules, and stateful diagnostics."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from air_hockey_challenge.environments.mjlab import AIR_HOCKEY_ENTITY_NAME
from air_hockey_challenge.environments.mjlab.challenge_diagnostics import publish_challenge_diagnostics
from air_hockey_challenge.environments.mjlab.puck_contact import policy_contact
from air_hockey_challenge.environments.position_control import (
    InterpolationOrder,
    TournamentJointTrajectoryActionCfg,
)
from air_hockey_challenge.environments.tasks.env_base import (
    MALLET_PUCK_CONTACT_SENSOR,
    OPPONENT_MALLET_PUCK_CONTACT_SENSOR,
    POLICY_DECIMATION,
    custom_reward,
    zero_reward,
)
from air_hockey_challenge.environments.tasks.env_double import (
    make_double_scene_cfg,
    make_double_simulation_cfg,
)
from air_hockey_challenge.environments.tasks.env_hitting import (
    _arena,
    hit_observation,
)
from air_hockey_challenge.environments.tasks.env_hitting_single import (
    HIT_WIDTH,
    TABLE_LENGTH,
    TABLE_WIDTH,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.viewer import ViewerConfig

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.manager_base import ManagerTermBaseCfg

GOAL_WIDTH = 0.25
CENTER_THRESHOLD = 0.15
STUCK_VEL_THRESHOLD = 0.025
SIDE_TIMEOUT = 15.0
POLICY_DT = 0.02


def tournament_puck_state(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
    arena = _arena(env)
    ids = torch.arange(18, 21, dtype=torch.long, device=env.device)
    return arena.data.joint_pos[:, ids], arena.data.joint_vel[:, ids]


def tournament_boundary(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Boundary check in world coordinates, including the goal openings."""
    pos, _ = tournament_puck_state(env)
    return (torch.abs(pos[:, 0]) > TABLE_LENGTH / 2.0) | (
        torch.abs(pos[:, 1]) > TABLE_WIDTH / 2.0
    )


def tournament_excessive_speed(
    env: ManagerBasedRlEnv, limit: float = 100.0
) -> torch.Tensor:
    _, vel = tournament_puck_state(env)
    return torch.linalg.vector_norm(vel, dim=-1) > limit


def reset_tournament_diagnostics(
    diagnostics: object,
    env_ids: torch.Tensor | slice,
    puck_x: torch.Tensor,
) -> torch.Tensor:
    """Initialize the rule state of a point; lanes that already played a point keep goals, faults and score."""
    start_side = torch.where(puck_x < 0, torch.ones_like(puck_x), -torch.ones_like(puck_x))
    diagnostics.timer[env_ids] = 0.0
    diagnostics.start_side[env_ids] = start_side
    diagnostics.prev_side[env_ids] = start_side
    fresh = ~diagnostics.initialized[env_ids]
    for name in ("faults", "goals", "score"):
        value = getattr(diagnostics, name)
        value[env_ids] = torch.where(fresh[:, None], torch.zeros_like(value[env_ids]), value[env_ids])
    diagnostics.initialized[env_ids] = True
    diagnostics.has_hit[env_ids] = False
    diagnostics.reason[env_ids] = 0
    return start_side


def _get_tournament_diagnostics(env: ManagerBasedRlEnv) -> tournament_diagnostics | None:
    if not hasattr(env, "termination_manager"):
        return None
    for term_cfg in env.termination_manager._class_term_cfgs:
        if isinstance(term_cfg.func, tournament_diagnostics):
            return term_cfg.func
    return None


def reset_tournament(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
    """Reset both robots and serve the puck.

    The first point of a game is served from a random side; later points from the side the rules determined
    (the side that conceded the goal, or the opponent of the faulting side).
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    arena = _arena(env)
    q = arena.data.default_joint_pos[env_ids].clone()
    dq = torch.zeros_like(q)
    puck_ids = torch.arange(18, 21, dtype=torch.long, device=env.device)

    count = len(env_ids)
    if count == 0:
        return
    generators = getattr(env, "_tournament_generators", None)
    if generators is None:
        choice = torch.randint(0, 2, (count,), device=env.device)
        raw_x = torch.empty(count, device=env.device).uniform_(-0.7, -0.2)
        y = torch.empty(count, device=env.device).uniform_(-HIT_WIDTH, HIT_WIDTH)
    else:
        # Each match owns its stream: batching and resets of other lanes must
        # not change this lane's next serve. Keep all three draws per reset,
        # including the unused side choice when a match already has a server.
        choices, xs, ys = [], [], []
        for env_id in env_ids.tolist():
            generator = generators[env_id]
            options = {"device": generator.device, "generator": generator}
            choices.append(torch.randint(0, 2, (), **options))
            xs.append(torch.empty((), device=generator.device).uniform_(-0.7, -0.2, generator=generator))
            ys.append(torch.empty((), device=generator.device).uniform_(-HIT_WIDTH, HIT_WIDTH, generator=generator))
        choice = torch.stack(choices).to(env.device)
        raw_x = torch.stack(xs).to(env.device)
        y = torch.stack(ys).to(env.device)
    start_side = torch.where(choice == 0, -1.0, 1.0)
    diag = _get_tournament_diagnostics(env)
    if diag is not None:
        kept = diag.initialized[env_ids]
        start_side = torch.where(kept, diag.start_side[env_ids], start_side)
    x = raw_x * start_side
    q[:, puck_ids] = torch.stack((x, y, torch.zeros_like(x)), dim=-1)
    dq[:, puck_ids] = 0.0
    arena.write_joint_state_to_sim(q, dq, env_ids=env_ids)


class tournament_diagnostics:
    """Stateful Tournament termination; advances exactly once per policy step."""

    def __init__(self, cfg: ManagerTermBaseCfg, env: ManagerBasedRlEnv):
        self._env = env
        self.timer = torch.zeros(env.num_envs, dtype=torch.float64, device=env.device)
        self.prev_side = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
        self.start_side = torch.zeros_like(self.prev_side)
        self.faults = torch.zeros((env.num_envs, 2), dtype=torch.int32, device=env.device)
        self.goals = torch.zeros((env.num_envs, 2), dtype=torch.int32, device=env.device)
        self.has_hit = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.reason = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.score = torch.zeros((env.num_envs, 2), dtype=torch.int32, device=env.device)
        self.initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        learner_sensor_name: str,
        opponent_sensor_name: str,
    ) -> torch.Tensor:
        pos, vel = tournament_puck_state(env)
        x, y, vx = pos[:, 0], pos[:, 1], vel[:, 0]

        new_side = torch.sign(x)
        same_side = new_side == self.prev_side
        self.timer = torch.where(
            same_side,
            self.timer + POLICY_DT,
            torch.zeros_like(self.timer),
        )
        # The remembered side flips whenever the puck changes side, also at x == 0.
        self.prev_side = torch.where(same_side, self.prev_side, -self.prev_side)

        timeout = (self.timer > SIDE_TIMEOUT) & (torch.abs(x) >= CENTER_THRESHOLD)
        fault_1 = timeout & (self.prev_side == -1.0)
        fault_2 = timeout & (self.prev_side == 1.0)
        self.faults[:, 0] += fault_1.to(self.faults.dtype)
        self.faults[:, 1] += fault_2.to(self.faults.dtype)
        # every third fault scores for the opponent
        self.score[:, 1] += (fault_1 & (self.faults[:, 0] % 3 == 0)).to(self.score.dtype)
        self.score[:, 0] += (fault_2 & (self.faults[:, 1] % 3 == 0)).to(self.score.dtype)
        self.start_side = torch.where(fault_1, -1.0, self.start_side)
        self.start_side = torch.where(fault_2, 1.0, self.start_side)

        goal = (torch.abs(x) > TABLE_LENGTH / 2.0) & (
            torch.abs(y) <= GOAL_WIDTH / 2.0
        )
        # A side timeout takes precedence over a goal in the same step.
        goal &= ~timeout
        right_goal = goal & (x > TABLE_LENGTH / 2.0)
        left_goal = goal & (x < -TABLE_LENGTH / 2.0)
        self.goals[:, 0] += right_goal.to(self.goals.dtype)
        self.goals[:, 1] += left_goal.to(self.goals.dtype)
        self.score[:, 0] += right_goal.to(self.score.dtype)
        self.score[:, 1] += left_goal.to(self.score.dtype)
        self.start_side = torch.where(right_goal, -1.0, self.start_side)
        self.start_side = torch.where(left_goal, 1.0, self.start_side)

        stuck = (torch.abs(x) < CENTER_THRESHOLD) & (
            torch.abs(vx) < STUCK_VEL_THRESHOLD
        )
        boundary = tournament_boundary(env)
        excessive_speed = tournament_excessive_speed(env)
        self.reason.zero_()
        self.reason |= torch.where(goal, 1, 0)
        self.reason |= torch.where(boundary, 2, 0)
        self.reason |= torch.where(excessive_speed, 4, 0)
        self.reason |= torch.where(stuck, 8, 0)
        self.reason = torch.where(timeout, 16, self.reason)

        contact_1 = policy_contact(env, learner_sensor_name)
        contact_2 = policy_contact(env, opponent_sensor_name)
        self.has_hit |= contact_1

        env.extras["air_hockey/contact"] = contact_1.clone()
        env.extras["air_hockey/contact_robot2"] = contact_2.clone()
        env.extras["air_hockey/has_hit"] = self.has_hit.clone()
        env.extras["air_hockey/done_reason"] = self.reason.clone()
        env.extras["tournament/timer"] = self.timer.clone()
        env.extras["tournament/faults"] = self.faults.clone()
        env.extras["tournament/goals"] = self.goals.clone()
        env.extras["tournament/score"] = self.score.clone()
        env.extras["tournament/match_faults"] = self.faults.clone()
        env.extras["tournament/start_side"] = self.start_side.clone()
        return self.reason != 0

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        world_pos, _ = tournament_puck_state(self._env)
        reset_tournament_diagnostics(self, env_ids, world_pos[env_ids, 0])


def tournament_env_cfg(
    *,
    num_envs: int = 1,
    interpolation_order: tuple[InterpolationOrder, InterpolationOrder] = (3, 3),
    custom_reward_function: Callable[[object], torch.Tensor] | None = None,
) -> ManagerBasedRlEnvCfg:
    """Build the 50 Hz two-robot Tournament task configuration.

    The caller supplies 28-D ``[q1, dq1, q2, dq2]`` actions for both robots.
    Observations:
      actor: 46-D observations of both robots, each in its own base frame
      critic: 46-D world-frame view
    """
    observations = {
        "actor": ObservationGroupCfg(
            {
                "learner_view": ObservationTermCfg(
                    func=hit_observation,
                    params={"mode": "agents"},
                )
            },
            enable_corruption=False,
            nan_policy="error",
        ),
        "critic": ObservationGroupCfg(
            {
                "world_view": ObservationTermCfg(
                    func=hit_observation,
                    params={"mode": "critic"},
                )
            },
            enable_corruption=False,
            nan_policy="error",
        ),
    }
    actions: dict[str, ActionTermCfg] = {
        "joint_trajectory": TournamentJointTrajectoryActionCfg(
            entity_name=AIR_HOCKEY_ENTITY_NAME,
            interpolation_order=interpolation_order,
        )
    }
    events = {
        "reset_tournament": EventTermCfg(
            func=reset_tournament,
            mode="reset",
        ),
        "challenge_diagnostics": EventTermCfg(
            func=publish_challenge_diagnostics,
            mode="step",
            params={"task": "tournament"},
        ),
    }
    rewards = {
        "zero": RewardTermCfg(func=zero_reward, weight=1.0)
        if custom_reward_function is None
        else RewardTermCfg(
            func=custom_reward,
            weight=1.0,
            params={"custom_reward_function": custom_reward_function},
        ),
    }
    terminations = {
        "tournament": TerminationTermCfg(
            func=tournament_diagnostics,
            params={
                "learner_sensor_name": MALLET_PUCK_CONTACT_SENSOR,
                "opponent_sensor_name": OPPONENT_MALLET_PUCK_CONTACT_SENSOR,
            },
        ),
    }
    cfg = ManagerBasedRlEnvCfg(
        scene=make_double_scene_cfg(num_envs, with_contact_sensor=True),
        observations=observations,
        actions=actions,
        events=events,
        rewards=rewards,
        terminations=terminations,
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.WORLD,
            distance=3.5,
            elevation=-45.0,
            azimuth=90.0,
        ),
        sim=make_double_simulation_cfg(),
        decimation=POLICY_DECIMATION,
        episode_length_s=900.0,
        auto_reset=False,
        scale_rewards_by_dt=False,
    )
    return cfg
