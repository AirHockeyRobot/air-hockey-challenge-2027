"""The challenge framework: Agent base class, environments and evaluation Core (imported lazily)."""

__all__ = [
    "AgentBase", "AirHockeyChallengeWrapper", "ChallengeCore", "ChallengeEnv", "EnvInfo",
    "InterpolationOrder", "make_challenge_env",
]


def __getattr__(name: str):
    if name == "InterpolationOrder":
        from air_hockey_challenge.environments.position_control import InterpolationOrder
        return InterpolationOrder
    if name == "AgentBase":
        from air_hockey_challenge.framework.agent_base import AgentBase
        return AgentBase
    if name == "ChallengeCore":
        from air_hockey_challenge.framework.challenge_core import ChallengeCore
        return ChallengeCore
    if name == "AirHockeyChallengeWrapper":
        from air_hockey_challenge.framework.air_hockey_challenge_wrapper import AirHockeyChallengeWrapper
        return AirHockeyChallengeWrapper
    if name in {"ChallengeEnv", "EnvInfo", "make_challenge_env"}:
        from air_hockey_challenge.framework import challenge_env
        return getattr(challenge_env, name)
    raise AttributeError(name)
