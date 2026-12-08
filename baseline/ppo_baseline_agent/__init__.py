"""PPO baseline agent (hit, defend and prepare policies behind a state machine) and its training tasks."""

__all__ = ["PPOBaselineAgent", "build_agent"]


def __getattr__(name):  # the agent imports NumPy-only modules; keep the package import light
    if name in ("PPOBaselineAgent", "build_agent"):
        from baseline.ppo_baseline_agent import agent
        return getattr(agent, name)
    raise AttributeError(name)
