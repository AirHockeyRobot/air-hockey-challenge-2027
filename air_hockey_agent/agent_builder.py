def build_agent(env_info, **kwargs):
    """
    Build the submission Agent.

    The shipped default is the existing PPO baseline. Replace this builder
    with your own AgentBase implementation when submitting a custom policy.

    Args:
        env_info (dict): The environment information
        kwargs (any): Additionally setting from agent_config.yml
    Returns:
         (AgentBase) An instance of the Agent
    """

    from baseline.ppo_baseline_agent.agent import PPOBaselineAgent

    return PPOBaselineAgent(env_info, **kwargs)
