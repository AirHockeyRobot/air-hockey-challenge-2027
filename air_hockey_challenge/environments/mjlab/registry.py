"""MJLab environments for robot air hockey.

MJLab loads this package through its ``mjlab.tasks`` plugin entry-point group.
Importing this plugin registers the PPO training tasks.
"""

from mjlab.tasks.registry import register_mjlab_task
from baseline.ppo_baseline_agent.modified_envs.env_defend import (
    DEFEND_TRAIN_TASK_ID,
    ppo_defend_env_cfg,
    ppo_defend_runner_cfg,
)
from baseline.ppo_baseline_agent.modified_envs.env_hit import HIT_TRAIN_TASK_ID, ppo_hit_env_cfg, ppo_hit_runner_cfg
from baseline.ppo_baseline_agent.modified_envs.env_prepare import (
    PREPARE_TRAIN_TASK_ID,
    ppo_prepare_env_cfg,
    ppo_prepare_runner_cfg,
)
from baseline.ppo_baseline_agent.modified_envs.ppo_task import PPORunner

# PPO training tasks of the PPO baseline: the single-robot tasks with the PPO action, observation and reward.
for task_id, env_cfg, runner_cfg in (
    (HIT_TRAIN_TASK_ID, ppo_hit_env_cfg, ppo_hit_runner_cfg),
    (DEFEND_TRAIN_TASK_ID, ppo_defend_env_cfg, ppo_defend_runner_cfg),
    (PREPARE_TRAIN_TASK_ID, ppo_prepare_env_cfg, ppo_prepare_runner_cfg),
):
    register_mjlab_task(task_id=task_id, env_cfg=env_cfg(), play_env_cfg=env_cfg(play=True), rl_cfg=runner_cfg(),
                        runner_cls=PPORunner)
