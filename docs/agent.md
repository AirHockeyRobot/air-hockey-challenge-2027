# Agent

We provide a base class `AgentBase` with some util functions to extract the desired state from the observation. You can inherit the base class and implement your own method in the `air_hockey_agent/agent_builder.py` file. A Dummy Agent example can be found in [Dummy Agent](framework.md#example-dummyagent).

| Method | Purpose |
|---|---|
| `reset()` | Reset all agent-local episode state (required) |
| `draw_action(observation)` | Return the action for one observation (required) |
| `get_puck_pos`, `get_puck_vel`, `get_joint_pos`, `get_joint_vel`, `get_puck_state`, `get_joint_state`, `get_ee_pose` | Extract parts of the observation |
| `episode_start(env_ids=None)` | Called when an episode starts; it calls `reset()` by default, batched agents implement it for the environments `env_ids` |
| `add_preprocessor(function)` | Append a callable to the ordered observation transforms (`preprocessors`) of the agent |
| `stop()` | Release resources such as planning threads |
| `state_dict()`, `load_state_dict(state)` | Declare the state that `save` and `load_agent` store |

`AgentBase.__init__(env_info, agent_id=1, **kwargs)` takes the `env_info` and the agent id (1 or 2 in the tournament). Extra keyword arguments from `agent_config.yml` are accepted and ignored by the base class.

## Load and Save Agent

We also provide a simple and effective way of saving and loading your agent. Implement `state_dict()` and `load_state_dict()` to declare the state that has to be stored, then save the agent to a new directory:

```python
import numpy as np
from air_hockey_challenge.framework import AgentBase, AirHockeyChallengeWrapper


class CounterAgent(AgentBase):
    def __init__(self, env_info, agent_id=1, **kwargs):
        super().__init__(env_info, agent_id, **kwargs)
        self.steps = 0
        self.history = np.zeros(3)

    def reset(self):
        self.steps = 0

    def draw_action(self, observation):
        self.steps += 1
        action = np.zeros((2, 7))
        action[0] = self.get_joint_pos(observation)
        return action

    def state_dict(self):
        return {"steps": self.steps, "history": self.history}

    def load_state_dict(self, state):
        self.steps = int(state["steps"])
        self.history = np.asarray(state["history"])


env = AirHockeyChallengeWrapper("hit")
agent = CounterAgent(env.env_info)
agent.save("checkpoints/counter")                          # must be a new directory
restored = CounterAgent.load_agent("checkpoints/counter", env.env_info)
env.close()
```

The state may contain numbers, strings, booleans, `None`, lists, tuples, dictionaries with string keys, numeric NumPy arrays and PyTorch tensors. Other Python objects are rejected, and loading a checkpoint does not run code from the file. A checkpoint contains the declared state, the state of the observation preprocessors and the CPU random number generators; handles and threads are rebuilt when loading. The agent is reconstructed with the class (or the `builder=` function) you pass to `load_agent`, which has to match the saved class.

The provided PPO, Classic, hitting and defending agents support `save` and `load_agent`. Preprocessors have to be named functions or objects with `state_dict`/`load_state_dict`; the builder recreates them when loading.

> **Note**
> A checkpoint stores the agent, not the state of the environment. Agents that plan with a wall-clock time budget, such as the Classic baseline, do not continue deterministically after loading.

## Provided agents

| `--example` | Agent |
|---|---|
| `ppo_baseline` | PPO baseline (`baseline/ppo_baseline_agent`), returned by the default `agent_builder.py` |
| `baseline` | Classic baseline (`baseline/baseline_agent`) with trajectory planning and optimization; needs the `classic` extra |
| `hit-agent`, `defend-agent` | Trajectory-planning examples for the hit and defend tasks (`examples/control`) |
