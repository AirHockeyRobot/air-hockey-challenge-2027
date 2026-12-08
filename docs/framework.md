# Challenge Framework

The general framework of the challenge consists of two key components, i.e., your `Agent` and the environment. `run.py` evaluates your agent with the `ChallengeCore`, which passes the observations to the agents and their actions to the MJLab environment `ChallengeEnv`.

```
  Agent  --- action [2, 7] --->  ChallengeCore  --->  ChallengeEnv (MJLab)
  (agent_builder.py)  <--- observation, reward, done, info ---
```

You should modify `air_hockey_agent/agent_builder.py` to develop `[YOUR AGENT]`. The provided `build_agent` returns the PPO baseline, so the repository runs out of the box.

## Example: DummyAgent

We build up a `DummyAgent` as a first example. The agent will hold static at its initial joint position.

```python
import numpy as np
from air_hockey_challenge.framework import AgentBase


class DummyAgent(AgentBase):
    def __init__(self, env_info, agent_id=1, **kwargs):
        super().__init__(env_info, agent_id, **kwargs)
        self.hold_position = None

    def reset(self):
        self.hold_position = None

    def draw_action(self, observation):
        if self.hold_position is None:
            self.hold_position = self.get_joint_pos(observation)
        velocity = np.zeros_like(self.hold_position)
        return np.vstack([self.hold_position, velocity])  # [desired position, desired velocity]


def build_agent(env_info, **kwargs):
    return DummyAgent(env_info, **kwargs)
```

`AgentBase` is a base class that provides several util functions to get specific observations. Further details can be found in [Agent](agent.md).

`env_info` is a dictionary that contains all of the necessary information about the environment. Further details can be found in [env_info](environments.md#env_info).

Two functions are necessary: `reset` and `draw_action`. `reset` is called at the beginning of each episode. At each step, `draw_action` should return an ndarray whose shape depends on the interpolation order. With the default cubic interpolation the shape is `[2, number_of_joints]`, consisting of the **[Desired Position]** and **[Desired Velocity]**; see the [Action Interface](qualifying.md#action-interface).

You also need to implement the function `build_agent`, which returns an object of your agent. It is called with `env_info` and the remaining entries of `agent_config.yml`, i.e. your agent parameters and keys such as `steps_per_game`, so it should accept `**kwargs`.

Agents that act on many environments at once can set `batched = True` and receive a batch of observations. Batched agents can be used in the local tournament (`-e tournament`); the evaluation of `hit`, `defend` and `prepare` builds one agent per episode and does not accept them. A batched agent cannot be submitted: in the evaluation, `run.py -e tournament_server` calls `draw_action` with the observation of a single game, see [Solution Submission](submission.md). See `examples/hold_agent.py` for a minimal pair of a scalar and a batched agent.

## Run

You can check the available arguments of `run.py` by

```console
$ python run.py -h
```

To start the evaluation locally

```console
$ python run.py -e hit -n 1 --device cpu
```

`-e` selects the environments (`hit`, `defend`, `prepare`, `tournament`, or `tournament_server` for a remote agent), `-n` the number of episodes, `-r` renders, and `--device` selects the simulation device (`cuda:0` or `cpu`; the default is `cuda:0` when a GPU is available). `--example` runs one of the provided agents instead of yours: `hit-agent`, `defend-agent`, `baseline` (the Classic baseline) or `ppo_baseline`.

The default configuration is `air_hockey_agent/agent_config.yml`:

| Key | Meaning |
|---|---|
| `interpolation_order` | Trajectory interpolation of the position controller, see the [Action Interface](qualifying.md#action-interface) |
| `env` | Environments to evaluate; the tournament can only be used alone |
| `n_episodes` | Episodes per environment; games in a tournament |
| `steps_per_game` | Length of one tournament game (45000 steps for a full game) |
| `log_dir`, `seed`, `render` | Output directory, seed, rendering |

You can append your own agent parameters to the config file; they are passed to the init of your agent. Command-line arguments override the config values of the same name.

Note that in the remote evaluation, you need to put agent related arguments in `air_hockey_agent/agent_config.yml`. The evaluation related arguments will be overwritten.
