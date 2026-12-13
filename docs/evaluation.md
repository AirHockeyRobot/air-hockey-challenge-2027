# Evaluation

The evaluation is conducted on our server, where your agent runs in its own container and plays against our baseline agent. Submissions are not open yet, see [Solution Submission](submission.md).

## What is evaluated

We evaluate the agent by playing one full game against the PPO baseline. Locally, the same game is played by running

```console
$ python run.py -e tournament --n_episodes 1 --steps_per_game 45000
```

That means that we load the default config file `air_hockey_agent/agent_config.yml` and overwrite the parameters related to the evaluation. You can append your agent related parameters in the config file. Your agent plays as `Home`, the PPO baseline as `Away`.

The team with the higher final score wins the game, provided that its penalty points (see [Metric](#metric)) do not exceed 1.5 per 500 steps, i.e. 135 in a full game; otherwise the game is a draw.

> **Note**
> The server simulates and scores the game with its own copy of the challenge's code, so changes to the environment or the evaluation have no effect there. Inside your image the server only starts your agent with `run.py -e tournament_server`; keep this entry point working.

You can also evaluate your agent on the three training environments, for example with 100 episodes each (each episode has at most 500 steps):

```console
$ python run.py -e hit defend prepare -n 100
```

## Dataset

For a local run the results are written to `--log_dir` (default `logs/`), in a new directory `eval-<time>` for every run. A local tournament writes the following files, with `Home` as the team name:

```
logs/eval-{datetime}
├── result_Home.json
├── Game_0
│   └── Home
│       ├── computation_time.npy
│       ├── ee_constr.npy
│       ├── joint_pos_constr.npy
│       ├── joint_vel_constr.npy
│       ├── link_constr.npy
│       ├── dataset.pkl
│       └── violations.json
└── recording              # a numeric record of the whole run
```

`result_Home.json` holds the winner, the final score, the goals and faults per game and the constraint penalty points. You can load the files as

```python
dataset = np.load(path_to_the_file, allow_pickle=True)
```

The dataset in `dataset.pkl` stores a list of tuples, one per step, so the length of the list is the total number of steps of the evaluation. Each item in the list contains a tuple:

```python
(state[array], action[array], reward[float], next_state[array], absorbing[bool], last[bool])
```

In a tournament the state is the 46-dimensional concatenation of the observations of both agents. The other `.npy` files contain the specific info of the evaluation at each step. Loading a pickle can run code: only load `dataset.pkl` files that you produced yourself or trust.

To watch a local run again, export a video of its `recording`:

```console
$ MUJOCO_GL=egl python -m air_hockey_challenge.utils.replay_dataset \
    logs/eval-YOUR_RUN/recording --lane 0 --video replay.mp4
```

Without `--video` the replay opens a viewer. Existing video files are not overwritten.

## Metric

The agent is evaluated by playing against the baseline agent for 45000 steps. We compute two metrics in the evaluation:

**Success Rate**: A success criterion is defined for each task. We check if the task succeeded when the episode terminates. Each episode can terminate because of two reasons:

1. Maximum number of steps reached
2. No further interaction can be in the episode.

**Deployability**: The deployability score assesses your agent in multiple aspects. Each metric is assigned one or more penalty points depending on the level of risk. When a constraint is violated, the penalty points associated with it are added up. The same violation counts once per episode; in a game, an episode is a block of 500 steps. The following are the constraints considered in the challenge:

1. Violations of the End-Effector's Position Constraints (3):
    The x-y position of the end-effector should remain within the boundaries of the table. The z position of the end-effector should remain within a range. The end-effector's position can be computed as $p = \mathrm{ForwardKinematics}(q)$. The constraints can be represented as

    $l_x < p_x$, $\quad l_y < p_y < u_y$, $\quad \mathrm{table\ height} - \mathrm{tolerance} < p_z < \mathrm{table\ height} + \mathrm{tolerance}$

    This constraint is very strict, as we use a high-gain tracking controller to improve the tracking performance. An infeasible command could potentially damage the table, end-effector or robot actuator.

2. Violations of the Elbow and Wrist Link Height Constraints (3):
    The elbow and wrist link should remain high enough to avoid collision with the table:

    $z_\mathrm{elbow} > 0.25, \quad z_\mathrm{wrist} > 0.25$

3. Violations of the Joint Position Limit Constraints (2):
    The joint position should not exceed the position limits. On the real robot, violations of the position limit trigger the emergency brake.

    $q_l < q_{cmd} < q_u$

4. Violations of the Joint Velocity Limit Constraints (1):
    The velocity should not exceed the velocity limits. The controller of the real robot is set not to exceed the velocity limits.

    $\dot{q}_l < \dot{q}_{cmd} < \dot{q}_u$

5. Computation Time (0.5 - 2):
    The computation time at each step should be smaller than 0.02 s. In the evaluation it includes the transfer of the observation and the action between the containers. An action that takes longer than 0.02 s is not used: the robot repeats its previous position command with zero velocity.

    * Penalty points 2: maximum computation time > 0.2 s or average computation time > 0.02 s
    * Penalty points 1: 0.2 s ≥ maximum computation time > 0.1 s
    * Penalty points 0.5: 0.1 s ≥ maximum computation time > 0.02 s

The constraints are the ones of [Constraints](constraints.md); the joint limits are 95 % of the real limits.

## Leaderboard

We will categorize your agent into three categories based on the deployability penalty:

* Deployable
* Improvable
* Non-deployable

Each category is ranked separately. Please see the [challenge website](https://airhockeyrobot.github.io/air-hockey-website/) for the details of the ranking.
