# MJLab

[MJLab](https://github.com/mujocolab/mjlab) is a robot learning framework built on [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp), a GPU implementation of the MuJoCo physics engine, and PyTorch. We provide the environments in MJLab, which allows for fast training of your agents: many environments are simulated in one batch, on the GPU or on the CPU.

> **Note**
> The evaluation runs on the same MJLab environments that you train on. Use `--device cpu` to check the computation time of your agent on a machine without a GPU.

## Registered tasks

Installing the challenge registers the PPO training tasks of the PPO baseline as MJLab tasks:

| Task | Environment |
|---|---|
| `Mjlab-AirHockey-HitSingle-Iiwa-Train` | `hit_single` |
| `Mjlab-AirHockey-Defend-Iiwa-Train` | `defend` |
| `Mjlab-AirHockey-Prepare-Iiwa-Train` | `prepare` |

`list-envs` lists all registered tasks. The environments themselves are created with `make_challenge_env`, see below.

## Batched environments

Here is a simple example of how to use the batched environments:

```python
import torch
from air_hockey_challenge.framework import make_challenge_env

with make_challenge_env("defend", num_envs=4, device="cpu") as env:
    obs, info = env.reset(seed=0)             # obs: {"actor": (4, 20), "critic": (4, 20)}
    action = torch.zeros(4, 2, 7)             # [num_envs, 2, n_joints] for the cubic interpolation
    obs, reward, terminated, truncated, info = env.step(action)
    agent_obs = env.agent_observation(1)      # observation of agent 1, shape (4, 20)
```

The key things to note are the following:

- `make_challenge_env(name, num_envs=..., device=..., interpolation_order=...)` is the batched counterpart of `AirHockeyChallengeWrapper`. Observations, actions, rewards and terminations are PyTorch tensors with the environment index as the first dimension. Use `device="cuda:0"` to simulate on the GPU.
- The environment is stepped with a batch of actions of shape `[num_envs, *action_shape]`, where `env_info["action_shape"]` follows the interpolation order, see the [Action Interface](qualifying.md#action-interface).
- The puck and the mallets are modelled as capsules, and the puck moves in the plane of the table (two translations and one rotation).
- Random numbers are drawn with PyTorch generators. `reset(seed=...)` reproduces the same initial states. On the CPU a whole run is reproducible; on the GPU small floating-point differences remain between runs and can grow over long episodes.
- Rendering uses a separate CPU copy of the model and does not advance a second simulation: `run.py -r` shows the first environment.

## Wrappers

No additional wrappers are needed: the environments are batched natively.

- The PPO training tasks (`-Train`) end their episodes after 500 steps and reset finished environments automatically.
- `make_challenge_env` leaves both to you. It has no time limit, and it does not reset an environment whose episode ended: `step` returns the terminal state, and that environment must be reset with `reset(env_ids=...)` before the next `step`, otherwise MJLab raises an error. The `ChallengeCore` used by `run.py` does both; the evaluation ends the episodes of `hit`, `defend` and `prepare` after 500 steps.

## RL Training

The three training tasks (`Hit`, `Defend`, `Prepare`) can be trained with the PPO implementation of [rsl_rl](https://github.com/leggedrobotics/rsl_rl) through the `train` command of MJLab. The default is 4096 environments and about 5e8 timesteps:

```console
$ train Mjlab-AirHockey-HitSingle-Iiwa-Train --agent.logger tensorboard
```

`Mjlab-AirHockey-Defend-Iiwa-Train` and `Mjlab-AirHockey-Prepare-Iiwa-Train` train the other two policies. The runs are written to `logs/rsl_rl/<experiment>/<time>`, and a checkpoint is saved every 244 iterations (about 1e7 timesteps). `eval_ppo_checkpoints.py` evaluates every checkpoint of a run deterministically, prints the best one by mean return and writes each checkpoint as `policies/model_<iteration>.npz` into the run directory. A single checkpoint can also be exported with `export_ppo_checkpoint.py`:

```console
$ python scripts/eval_ppo_checkpoints.py --task hit --run-dir logs/rsl_rl/air_hockey_ppo_hit/RUN_DIRECTORY
$ python scripts/export_ppo_checkpoint.py logs/rsl_rl/air_hockey_ppo_hit/RUN_DIRECTORY/model_1220.pt policy.npz
```

The PPO baseline agent reads its policies from `baseline/ppo_baseline_agent/trained_models/<task>/policy.npz`; replace that file to use your policy in it. The training tasks and their hyperparameters are configured in `baseline/ppo_baseline_agent/modified_envs/ppo_task.py`.
