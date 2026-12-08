# Scripts

Use these tools from the repository root after installing the locked environment. See the [documentation](../docs/index.md) for Agent, Docker, evaluation and training commands ([Installation](../docs/installation.md), [MJLab](../docs/mjlab.md), [Solution Submission](../docs/submission.md), [Evaluation](../docs/evaluation.md)). Generated outputs belong in the git-ignored `artifacts/`, `logs/` or `dist/` directories.

| Script | Purpose |
|---|---|
| `local_test.sh` | Build the image and run a local tournament inside it; only the results directory is mounted |
| `live_arena.py` | Watch a tournament match and its score in the browser (viser): two local agents, two Docker images, or the replay of a recording; works without a display |
| `docker_tournament_test.py` | Build the `eval` image and play it as in the evaluation, in its own container against the PPO baseline (or two containers of the image against each other); check the results of both teams |
| `eval_ppo_checkpoints.py` | Evaluate the checkpoints of a PPO training run in MJLab and pick the best one |
| `export_ppo_checkpoint.py` | Export a checkpoint of a PPO training run to the `policy.npz` format of the PPO baseline agent |
