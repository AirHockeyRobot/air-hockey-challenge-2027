# Solution Submission

Submissions are not open yet. Until then, you can build the Docker image of your agent and test it locally.

To test your image, run the script outside the Docker container:

```console
$ scripts/local_test.sh
```

> **Important**
> Please make sure you have the `air_hockey_agent/agent_builder.py` implemented.
>
> For testing purposes, you can copy our [Dummy Agent](framework.md#example-dummyagent) example.

> **Note**
> The default configuration plays one full game of 45000 steps. For a quick check you can pass arguments to `run.py`, for example `scripts/local_test.sh --device cpu --steps_per_game 100 --n_episodes 1`.

The script first builds your Docker image, which takes several minutes the first time, and then plays a tournament game in a container. The image is named `air-hockey-mjlab:local` and the results are written to `logs/docker-local-<time>-<pid>/eval-<time>/`; set `AIR_HOCKEY_IMAGE` and `AIR_HOCKEY_LOG_DIR` to change them. A run that finishes without error writes `result_Home.json` there.

`local_test.sh` runs your agent in the same process as the simulation. In the evaluation, it runs in its own container and receives the observations from the game over a socket. Before you submit, also test that setup, as described below.

## Playing containerized agents

In the evaluation, your agent runs in its own container, started with `run.py -e tournament_server`, and plays against the PPO baseline, which runs with the simulation outside of your container. You can test this setup on your machine:

```console
$ python scripts/docker_tournament_test.py \
    --image air-hockey-mjlab:local --log-dir logs/docker-mixed \
    --mode mixed --n-episodes 1 --steps-per-game 100 --device cpu --startup-timeout 60
```

The evaluation allows 60 s for your container to start and build your agent; `--startup-timeout 60` applies the same limit. `--mode remote` plays two containers of your image against each other instead. Use a new `--log-dir` for every run and `--skip-build` to reuse an existing image. The script checks the results of both teams, removes its containers at the end and writes `validation.json`.
