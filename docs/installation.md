# Installation

The codebase for the challenge is in the [GitHub repo](https://github.com/AirHockeyRobot/air-hockey-challenge-2027). Submissions are not open yet; until then you can build a Docker image of your agent and test it locally, see [Solution Submission](submission.md).

However, the Docker image is not well supported for GUI. We suggest you develop your agent locally in a `uv` environment and only run the Docker image without rendering.

## Install the Air Hockey Challenge Locally

Requirements: Linux x86-64, [uv](https://docs.astral.sh/uv/) and Python 3.11. Simulation and training on a GPU need an NVIDIA driver compatible with CUDA 12.8; the evaluation also runs on the CPU.

You first need to clone our GitHub repo, create the environment from the lock file and activate it:

```console
$ git clone --branch main https://github.com/AirHockeyRobot/air-hockey-challenge-2027.git
$ cd air-hockey-challenge-2027
$ uv sync --locked --extra classic --extra tournament
$ source .venv/bin/activate
```

`source .venv/bin/activate` activates the environment in the current shell; repeat it in every new shell. All commands in this documentation are run from the repository root in an activated environment.

The extras install optional dependencies:

* `classic`: SciPy, OSQP and NLopt, needed by the Classic baseline agent.
* `tournament`: the Docker Python client, needed to play agents in Docker containers against each other.

`uv sync` installs exactly the extras you list and removes the others, so list every extra you need in one command.

To verify that everything works you can run our example hit agent:

```console
$ python run.py -e hit --example hit-agent -n 1 --device cpu
```

Add `-r` to render the simulation; this needs a display with OpenGL.

> **Note**
> The first run compiles the MuJoCo Warp kernels, which takes some seconds; later runs load them from the cache. The output also contains messages that do not indicate a problem: `Attach conflict when attaching 'AirHockeyDouble'`, `friction[...] (0.0) < MJ_MINMU (1e-05) ... may cause NaN`, `MULTICCD is enabled, but the scene contains CCD pairs without multicontact support` and, on a machine or container without an NVIDIA driver, `Could not find or load the NVIDIA CUDA driver`.

> **Note**
> The environment is locked to MJLab 1.6.0, MuJoCo / MuJoCo Warp 3.14.0, Warp 1.17.0 and PyTorch 2.9.0 (CUDA 12.8 build). Do not upgrade or downgrade these packages separately. Install the challenge into its own environment: its packages `air_hockey_challenge` and `baseline` have the same names as those of earlier editions of the challenge.

### Training on a GPU

The command above already installs everything needed to simulate and train on an NVIDIA GPU: the CUDA build of PyTorch and MuJoCo Warp. Select the GPU with `--device cuda:0`, which is also the default when a GPU is available. See [MJLab](mjlab.md) for the batched environments and the RL training.

## Build the Docker Image

We use Docker to provide a portable environment. Our Docker image can be viewed as a snapshot of a Linux VM with an already set-up Python environment. This environment can be modified to accommodate any requirements needed for the development of your agent. We then take the modified image and use it to run your agent on our server.

### Prerequisite

1. Install Docker Engine.

    > **Important**
    > Linux users need to install the **Docker Engine (Server)** instead of the **Docker Desktop**.

    The installation guide of the [Docker Engine](https://docs.docker.com/engine/install/) can be found here. If you are using Linux, please don't forget the [post-install](https://docs.docker.com/engine/install/linux-postinstall/) procedure.

The image is based on `uv`'s Python 3.11 image and runs on the CPU. The NVIDIA Container Toolkit is not needed.

### Installation

Build your image from the Dockerfile in the repository root:

```console
$ docker build --target eval -t air-hockey-mjlab:local .
```

The first build may take several minutes. There is no pre-built public image.

### Using the Image

The `eval` image starts a local tournament by default. To get a shell for development, build the `dev` target, whose working directory is `/src/2027-challenge`, and run the container:

```console
$ docker build --target dev -t air-hockey-mjlab:dev .
$ docker run --rm -it air-hockey-mjlab:dev
```

The terminal attaches to the container and you are ready to run some code. To verify that everything works you can run our example `hit-agent`:

```console
$ python run.py -e hit --example hit-agent -n 1 --device cpu
```

Rendering is not available inside the container. To exit the container press `CTRL + d`.

A few tips for Docker development:

* The code is copied into the image when it is built. After you change your agent, rebuild the image, or mount your working directory into the `dev` container, e.g. `docker run --rm -it -v "$PWD":/src/2027-challenge air-hockey-mjlab:dev`.
* Make sure all dependencies are installed in your Docker image.

### Installing Custom Dependencies

If you just want to add Python dependencies, add them with `uv` and rebuild the image. The Dockerfile installs the environment from `uv.lock`, so the lock file must be updated:

```console
$ uv add <package>
$ docker build --target eval -t air-hockey-mjlab:local .
```

To add other dependencies you can modify the Dockerfile and rebuild the image. Add a `RUN your-install-command` below the `apt-get` line of the `base` stage. Keep in mind to auto-accept all questions that might come up during the installation.

For example to add nano to the image the command would be

```docker
RUN apt-get update && apt-get -y install nano
```

More detailed documentation on Dockerfiles can be found [here](https://docs.docker.com/reference/dockerfile/).

## What's next?

With your environment set up you can explore the environments and examples we provide and start developing your own agent in `air_hockey_agent`. A good start would be understanding the [challenge framework](framework.md) we provide.

While you are welcome to modify any part of the environment, evaluation etc., please keep in mind that the evaluation server simulates and scores the game with its own copy of the challenge's code, so your changes to it have no effect there. Inside your image, the server only starts your agent with `python 2027-challenge/run.py -e tournament_server --host 0.0.0.0 --port <port>`. Keep this entry point working.
