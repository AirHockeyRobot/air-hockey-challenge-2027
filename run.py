"""
Script that will evaluate the performance of an agent on the specified environments. The agent is imported from
air_hockey_agent/agent_builder.py, where it should be implemented.

Args:
    -c --config path/to/config.yml:  Specify the path to the config.yml that should be used. The default config is in
            air_hockey_agent/agent_config.yml. The config specifies all parameters for the evaluation. For convenience
            the environment_list, number_of_experiments and log_dir can be overriden with the args below
    -e --env "tournament":    Overrides the env parameter of the config. Specifies the environments
            which are evaluated. Multiple environments can be provided. All possible envs are: ["hit", "defend",
            "prepare", "tournament", "tournament_server"]
    -r --render: Set the flag to spawn a viewer which renders the simulation, Overrides the render param of the config
    -n --n_episodes 50: specify the number of episodes used for evaluation
    --steps_per_game 45000: number of steps of one tournament game
    --log_dir: Specify the path to the log directory, Overrides the log_dir of the config
    --example baseline: Load a provided agent instead of air_hockey_agent/agent_builder.py: "ppo_baseline", "baseline"
            (the Classic traditional robotics solution), "hit-agent" or "defend-agent".
    --device cuda:0: simulation device of the MJLab environment (default: cuda if available, else cpu).
    --host, --port: address of the agent server (tournament_server).

Examples:
    To view the baseline Agent on the hit environment:
    python run.py --example baseline -e hit -n 1 -r

    To play one tournament game against the PPO baseline:
    python run.py -e tournament

    Of course all these parameters can also just be set in a config file which is loaded by via the
     --config /path/to/conf.yml. Or just modify the default config at air_hockey_agent/agent_config.yml

"""

from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

import yaml

from air_hockey_challenge.framework.evaluate_agent import evaluate
from air_hockey_challenge.framework.evaluate_tournament import run_tournament
from air_hockey_challenge.utils.tournament_agent_server import run_tournament_server


def get_args():
    parser = ArgumentParser()
    arg_test = parser.add_argument_group("override parameters")

    env_choices = ["hit", "defend", "prepare", "tournament", "tournament_server"]

    arg_test.add_argument(
        "-e",
        "--env",
        nargs="+",
        choices=env_choices,
        help="Environments to be used.",
    )

    arg_test.add_argument(
        "-n",
        "--n_episodes",
        type=int,
        help="Each seed will run for this number of Episodes.",
    )

    arg_test.add_argument(
        "--steps_per_game",
        type=int,
        help="Number of steps per game",
    )

    arg_test.add_argument(
        "--log_dir", type=str, help="The directory in which the logs are written"
    )

    arg_test.add_argument(
        "--example",
        type=str,
        choices=["hit-agent", "defend-agent", "baseline", "ppo_baseline"],
        default="",
    )

    arg_test.add_argument(
        "-c",
        "--config",
        type=str,
        help="Path to the config file.",
    )

    arg_test.add_argument(
        "-r", "--render", action="store_true", help="If set renders the environment"
    )

    arg_test.add_argument(
        "--device", type=str, help="Simulation device of the MJLab environment, e.g. cuda:0 or cpu"
    )

    arg_test.add_argument(
        "--host", type=str, help="Host IP for tournament agent server"
    )
    arg_test.add_argument(
        "--port", type=int, help="Host port for tournament agent server"
    )

    return parser, vars(parser.parse_args())


if __name__ == "__main__":
    parser, args = get_args()
    config_path = args.pop("config") or Path(__file__).parent / "air_hockey_agent/agent_config.yml"

    # Load config
    try:
        with open(config_path) as stream:
            config = yaml.safe_load(stream)
    except (FileNotFoundError, NotADirectoryError):
        parser.error(f"config file does not exist: {config_path}")

    example = args.pop("example")
    config.update({k: v for k, v in args.items() if v is not None})
    config["env_list"] = config.pop("env")
    if config["env_list"] == ["tournament_server"] and (config.get("host") is None or config.get("port") is None):
        parser.error("-e tournament_server requires --host and --port")

    # Load Agent
    if example == "":
        from air_hockey_agent.agent_builder import build_agent
    elif example == "hit-agent":
        from examples.control.hitting_agent import build_agent
    elif example == "defend-agent":
        from examples.control.defending_agent import build_agent
    elif example == "baseline":
        from baseline.baseline_agent.baseline_agent import build_agent
    elif example == "ppo_baseline":
        from baseline.ppo_baseline_agent.agent import build_agent

    config["log_dir"] = Path(config["log_dir"]) / datetime.now().strftime("eval-%Y-%m-%d_%H-%M-%S")

    if "tournament" in config["env_list"]:
        assert config["env_list"] == ["tournament"], "The tournament environment can only be used alone"
        run_tournament(build_agent, **config)
    elif "tournament_server" in config["env_list"]:
        assert config["env_list"] == ["tournament_server"], "The tournament server environment can only be used alone"
        run_tournament_server(build_agent, **config)
    else:
        assert config["env_list"], "At least one environment has to be specified"
        evaluate(build_agent, **config)
