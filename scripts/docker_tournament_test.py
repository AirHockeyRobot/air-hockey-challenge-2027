"""Build the eval image and play it as in the evaluation: in its own container, against the PPO baseline.

The match runs on the host; each containerized agent runs in its own container, with nothing mounted into it.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


DEFAULT_IMAGE = "air-hockey-mjlab:local"  # the image scripts/local_test.sh builds


def build_image(image, build_args=()):
    command = ["docker", "build", "--target", "eval", "-t", image]
    for value in build_args:
        command.extend(["--build-arg", value])
    subprocess.run([*command, str(ROOT)], check=True)


def validate_results(output, report, teams):
    import numpy as np
    from air_hockey_challenge.utils.replay_dataset import Recording

    output = Path(output)
    recording = Recording(output / "recording")
    steps = int(recording.manifest["steps"])
    timings = np.stack([record["computation_time"] for record in recording])
    for side, team in enumerate(teams):
        result = json.loads((output / f"result_{team}.json").read_text())
        for lane, scores in enumerate(report.scores):
            game = result["Games"][f"Game-{lane}"]
            if game["Final score"] != dict(zip(teams, scores)):
                raise AssertionError("result JSON lost a team's score")
            directory = output / f"Game_{lane}" / team
            # These are the trusted files just produced by this run.
            dataset = np.load(directory / "dataset.pkl", allow_pickle=True)
            if len(dataset) != steps or not dataset[-1][-1]:
                raise AssertionError("incomplete match dataset")
            times = np.load(directory / "computation_time.npy", allow_pickle=False)
            np.testing.assert_array_equal(times, timings[:, lane, side])
            if not (directory / "violations.json").is_file():
                raise AssertionError("missing per-team violations")
    return {"both_team_artifacts": True}


def run_docker_tournament(*, image=None, log_dir=None, steps_per_game=45000,
                          n_episodes=1, device="cpu", seed=None, mode="mixed",
                          skip_build=False, build_args=(), startup_timeout=60.,
                          port_base=8000):
    import docker
    from air_hockey_challenge.framework.evaluate_tournament import (
        _remote_team_names, run_remote_tournament, run_remote_vs_local_tournament,
    )

    image = image or DEFAULT_IMAGE
    output = Path(log_dir) if log_dir else ROOT / "logs" / datetime.now().strftime("docker-%Y-%m-%d_%H-%M-%S-%f")
    if mode not in ("remote", "mixed"):
        raise ValueError("mode must be remote or mixed")
    if (output / "recording").exists():
        raise FileExistsError(f"use a new output directory: {output}")
    if not skip_build:
        build_image(image, build_args)
    prefix, _, name = image.rpartition("/")
    prefix = prefix + "/" if prefix else ""
    run_id = str(uuid.uuid4())
    names = (name, name) if mode == "remote" else (name,)
    teams = _remote_team_names(names)
    options = dict(steps_per_game=steps_per_game, n_episodes=n_episodes, seed=seed,
        device=device, save_away_data=True, image_prefix=prefix,
        startup_timeout=startup_timeout, port_base=port_base,
        container_kwargs={"labels": {"air-hockey.run": run_id}})
    if mode == "remote":
        report = run_remote_tournament(name, name, output, **options)
    else:
        report = run_remote_vs_local_tournament(name, output, **options)
    checks = validate_results(output, report, teams)
    client = docker.from_env()
    try:
        image_id = client.images.get(image).id
        remaining = client.containers.list(all=True, filters={"label": f"air-hockey.run={run_id}"})
        if remaining:
            raise AssertionError("match containers were not cleaned up")
    finally:
        client.close()
    result = {"passed": True, "mode": mode, "image": image, "image_id": image_id,
        "team_names": teams, "device": device, "seed": seed, "games": n_episodes,
        "steps_per_game": steps_per_game, "runtime_dependency_mounts": [],
        "no_remaining_match_containers": True, "report": asdict(report), **checks}
    output.mkdir(parents=True, exist_ok=True)
    (output / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"passed": True, "output": str(output), "teams": teams}, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", help=f"Docker image reference (default: {DEFAULT_IMAGE})")
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--steps-per-game", type=int, default=45000)
    parser.add_argument("--n-episodes", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--mode", choices=("remote", "mixed"), default="mixed",
                        help="mixed: your image against the local PPO baseline, as in the evaluation; "
                             "remote: two containers of your image")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--build-arg", dest="build_args", action="append", default=[])
    parser.add_argument("--startup-timeout", type=float, default=60.,
                        help="seconds for a container to start and build its agent (60 in the evaluation)")
    parser.add_argument("--port-base", type=int, default=8000)
    run_docker_tournament(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
