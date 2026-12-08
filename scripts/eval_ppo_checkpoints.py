#!/usr/bin/env python3
"""Evaluate the checkpoints of a PPO training run in MJLab and pick the best one.

Every checkpoint of the run (``ppo_runner_cfg`` saves one per 244 iterations, about 1e7 steps) is exported to the
``policy.npz`` format (``scripts/export_ppo_checkpoint.py``) and rolled out deterministically for ``--episodes``
episodes with the unbiased per-lane quota of ``rollout`` below.  The best checkpoint is the one with the highest mean
return.  Results are cached in the output JSON, so running again during training only evaluates new checkpoints.

  python scripts/eval_ppo_checkpoints.py --task hit --run-dir logs/rsl_rl/air_hockey_ppo_hit/<run>
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch

import mjlab  # noqa: F401  (load the task plugins before modified_envs, which they import back)
from mjlab.envs import ManagerBasedRlEnv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_ppo_checkpoint import export  # noqa: E402

STEPS_PER_ITERATION = 4096 * 10
CONFIGS = {"hit": ("env_hit", "ppo_hit_env_cfg"), "defend": ("env_defend", "ppo_defend_env_cfg"),
           "prepare": ("env_prepare", "ppo_prepare_env_cfg")}


# Torch versions of the hidden-layer activations of rsl_rl (``resolve_nn_activation``).
TORCH_ACTIVATIONS = {
    "elu": torch.nn.functional.elu, "selu": torch.nn.functional.selu, "relu": torch.relu,
    "crelu": torch.nn.functional.celu, "lrelu": torch.nn.functional.leaky_relu, "tanh": torch.tanh,
    "sigmoid": torch.sigmoid, "softplus": torch.nn.functional.softplus, "gelu": torch.nn.functional.gelu,
    "swish": torch.nn.functional.silu, "mish": torch.nn.functional.mish, "identity": lambda x: x,
}


class TorchPolicy:
    """Batched Torch version of ``NumpyPolicy``: every layer ``w{i}``/``b{i}`` and the stored activation."""

    def __init__(self, path, device):
        d = np.load(path)
        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
        count = 0
        while f"w{count}" in d.files:
            count += 1
        self.w, self.b = [t(d[f"w{i}"]) for i in range(count)], [t(d[f"b{i}"]) for i in range(count)]
        self.activation = TORCH_ACTIVATIONS[str(d["activation"]) if "activation" in d.files else "tanh"]
        self.mean, self.var, self.eps, self.clip = d["obs_mean"], d["obs_var"], float(d["epsilon"]), float(d["clip_obs"])
        self.mean_t, self.var_t = t(self.mean), t(self.var)

    def act(self, obs):
        x = torch.clamp((obs - self.mean_t) / torch.sqrt(self.var_t + self.eps), -self.clip, self.clip)
        for w, b in zip(self.w[:-1], self.b[:-1]):
            x = self.activation(x @ w + b)
        return torch.clamp(x @ self.w[-1] + self.b[-1], -30.0, 30.0)


def make_env(task: str, envs: int, device: str) -> ManagerBasedRlEnv:
    module, builder = CONFIGS[task]
    cfg = getattr(importlib.import_module(f"baseline.ppo_baseline_agent.modified_envs.{module}"), builder)(num_envs=envs)
    return ManagerBasedRlEnv(cfg, device=device)


def rollout(env: ManagerBasedRlEnv, policy: TorchPolicy, episodes: int) -> np.ndarray:
    """Per-episode (return, length, ended by fatal constraint, large-reward event) of the first
    ``ceil(episodes / num_envs)`` episodes of every lane.

    A fixed count per lane keeps the sample unbiased: stopping at the first ``episodes`` completions over all lanes
    drops the episodes still running, which are preferentially the long ones.
    """
    n, quota = env.num_envs, -(-episodes // env.num_envs)
    obs, _ = env.reset()
    ret = torch.zeros(n, device=env.device); length = torch.zeros(n, device=env.device)
    event = torch.zeros(n, dtype=torch.bool, device=env.device)
    count = torch.zeros(n, dtype=torch.long, device=env.device)
    records = []
    while bool((count < quota).any()):
        obs, reward, terminated, truncated, _ = env.step(policy.act(obs["actor"]))
        ret += reward; length += 1; event |= reward >= 100
        done = terminated | truncated
        for lane in torch.nonzero(done & (count < quota)).flatten().tolist():
            records.append((float(ret[lane]), int(length[lane]), bool(terminated[lane] and reward[lane] < 0), bool(event[lane])))
        count += done.long()
        ret[done] = 0; length[done] = 0; event[done] = False
    return np.array(records, dtype=float)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=tuple(CONFIGS), required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--envs", type=int, default=500)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--every", type=int, default=1, help="evaluate every n-th checkpoint (the last one always)")
    p.add_argument("--output", type=Path, help="default: <run-dir>/checkpoint_eval.json")
    args = p.parse_args()

    output = args.output or args.run_dir / "checkpoint_eval.json"
    results = {int(r["iteration"]): r for r in json.loads(output.read_text())["checkpoints"]} if output.exists() else {}
    checkpoints = sorted((int(re.fullmatch(r"model_(\d+)\.pt", f.name).group(1)), f)
                         for f in args.run_dir.glob("model_*.pt"))
    chosen = checkpoints[::args.every] + checkpoints[-1:]
    todo = [(it, f) for it, f in dict(chosen).items() if it not in results]
    env = make_env(args.task, args.envs, args.device) if todo else None
    for it, checkpoint in todo:
        policy_path = args.run_dir / "policies" / f"model_{it}.npz"
        diff = export(checkpoint, policy_path)
        assert diff < 1e-4, (checkpoint, diff)
        rec = rollout(env, TorchPolicy(policy_path, env.device), args.episodes)
        results[it] = dict(iteration=it, timesteps=it * STEPS_PER_ITERATION, episodes=len(rec),
                           return_mean=float(rec[:, 0].mean()), return_std=float(rec[:, 0].std(ddof=1)),
                           length_mean=float(rec[:, 1].mean()), fatal_rate=float(rec[:, 2].mean()),
                           success_rate=float(rec[:, 3].mean()), policy=str(policy_path))
        r = results[it]
        print(f"iter {it:6d} ({r['timesteps'] / 1e6:6.1f}M steps)  return {r['return_mean']:9.1f}  "
              f"success {r['success_rate']:.3f}  fatal {r['fatal_rate']:.3f}  length {r['length_mean']:6.1f}", flush=True)
        output.write_text(json.dumps(dict(task=args.task, run_dir=str(args.run_dir),
                                          checkpoints=[results[k] for k in sorted(results)]), indent=2) + "\n")
    if results:
        best = max(results.values(), key=lambda r: r["return_mean"])
        print(f"best by mean return: iter {best['iteration']}  return {best['return_mean']:.1f}  "
              f"success {best['success_rate']:.3f}  -> {best['policy']}")
    if env is not None:
        env.close()


if __name__ == "__main__":
    main()
