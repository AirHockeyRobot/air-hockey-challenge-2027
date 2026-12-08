#!/usr/bin/env python3
"""Export an rsl_rl checkpoint of a PPO training task to the ``policy.npz`` format of the PPO baseline agent.

The result runs wherever ``baseline/ppo_baseline_agent/trained_models/<task>/policy.npz`` does: ``NumpyPolicy`` of the
PPO baseline agent and ``TorchPolicy`` of ``scripts/eval_ppo_checkpoints.py``.  rsl_rl normalizes observations as ``(x - mean) / (std + eps)``
without clipping; the npz form ``clip((x - mean) / sqrt(var + epsilon), +-clip_obs)`` reproduces it with
``var = (std + eps)**2``, ``epsilon = 0`` and ``clip_obs = inf``.  The export is checked against rsl_rl's own
deterministic inference on random observations.

  uv run python scripts/export_ppo_checkpoint.py model_1220.pt policy.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mjlab  # noqa: F401  (load the task plugins before modified_envs, which they import back)
import numpy as np
import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from baseline.ppo_baseline_agent.agent import ACTIVATIONS, NumpyPolicy
from baseline.ppo_baseline_agent.modified_envs.ppo_task import ACTION_LIMIT, ppo_runner_cfg

OBS_DIM, ACTION_DIM = 37, 6


def load_actor(checkpoint: Path) -> MLPModel:
    cfg = ppo_runner_cfg("export").actor
    actor = MLPModel(TensorDict({"actor": torch.zeros(1, OBS_DIM)}, batch_size=[1]), {"actor": ["actor"]}, "actor",
                     ACTION_DIM, hidden_dims=cfg.hidden_dims, activation=cfg.activation,
                     obs_normalization=cfg.obs_normalization, distribution_cfg=cfg.distribution_cfg)
    actor.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"])
    return actor.eval()


def export(checkpoint: Path, output: Path) -> float:
    """Write ``output`` and return the largest action difference to rsl_rl's inference (before the +-30 clip)."""
    activation = ppo_runner_cfg("export").actor.activation.lower()
    if activation not in ACTIVATIONS:
        raise ValueError(f"activation {activation!r} is not supported by NumpyPolicy; supported: {sorted(ACTIVATIONS)}")
    actor = load_actor(checkpoint)
    norm = actor.obs_normalizer
    linear = [m for m in actor.mlp if isinstance(m, torch.nn.Linear)]
    as_np = lambda t: t.detach().cpu().numpy()
    data = {f"w{i}": as_np(m.weight.T).astype(np.float32) for i, m in enumerate(linear)}
    data |= {f"b{i}": as_np(m.bias).astype(np.float32) for i, m in enumerate(linear)}
    data |= dict(
        log_std=as_np(actor.distribution.log_std_param).astype(np.float32),
        obs_mean=as_np(norm._mean[0]).astype(np.float64),
        obs_var=(as_np(norm._std[0]).astype(np.float64) + norm.eps) ** 2,
        epsilon=np.float64(0.0), clip_obs=np.float64(np.inf),
        action_low=np.full(ACTION_DIM, -ACTION_LIMIT, np.float32), action_high=np.full(ACTION_DIM, ACTION_LIMIT, np.float32),
        activation=np.array(activation), source_checkpoint=str(checkpoint))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **data)

    obs = torch.as_tensor(np.random.default_rng(0).normal(0.0, 1.0, (256, OBS_DIM)) * as_np(norm._std[0]) * 3
                          + as_np(norm._mean[0]), dtype=torch.float32)
    with torch.no_grad():
        ref = actor(TensorDict({"actor": obs}, batch_size=[len(obs)])).numpy()
    policy = NumpyPolicy(output)
    return float(np.abs(policy.forward(policy.normalize_obs(obs.numpy())) - ref).max())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    diff = export(args.checkpoint, args.output)
    print(f"{args.output}: max action difference to rsl_rl inference {diff:.2e}")
    assert diff < 1e-4, diff


if __name__ == "__main__":
    main()
