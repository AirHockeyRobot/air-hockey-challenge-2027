# Independent game/episode random streams for scalar agents, including construction and idempotent cleanup.

"""Per-game random streams for scalar agents evaluated in one process."""

from contextlib import contextmanager
import random

import numpy as np
import torch


class GameRandomStream:
    """Scope the global RNG calls of an agent to one game's seed, preserving the caller's state."""

    def __init__(self, seed, device="cpu"):
        self.device = torch.device(device)
        previous = self._capture()
        try:
            random.seed(seed)
            np.random.seed(seed % (2**32))
            torch.random.default_generator.manual_seed(seed)
            if self.device.type == "cuda":
                with torch.cuda.device(self.device):
                    torch.cuda.manual_seed(seed)
            self.state = self._capture()
        finally:
            self._restore(previous)

    def _capture(self):
        state = (random.getstate(), np.random.get_state(), torch.random.get_rng_state())
        cuda = torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None
        return state, cuda

    def _restore(self, state):
        (python, numpy, cpu), cuda = state
        random.setstate(python)
        np.random.set_state(numpy)
        torch.random.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state(cuda, self.device)

    @contextmanager
    def activate(self):
        previous = self._capture()
        self._restore(self.state)
        try:
            yield
        finally:
            self.state = self._capture()
            self._restore(previous)


class ScopedAgent:
    """Expose the underlying agent with a Core-managed RNG context outside timing."""

    def __init__(self, agent, stream):
        self.agent = agent
        self.rng_context = stream.activate
        self._stopped = False

    def stop(self):
        if self._stopped:
            return
        self._stopped = True
        stop = getattr(self.agent, 'stop', None)
        if stop is not None:
            stop()

    def __getattr__(self, name):
        return getattr(self.agent, name)


def build_game_agents(first_builder, second_builder, env_info, games, seed, device):
    """Build both opponents under seed+i; scalar lanes retain independent streams.

    Native batched agents remain one instance and own the randomness within their
    batch. Their global RNG is seeded, but per-lane policy streams are their API's
    responsibility.
    """
    first, second = [], []
    try:
        for lane in range(games):
            stream = GameRandomStream(seed + lane, device)
            with stream.activate():
                for agents, builder in ((first, first_builder), (second, second_builder)):
                    if not agents or not getattr(agents[0], "batched", False):
                        agents.append(ScopedAgent(builder(env_info), stream))
        return (first[0] if getattr(first[0], "batched", False) else first,
                second[0] if getattr(second[0], "batched", False) else second)
    except BaseException as error:
        cleanup_errors = []
        for agent in first + second:
            stop = getattr(agent, "stop", None)
            if stop is not None:
                try:
                    with agent.rng_context():
                        stop()
                except BaseException as cleanup_error:
                    cleanup_errors.append(cleanup_error)
        if cleanup_errors:
            raise BaseExceptionGroup("agent construction and cleanup failed", [error, *cleanup_errors]) from error
        raise
