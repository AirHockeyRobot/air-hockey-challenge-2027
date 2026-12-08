"""Serve an agent over the tournament socket protocol (``run.py -e tournament_server``).

The environment provides metadata (``env_info``) only; the game is simulated by the evaluation, outside the
container. Request lengths are known from the observation space, so split TCP requests are read completely.
Responses are raw float64 bytes.
"""

import socketserver

import numpy as np
import torch

from air_hockey_challenge.framework.air_hockey_challenge_wrapper import AirHockeyChallengeWrapper


def _receive(connection, length):
    data = bytearray()
    while len(data) < length:
        chunk = connection.recv(length - len(data))
        if not chunk:
            raise ConnectionError("tournament client disconnected during a request")
        data.extend(chunk)
    return bytes(data)


class MyTCPHandler(socketserver.BaseRequestHandler):
    def handle(self):
        agent = self.server.agent_builder(self.server.env_info, **self.server.config)
        action_observation_bytes = self.server.observation_bytes
        # Hand the agent the same writable arrays as a local game: the raw observation in float32
        # and the action observation in the dtype its preprocessors returned.
        observation_dtype = np.float32
        try:
            while operation := self.request.recv(1):
                if operation == b"R":
                    agent.episode_start()
                    self.request.sendall(b"r")
                    continue
                if operation not in (b"A", b"P"):
                    raise ValueError(f"unknown tournament operation: {operation!r}")
                length = self.server.observation_bytes if operation == b"P" else action_observation_bytes
                observation = np.frombuffer(_receive(self.request, length))
                if operation == b"A":
                    result = agent.draw_action(observation.astype(observation_dtype))
                else:
                    result = observation.astype(np.float32)
                    for preprocessor in agent.preprocessors:
                        result = preprocessor(result)
                    observation_dtype = np.asarray(result).dtype
                response = np.asarray(result, dtype=np.float64).tobytes()
                if operation == b"P":
                    action_observation_bytes = len(response)
                self.request.sendall(response)
        finally:
            stop = getattr(agent, "stop", None)
            if stop is not None:
                stop()


class MyTCPServer(socketserver.TCPServer):
    allow_reuse_address = True

    def __init__(self, server_address, RequestHandlerClass, agent_builder,
                 bind_and_activate=True, **config):
        self.agent_builder = agent_builder
        self.config = config
        # env_info carries the agent's interpolation order from agent_config.yml, which the evaluation
        # also reads from the image; the opponent's order (3) is the PPO baseline's. Simulation is never
        # stepped here, so CPU avoids claiming a GPU per agent server.
        self.mdp = AirHockeyChallengeWrapper(
            "tournament", interpolation_order=(config.get("interpolation_order", 3), 3),
            device=config.get("device") or "cpu")
        self._env_closed = False
        try:
            self.env_info = self.mdp.env_info
            self.observation_bytes = int(np.prod(
                self.env_info["rl_info"].observation_space.shape)) * np.dtype(np.float64).itemsize
            super().__init__(server_address, RequestHandlerClass, bind_and_activate)
        except BaseException:
            self._close_env()
            raise

    def _close_env(self):
        if not self._env_closed:
            self._env_closed = True
            self.mdp.close()

    def server_close(self):
        try:
            super().server_close()
        finally:
            self._close_env()


def run_tournament_server(agent_builder, host, port, log_dir, n_episodes=10, n_cores=-1,
                          seed=None, generate_score=None, quiet=True, render=False, **config):
    """Serve ``agent_builder`` on ``host:port``; used by ``run.py -e tournament_server``."""
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
    with MyTCPServer((host, port), MyTCPHandler, agent_builder, **config) as server:
        server.serve_forever()
