"""Clients of agents served by ``run.py -e tournament_server`` (one per container).

The socket protocol: R resets an episode, P applies the agent's preprocessors and A requests an action.
Arrays on the wire are float64; each response must fit one recv(1024). Actions are decoded as rows of seven
joint values; the Core selects the rows the controller uses. Action timings include the socket round trip.
"""

from __future__ import annotations

from functools import wraps
import socket
import time
from typing import Callable, ParamSpec, TypeVar

import numpy as np

P = ParamSpec("P")
R = TypeVar("R")


def timeit(function: Callable[P, R]) -> Callable[P, tuple[float, R]]:
    """Return a decorator that reports elapsed wall-clock seconds with a result."""

    @wraps(function)
    def timed(*args: P.args, **kwargs: P.kwargs) -> tuple[float, R]:
        start = time.perf_counter()
        result = function(*args, **kwargs)
        return time.perf_counter() - start, result

    return timed


class _RemoteAgentWrapper:
    """Shared transport and ownership of the connections."""

    def __init__(self, connect_timeout=0) -> None:
        self._sockets: list[socket.socket] = []
        self._closed = False
        self._connect_timeout = connect_timeout
        self._initial_resets: set[socket.socket] = set()

    def _connect(self, ip: str, port: int) -> socket.socket:
        deadline = time.monotonic() + self._connect_timeout
        try:
            while True:
                connection = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self._sockets.append(connection)
                try:
                    if self._connect_timeout > 0:
                        connection.settimeout(max(0.01, min(1.0, deadline - time.monotonic())))
                    connection.connect((ip, port))
                    if self._connect_timeout > 0:
                        # Docker's port proxy can accept before the agent is
                        # listening. Confirm readiness with the first episode
                        # reset, then reuse its acknowledgement below.
                        connection.settimeout(max(0.01, deadline - time.monotonic()))
                        connection.sendall(b"R")
                        if connection.recv(1) != b"r":
                            raise ConnectionError("remote tournament agent is not ready")
                        self._initial_resets.add(connection)
                        connection.settimeout(None)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise
                    connection.close()
                    self._sockets.pop()
                    time.sleep(min(0.05, max(0, deadline - time.monotonic())))
        except BaseException:
            try:
                self.close()
            except Exception:
                pass  # Keep the connection error as the primary failure.
            raise
        return connection

    def _get_from_socket(self, connection, operation, obs=None):
        if self._closed:
            raise RuntimeError("remote tournament agent wrapper is closed")
        data = bytearray(operation, "utf-8")
        if obs is not None:
            data.extend(np.asarray(obs, dtype=np.float64).tobytes())
        connection.sendall(data)
        response = connection.recv(1024)
        if not response:
            raise ConnectionError("remote tournament agent disconnected")
        return response

    def _reset_remote(self, connection) -> None:
        if connection in self._initial_resets:
            self._initial_resets.remove(connection)
            return
        if self._get_from_socket(connection, "R") != b"r":
            raise RuntimeError("invalid reset acknowledgement from remote tournament agent")

    def close(self) -> None:
        """Close the sockets once; the first error is raised after all were attempted."""
        if self._closed:
            return
        self._closed = True
        errors = []
        for connection in self._sockets:
            try:
                connection.close()
            except Exception as error:
                errors.append(error)
        if errors:
            raise errors[0]

    def stop(self) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class RemoteTournamentAgentWrapper(_RemoteAgentWrapper):
    """Connect two remote agents."""

    def __init__(self, ip_1, port_1, ip_2, port_2, *, connect_timeout=0):
        super().__init__(connect_timeout)
        self.socket_1 = self._connect(ip_1, port_1)
        self.socket_2 = self._connect(ip_2, port_2)

    def episode_start_1(self) -> None:
        self._reset_remote(self.socket_1)

    def episode_start_2(self) -> None:
        self._reset_remote(self.socket_2)

    @timeit
    def get_action_1(self, obs_1):
        return np.frombuffer(self._get_from_socket(self.socket_1, "A", obs_1)).reshape(-1, 7)

    @timeit
    def get_action_2(self, obs_2):
        return np.frombuffer(self._get_from_socket(self.socket_2, "A", obs_2)).reshape(-1, 7)

    def preprocessor_1(self, obs_1):
        return np.frombuffer(self._get_from_socket(self.socket_1, "P", obs_1))

    def preprocessor_2(self, obs_2):
        return np.frombuffer(self._get_from_socket(self.socket_2, "P", obs_2))


class RemoteVsLocalTournamentAgentWrapper(_RemoteAgentWrapper):
    """Connect a remote Home agent and a local Away agent."""

    def __init__(self, ip_1, port_1, agent_2, *, connect_timeout=0):
        self.agent_2 = agent_2
        super().__init__(connect_timeout)
        self.socket_1 = self._connect(ip_1, port_1)

    def episode_start_1(self) -> None:
        self._reset_remote(self.socket_1)

    def episode_start_2(self) -> None:
        self.agent_2.episode_start()

    @timeit
    def get_action_1(self, obs_1):
        return np.frombuffer(self._get_from_socket(self.socket_1, "A", obs_1)).reshape(-1, 7)

    @timeit
    def get_action_2(self, obs_2):
        return self.agent_2.draw_action(obs_2)

    def preprocessor_1(self, obs_1):
        return np.frombuffer(self._get_from_socket(self.socket_1, "P", obs_1))

    def preprocessor_2(self, obs_2):
        for preprocessor in self.agent_2.preprocessors:
            obs_2 = preprocessor(obs_2)
        return obs_2


class _TournamentAgentSide:
    """Expose one wrapper side to the batched Core without retiming it."""

    def __init__(self, wrapper, side):
        self.wrapper, self.side = wrapper, side
        self._stopped = False

    def draw_action_timed(self, observation):
        return getattr(self.wrapper, f"get_action_{self.side}")(observation)

    def draw_action(self, observation):
        return self.draw_action_timed(observation)[1]

    def episode_start(self):
        getattr(self.wrapper, f"episode_start_{self.side}")()

    @property
    def preprocessors(self):
        return [getattr(self.wrapper, f"preprocessor_{self.side}")]

    def stop(self):
        if self._stopped:
            return
        self._stopped = True
        try:
            if self.side == 2 and isinstance(self.wrapper, RemoteVsLocalTournamentAgentWrapper):
                stop = getattr(self.wrapper.agent_2, "stop", None)
                if stop is not None:
                    stop()
        finally:
            self.wrapper.close()


__all__ = ["RemoteTournamentAgentWrapper", "RemoteVsLocalTournamentAgentWrapper", "timeit"]
