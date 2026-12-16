"""Replay a Torch function from a captured CUDA graph.

The controller calls a few small Torch functions on every physics substep. Each launches dozens of
tiny kernels, so the launch overhead dominates. ``CapturedCall`` captures the function once and
replays it: the kernels are the ones a direct call launches, with the same inputs, so the results
are the same bit for bit. CPU tensors, a failed capture or ``AIR_HOCKEY_CUDA_GRAPHS=0`` fall back
to calling the function directly.
"""

from __future__ import annotations

from collections.abc import Callable
import gc
import os
import warnings

import torch


def cuda_graphs_enabled() -> bool:
    return os.environ.get("AIR_HOCKEY_CUDA_GRAPHS", "1") != "0"


class CapturedCall:
    """Call ``function(*tensors) -> tuple[Tensor, ...]`` through a CUDA graph.

    The function must only launch kernels: no host synchronization, no CPU tensors and no
    data-dependent Python branches. Inputs are copied into static buffers before each replay and
    the outputs are returned as copies, so callers may keep or modify them.
    """

    def __init__(self, function: Callable[..., tuple[torch.Tensor, ...]]):
        self.function = function
        self._enabled = cuda_graphs_enabled()
        self._key = None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._inputs: tuple[torch.Tensor, ...] = ()
        self._outputs: tuple[torch.Tensor, ...] = ()

    def __call__(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        outputs = self.replay(*inputs)
        if outputs is None:
            return self.function(*inputs)
        return tuple(output.clone() for output in outputs)

    def replay(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...] | None:
        """Borrow graph outputs until the next replay. None requests eager fallback."""
        if not self._enabled or not inputs[0].is_cuda:
            return None
        key = tuple((value.shape, value.dtype, value.device) for value in inputs)
        if key != self._key and not self._capture(inputs, key):
            return None
        for static, value in zip(self._inputs, inputs):
            if static is not value:
                static.copy_(value)
        self._graph.replay()
        return self._outputs

    def _capture(self, inputs: tuple[torch.Tensor, ...], key) -> bool:
        gc_enabled = gc.isenabled()
        gc.disable()
        try:
            static = tuple(value.clone() for value in inputs)
            stream = torch.cuda.Stream(device=inputs[0].device)
            stream.wait_stream(torch.cuda.current_stream(inputs[0].device))
            with torch.cuda.stream(stream):
                for _ in range(3):  # warm up lazily initialised state outside the capture
                    self.function(*static)
            torch.cuda.current_stream(inputs[0].device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                outputs = self.function(*static)
        except Exception as error:  # noqa: BLE001 - any capture failure falls back to direct calls
            warnings.warn(f"CUDA graph capture of {getattr(self.function, '__name__', self.function)} "
                          f"failed, calling it directly: {error}", RuntimeWarning, stacklevel=3)
            self._enabled = False
            return False
        finally:
            if gc_enabled:
                gc.enable()
        self._graph, self._inputs, self._outputs, self._key = graph, static, tuple(outputs), key
        return True
