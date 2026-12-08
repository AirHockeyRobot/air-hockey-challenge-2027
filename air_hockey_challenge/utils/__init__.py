# Lazy exports of the kinematics and transformation helpers (avoids a controller <-> kinematics import cycle).

"""Shared kinematics, transforms, replay, and controller plugins.

Exports load on demand so importing a controller plugin cannot create a
controller-to-kinematics import cycle.
"""

from importlib import import_module

_EXPORTS = {
    "IKResult": ".kinematics",
    "forward_kinematics": ".kinematics",
    "inverse_kinematics": ".kinematics",
    "jacobian": ".kinematics",
    "rotation_matrix_jacobian": ".kinematics",
    "base_frame": ".transformations",
    "robot_to_world": ".transformations",
    "world_to_robot": ".transformations",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_EXPORTS[name], __name__), name)
