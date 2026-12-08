# Exports the Classic agent; the numerical modules are imported on demand.

"""CPU Classic agent; numerical components and solvers are imported on demand."""
from importlib import import_module
_EXPORTS = {
    'PuckTracker': '.kalman_filter', 'BezierPlanner': '.bezier_planner_new',
    'CubicLinearPlanner': '.cubic_linear_planner', 'SystemState': '.system_state',
    'TACTICS': '.system_state', 'TrajectoryOptimizer': '.optimizer',
    'TrajectoryGenerator': '.trajectory_generator', 'BaselineAgent': '.baseline_agent',
    'build_agent': '.baseline_agent',
}
__all__ = list(_EXPORTS)
def __getattr__(name):
    if name not in _EXPORTS: raise AttributeError(name)
    return getattr(import_module(_EXPORTS[name], __name__), name)
