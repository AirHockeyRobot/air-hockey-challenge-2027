# Loads the MJLab plugin registry before the task modules are imported.

"""Air Hockey environment backends and task modules."""

# Initialize MJLab plugins before partially importing an action/task module.
import mjlab as _mjlab  # noqa: F401
