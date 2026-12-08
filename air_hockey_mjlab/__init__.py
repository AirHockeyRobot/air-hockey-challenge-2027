# The mjlab plugin entry point ('mjlab.tasks' in pyproject.toml): importing it registers the tasks.

"""MJLab task plugin for the flat air_hockey_challenge package."""
__version__ = "0.2.0"
from air_hockey_challenge.environments.mjlab import registry as _registry  # noqa: F401
