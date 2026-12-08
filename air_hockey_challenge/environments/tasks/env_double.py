"""Two-robot Air Hockey scene and simulation configuration."""

from __future__ import annotations

from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch
from air_hockey_challenge.environments.mjlab.puck_contact import PuckContactSensorCfg
from mjlab.sim import SimulationCfg
from air_hockey_challenge.environments.mjlab.ee_pose_sensor import EE_POSE_SENSOR, EndEffectorPoseSensorCfg

from air_hockey_challenge.environments.mjlab import (
    AIR_HOCKEY_ENTITY_NAME,
    get_air_hockey_double_entity_cfg,
)
from air_hockey_challenge.environments.mjlab.collision_exclusions import (
    remap_floor_mallet_exclusions,
)
from air_hockey_challenge.environments.tasks.env_base import (
    MALLET_PUCK_CONTACT_SENSOR,
    OPPONENT_MALLET_PUCK_CONTACT_SENSOR,
    POLICY_DECIMATION,
    _make_simulation_cfg,
)

def make_double_scene_cfg(num_envs: int = 1, *, with_contact_sensor: bool = False) -> SceneCfg:
    """Create the two-robot arena scene with optional dual contact sensors."""
    if num_envs < 1:
        raise ValueError("num_envs must be positive")
    sensors = (EndEffectorPoseSensorCfg(name=EE_POSE_SENSOR),)
    if with_contact_sensor:
        sensors += (
            PuckContactSensorCfg(
                name=MALLET_PUCK_CONTACT_SENSOR,
                primary=ContactMatch(
                    mode="geom", pattern="air_hockey/iiwa_1/ee"
                ),
                secondary=ContactMatch(
                    mode="geom", pattern="air_hockey/puck"
                ),
                fields=("found", "force", "dist"),
                reduce="mindist",
                history_length=POLICY_DECIMATION,
            ),
            PuckContactSensorCfg(
                name=OPPONENT_MALLET_PUCK_CONTACT_SENSOR,
                primary=ContactMatch(
                    mode="geom", pattern="air_hockey/iiwa_2/ee"
                ),
                secondary=ContactMatch(
                    mode="geom", pattern="air_hockey/puck"
                ),
                fields=("found", "force", "dist"),
                reduce="mindist",
                history_length=POLICY_DECIMATION,
            ),
        )
    return SceneCfg(
        num_envs=num_envs,
        env_spacing=4.0,
        entities={AIR_HOCKEY_ENTITY_NAME: get_air_hockey_double_entity_cfg()},
        sensors=sensors,
        spec_fn=remap_floor_mallet_exclusions,
    )

def make_double_simulation_cfg() -> SimulationCfg:
    """Simulation config for the two-robot arena."""
    return _make_simulation_cfg()
