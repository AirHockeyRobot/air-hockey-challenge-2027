"""Factories and constants for the single- and double-robot models."""

from __future__ import annotations

from pathlib import Path

import mujoco

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
ASSET_ROOT = PACKAGE_ROOT / "environments/data"
SINGLE_MJCF_PATH = ASSET_ROOT / "single.xml"
DOUBLE_MJCF_PATH = ASSET_ROOT / "double.xml"
IIWA_ONLY_MJCF_PATH = ASSET_ROOT / "iiwa_only.xml"

AIR_HOCKEY_ENTITY_NAME = "air_hockey"

# The seven IIWA values are the initial robot position of every task.
# Universal-joint 1 is initialized to the upright-mallet solution. The
# puck uses a deterministic, stationary point inside the reset region.
# In MJLab Entity, joint expressions without body prefix match both robots in double scene.
INITIAL_JOINT_POS: dict[str, float] = {
    "joint_1": 0.0,
    "joint_2": -0.19606735,
    "joint_3": 0.0,
    "joint_4": -1.843639,
    "joint_5": 0.0,
    "joint_6": 0.9704222,
    "joint_7": 0.0,
    "striker_joint_1": 0.5235986,
    "striker_joint_2": 0.0,
    "puck_x": -0.5,
    "puck_y": 0.0,
    "puck_yaw": 0.0,
}


ACTUATED_JOINT_NAMES = (
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
    "joint_7",
    "striker_joint_1",
    "striker_joint_2",
)

DOUBLE_ACTUATED_JOINT_NAMES = ACTUATED_JOINT_NAMES


def get_air_hockey_single_spec() -> mujoco.MjSpec:
    """Load a fresh MjSpec from the bundled single-robot MJCF."""
    return mujoco.MjSpec.from_file(str(SINGLE_MJCF_PATH))


def get_air_hockey_double_spec() -> mujoco.MjSpec:
    """Load a fresh MjSpec from the bundled two-robot MJCF."""
    return mujoco.MjSpec.from_file(str(DOUBLE_MJCF_PATH))


def get_iiwa_controller_model() -> mujoco.MjModel:
    """Compile the 7-DoF robot model used for kinematics and inverse dynamics."""
    return mujoco.MjModel.from_xml_path(str(IIWA_ONLY_MJCF_PATH))


def get_air_hockey_single_entity_cfg() -> EntityCfg:
    """Return the Phase 1 whole-arena EntityCfg."""
    from mjlab.actuator.xml_actuator import XmlActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

    return EntityCfg(
        spec_fn=get_air_hockey_single_spec,
        articulation=EntityArticulationInfoCfg(
            actuators=(
                XmlActuatorCfg(target_names_expr=ACTUATED_JOINT_NAMES),
            ),
        ),
        init_state=EntityCfg.InitialStateCfg(
            joint_pos=INITIAL_JOINT_POS,
            joint_vel={".*": 0.0},
        ),
    )


def get_air_hockey_double_entity_cfg() -> EntityCfg:
    """Return the two-robot whole-arena EntityCfg."""
    from mjlab.actuator.xml_actuator import XmlActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

    return EntityCfg(
        spec_fn=get_air_hockey_double_spec,
        articulation=EntityArticulationInfoCfg(
            actuators=(
                XmlActuatorCfg(target_names_expr=DOUBLE_ACTUATED_JOINT_NAMES),
            ),
        ),
        init_state=EntityCfg.InitialStateCfg(
            joint_pos=INITIAL_JOINT_POS,
            joint_vel={".*": 0.0},
        ),
    )
