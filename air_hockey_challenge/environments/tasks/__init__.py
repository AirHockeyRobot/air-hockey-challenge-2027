"""Air Hockey scene and task configuration."""

from air_hockey_challenge.environments.tasks.env_defend import (
    defend_env_cfg as defend_env_cfg,
)
from air_hockey_challenge.environments.tasks.env_hitting import (
    hit_env_cfg as hit_env_cfg,
)
from air_hockey_challenge.environments.tasks.env_hitting_single import (
    hit_single_env_cfg as hit_single_env_cfg,
)
from air_hockey_challenge.environments.tasks.env_prepare import (
    prepare_env_cfg as prepare_env_cfg,
)
from air_hockey_challenge.environments.tasks.env_base import (
    MALLET_PUCK_CONTACT_SENSOR as MALLET_PUCK_CONTACT_SENSOR,
    OPPONENT_MALLET_PUCK_CONTACT_SENSOR as OPPONENT_MALLET_PUCK_CONTACT_SENSOR,
)
from air_hockey_challenge.environments.tasks.env_double import (
    make_double_scene_cfg as make_double_scene_cfg,
    make_double_simulation_cfg as make_double_simulation_cfg,
)
from air_hockey_challenge.environments.tasks.env_single import (
    make_single_scene_cfg as make_single_scene_cfg,
    make_single_simulation_cfg as make_single_simulation_cfg,
)
from air_hockey_challenge.environments.tasks.env_tournament import (
    tournament_env_cfg as tournament_env_cfg,
)
