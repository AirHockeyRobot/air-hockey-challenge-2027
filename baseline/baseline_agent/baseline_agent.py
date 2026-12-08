# Classic planning baseline (trajectory planning and optimization) of the 2025 edition.

from air_hockey_challenge.framework.agent_base import (
    AgentBase, _component_state, _restore_components, _tracker_components,
)
from baseline.baseline_agent.tactics import *


def build_agent(env_info, **kwargs):
    """
    Function where an Agent that controls the environments should be returned.
    The Agent should inherit from AgentBase.

    :param env_info: The environment information
    :return: Either Agent ot Policy
    """
    if "hit" in env_info["env_name"]:
        return BaselineAgent(env_info, **kwargs, agent_id=1)
    if "defend" in env_info["env_name"]:
        return BaselineAgent(env_info, **kwargs, agent_id=1, only_tactic="defend")
    if "prepare" in env_info["env_name"]:
        return BaselineAgent(env_info, **kwargs, agent_id=1, only_tactic="prepare")

    return BaselineAgent(env_info, **kwargs)


class BaselineAgent(AgentBase):
    def __init__(self, env_info, agent_id=1, only_tactic=None, **kwargs):
        super(BaselineAgent, self).__init__(env_info, agent_id, **kwargs)

        if self.env_info['robot']['n_joints'] == 3:
            joint_anchor_pos = np.array([-1.15570723, 1.30024401, 1.44280414])
            x_init = np.array([0.65, 0., 0.1])
            x_home = np.array([0.65, 0., 0.1])
            max_hit_velocity = 1.0
        else:
            joint_anchor_pos = np.array([0., -0.1961, 0., -1.8436, 0., 0.9704, 0.])
            x_init = np.array([0.65, 0., self.env_info['robot']['ee_desired_height'] + 0.2])
            x_home = np.array([0.65, 0., self.env_info['robot']['ee_desired_height']])
            max_hit_velocity = 1.2

        self.agent_params = {'switch_tactics_min_steps': 15,
                             'max_prediction_time': 1.0,
                             'max_plan_steps': 5,
                             'static_vel_threshold': 0.4,
                             'transversal_vel_threshold': 0.1,
                             'joint_anchor_pos': joint_anchor_pos,
                             'default_linear_vel': 0.6,
                             'x_init': x_init,
                             'x_home': x_home,
                             'hit_range': [0.8, 1.3],
                             'max_hit_velocity': max_hit_velocity,
                             'defend_range': [0.8, 1.0],
                             'defend_width': 0.45,
                             'prepare_range': [0.8, 1.3]}

        self.state = SystemState(self.env_info, agent_id, self.agent_params)
        self.traj_generator = TrajectoryGenerator(self.env_info, self.agent_params, self.state)

        self.tactics_processor = [Init(self.env_info, self.agent_params, self.state, self.traj_generator),
                                  Ready(self.env_info, self.agent_params, self.state, self.traj_generator,
                                        only_tactic=only_tactic),
                                  Prepare(self.env_info, self.agent_params, self.state, self.traj_generator),
                                  Defend(self.env_info, self.agent_params, self.state, self.traj_generator),
                                  Repel(self.env_info, self.agent_params, self.state, self.traj_generator),
                                  Smash(self.env_info, self.agent_params, self.state, self.traj_generator)]

    def reset(self):
        self.state.reset()

    def _state_components(self):
        generator = self.traj_generator
        nodes = {
            'agent': (self, {'state', 'traj_generator', 'tactics_processor'}),
            'state': (self.state, {'agent_params', 'puck_tracker'}),
            'generator': (generator, {'agent_params', 'state', 'bezier_planner', 'cubic_linear_planner', 'optimizer'}),
            'bezier': (generator.bezier_planner, set()),
            'cubic': (generator.cubic_linear_planner, set()),
            'optimizer': (generator.optimizer, set()),
            **_tracker_components(self.state.puck_tracker),
        }
        nodes.update({f'tactic_{i}': (item, {'agent_params', 'state', 'generator'})
                      for i, item in enumerate(self.tactics_processor)})
        return nodes

    def state_dict(self):
        return _component_state(self._state_components())

    def load_state_dict(self, state):
        _restore_components(state, self._state_components())

    def draw_action(self, obs):
        self.state.update_observation(self.get_joint_pos(obs), self.get_joint_vel(obs), self.get_puck_pos(obs))

        while True:
            self.tactics_processor[self.state.tactic_current.value].update_tactic()
            activeTactic = self.tactics_processor[self.state.tactic_current.value]

            if activeTactic.ready():
                activeTactic.apply()
            if len(self.state.trajectory_buffer) > 0:
                break
            else:
                pass

        self.state.q_cmd, self.state.dq_cmd = self.state.trajectory_buffer[0]
        self.state.trajectory_buffer = self.state.trajectory_buffer[1:]

        self.state.x_cmd, self.state.v_cmd = self.state.update_ee_pos_vel(self.state.q_cmd, self.state.dq_cmd)
        return np.vstack([self.state.q_cmd, self.state.dq_cmd])
