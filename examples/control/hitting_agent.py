# Example agent of the 2025 edition: trajectory planning on the CPU in a worker thread, with checkpoints.

import threading

import numpy as np
from scipy.interpolate import CubicSpline

from air_hockey_challenge.framework.agent_base import _PlanningAgent, _agent_locked
from air_hockey_challenge.utils import world_to_robot
from baseline.baseline_agent import BezierPlanner, TrajectoryOptimizer, PuckTracker


def build_agent(env_info, **kwargs):
    """
    Function where an Agent that controls the environments should be returned.
    The Agent should inherit from AgentBase.

    Args:
        env_info (dict): The environment information
        kwargs (any): Additionally setting from agent_config.yml
    Returns:
         (AgentBase) An instance of the Agent
    """
    return HittingAgent(env_info, **kwargs)


class HittingAgent(_PlanningAgent):
    def __init__(self, env_info, agent_id=1, **kwargs):
        super(HittingAgent, self).__init__(env_info, agent_id, **kwargs)
        self.last_cmd = None
        self.joint_trajectory = None
        self.restart = True
        self.optimization_failed = False
        self._obs = None
        self.plan_new_trajectory = True
        self.x_cmd = None
        self.v_cmd = None
        self.replan_time = 0
        self.hit_finished = False
        self.x_init = None
        self.predicted_time = 0.75
        self.hit_vel = 1.0
        self.replan_hit = False

        self.dt = 1 / self.env_info['robot']['control_frequency']
        self.ee_height = self.env_info['robot']["ee_desired_height"]

        self.bound_points = np.array([[-(self.env_info['table']['length'] / 2 - 0.05),
                                       -(self.env_info['table']['width'] / 2 - 0.05)],
                                      [-(self.env_info['table']['length'] / 2 - 0.05),
                                       (self.env_info['table']['width'] / 2 - 0.05)],
                                      [-0.2, (self.env_info['table']['width'] / 2 - 0.05)],
                                      [-0.2, -(self.env_info['table']['width'] / 2 - 0.05)]])
        self.bound_points = self.bound_points + np.tile([1.51, 0.], (4, 1))
        self.boundary_idx = np.array([[0, 1], [1, 2], [0, 3]])

        table_bounds = np.array([[self.bound_points[0], self.bound_points[1]],
                                 [self.bound_points[1], self.bound_points[2]],
                                 [self.bound_points[2], self.bound_points[3]],
                                 [self.bound_points[3], self.bound_points[0]]])
        self.bezier_planner = BezierPlanner(table_bounds, self.dt)
        self.optimizer = TrajectoryOptimizer(self.env_info)

        self.puck_tracker = PuckTracker(self.env_info, agent_id)

        if self.env_info['robot']['n_joints'] == 3:
            self.joint_anchor_pos = np.array([-1.15570723, 1.30024401, 1.44280414])
        else:
            self.joint_anchor_pos = np.array([6.28479822e-11, 7.13520517e-01, -2.96302903e-11, -5.02477487e-01,
                                              -7.67250279e-11, 1.92566224e+00, -2.34645597e-11])

        goal_pos = np.array([0.98, 0.0, 0.0])
        goal_pos_robot = world_to_robot(self.env_info["robot"]["base_frame"][0], goal_pos)
        self.goal_pos_2d = goal_pos_robot[0][:2]

        self.agent_params = {
            'hit_range': [0.8, 1.3],
            'max_plan_steps': 10,
        }

        self.plan_thread = None

    def reset(self):
        self.stop()
        self._planning_stop.clear()
        self.restart = True

        self.last_cmd = None
        self.joint_trajectory = []
        self.optimization_failed = False
        self._obs = None
        self.plan_new_trajectory = True
        self.x_cmd = None
        self.v_cmd = None
        self.x_init = None
        self.hit_finished = False
        self.predicted_time = 0.75
        self.hit_vel = 1.0
        self.replan_hit = False
        self.plan_thread = threading.Thread(target=self._plan_trajectory_thread, daemon=True)

    @_agent_locked
    def draw_action(self, obs):
        if self.restart:
            self.restart = False
            puck_pos = self.get_puck_pos(obs)

            self.x_cmd = self.get_ee_pose(obs)[0][:2]
            self.v_cmd = np.zeros(2)
            self.q_cmd = self.get_joint_pos(obs)
            self.dq_cmd = self.get_joint_vel(obs)
            self.x_init = self.x_cmd.copy()
            self.q_init = self.q_cmd.copy()

            self.puck_tracker.reset(puck_pos)
            self.last_cmd = np.vstack([self.q_cmd, self.dq_cmd])

            self.q_anchor_pos = self.q_cmd.copy()
            self.joint_trajectory = np.array([[self.q_cmd, self.dq_cmd]])

            self.plan_thread.start()

        self.puck_tracker.step(self.get_puck_pos(obs))
        self._obs = obs.copy()

        if len(self.joint_trajectory) > 0:
            joint_pos_des, joint_vel_des = self.joint_trajectory[0]
            self.joint_trajectory = self.joint_trajectory[1:]
            self.last_cmd[1] = joint_vel_des
            self.last_cmd[0] = joint_pos_des
        else:
            self.last_cmd[1] = np.zeros(self.env_info['robot']['n_joints'])
        return self.last_cmd

    def _plan_trajectory_thread(self):
        while not self._planning_stop.wait(0.01):
            with self._planning_lock:
                if self._planning_stop.is_set() or self.restart:
                    return
                if self._obs is None:
                    continue
                if self._plan_iteration():
                    return

    def _plan_iteration(self):
        opt_trial = 0
        for _ in range(5):
            if len(self.joint_trajectory) < self.agent_params['max_plan_steps']:
                predicted_state, P, t_predict = self.puck_tracker.get_prediction(self.predicted_time,
                                                                                 defend_line=0.8)
                if self.should_hit(predicted_state) and not self.hit_finished:
                    if self.replan_hit:
                        self.plan_new_trajectory = True
                        self.predicted_time = 0.75
                        self.replan_hit = False
                    ee_traj, q_anchor = self.plan_hit_trajectory(predicted_state, self.hit_vel, self.predicted_time)
                else:
                    self.plan_new_trajectory = True
                    if self.predicted_time <= 1e-3:
                        self.predicted_time = 0.5
                    ee_traj, q_anchor = self.plan_stop_trajectory(self.predicted_time)

                success, joint_pos_traj = self.optimizer.optimize_trajectory(ee_traj, self.q_cmd, self.dq_cmd,
                                                                             q_anchor)
                if not success:
                    self.hit_vel *= 0.8
                    self.hit_finished = False
                    self.predicted_time += 0.1
                    self.replan_time = 0.
                    opt_trial += 1
                    continue
                elif len(joint_pos_traj) > 0:
                    if joint_pos_traj.shape[0] > 2 * self.agent_params['max_plan_steps'] and not self.hit_finished:
                        traj_len = self.agent_params['max_plan_steps']
                    else:
                        traj_len = joint_pos_traj.shape[0]

                    joint_pos_traj = joint_pos_traj[:traj_len]
                    self.predicted_time = self.bezier_planner.t_final - joint_pos_traj.shape[0] * self.dt
                    self.joint_trajectory = np.vstack([self.joint_trajectory,
                                                       self.cubic_spline_interpolation(joint_pos_traj)])
                    self.x_cmd = ee_traj[traj_len - 1][:3].copy()
                    self.v_cmd = ee_traj[traj_len - 1][3:6].copy()
                    self.q_cmd = self.joint_trajectory[-1][0].copy()
                    self.dq_cmd = self.joint_trajectory[-1][1].copy()

                    self.plan_new_trajectory = False
                    self.replan_time = self.agent_params['max_plan_steps'] * self.dt

        if opt_trial >= 5:
            self.hit_finished = True
            return True

    def should_hit(self, state):
        if self.agent_params['hit_range'][0] < state[0] < self.agent_params['hit_range'][1] and np.abs(state[1]) < \
                self.env_info['table']['width'] / 2 - self.env_info['puck']['radius'] - \
                2 * self.env_info['mallet']['radius']:
            return True
        else:
            return False

    def plan_hit_trajectory(self, predicted_state, hit_vel, t_predict):
        puck_pos = predicted_state[:2]

        hit_dir_2d = self.goal_pos_2d - puck_pos[:2]
        hit_dir_2d = hit_dir_2d / np.linalg.norm(hit_dir_2d)

        hit_pos_2d = puck_pos[:2] - hit_dir_2d * (self.env_info['puck']['radius'] + self.env_info['mallet']['radius'])
        hit_vel_2d = hit_dir_2d * hit_vel

        if self.plan_new_trajectory:
            self.q_anchor_pos = self.solve_anchor_pos_ik_null(hit_pos_2d, hit_dir_2d, self.q_init, solve_max_time=5e-3)
            self.bezier_planner.compute_control_point(self.x_cmd[:2], self.v_cmd[:2], hit_pos_2d,
                                                      hit_vel_2d, t_predict)
            cart_traj = self.generate_bezier_trajectory(self.agent_params['max_plan_steps'])
        else:
            if self.bezier_planner.t_final > self.replan_time:
                self.q_anchor_pos = self.solve_anchor_pos_ik_null(hit_pos_2d, hit_dir_2d, self.q_init,
                                                                  solve_max_time=0.1)
                self.bezier_planner.update_bezier_curve(self.replan_time, hit_pos_2d, hit_vel_2d, t_predict)
            cart_traj = self.generate_bezier_trajectory()

        if self.bezier_planner.t_final <= 2 * self.agent_params['max_plan_steps'] * self.dt:
            self.hit_finished = True
        return cart_traj, self.q_anchor_pos

    def plan_stop_trajectory(self, t_predict):
        if np.linalg.norm(self.v_cmd) > 1e-2:
            x_stop = (self.x_cmd[:2] + self.v_cmd[:2] / 5)
            self.hit_finished = True
        elif np.linalg.norm(self.x_cmd[:2] - self.x_init) > 1e-3:
            x_stop = self.x_init.copy()
            t_predict = 1.5
            self.hit_finished = True
        else:
            x_stop = self.x_init.copy()
            self.hit_finished = False
            self.replan_hit = True

        x_stop = np.clip(x_stop, self.bound_points[0] + 0.05, self.bound_points[2] - 0.05)
        self.bezier_planner.compute_control_point(self.x_cmd[:2], self.v_cmd[:2], x_stop,
                                                  np.zeros_like(self.x_init), t_predict)
        cart_traj = self.generate_bezier_trajectory()
        return cart_traj, self.q_init

    def generate_bezier_trajectory(self, max_steps=-1):
        if max_steps > 0:
            t_plan = np.minimum(self.bezier_planner.t_final, max_steps * self.dt)
        else:
            t_plan = self.bezier_planner.t_final
        res = np.array([self.bezier_planner.get_point(t_i) for t_i in np.arange(self.dt, t_plan + 1e-6, self.dt)])
        p = res[:, 0]
        dp = res[:, 1]
        ddp = res[:, 2]

        p = np.hstack([p, np.ones((p.shape[0], 1)) * self.env_info['robot']["ee_desired_height"]])
        dp = np.hstack([dp, np.zeros((p.shape[0], 1))])
        ddp = np.hstack([ddp, np.zeros((p.shape[0], 1))])
        return np.hstack([p, dp, ddp])

    def cubic_spline_interpolation(self, joint_pos_traj):
        joint_pos_traj = np.array(joint_pos_traj)
        t = np.linspace(1, joint_pos_traj.shape[0], joint_pos_traj.shape[0]) * 0.02

        f = CubicSpline(t, joint_pos_traj, axis=0)
        df = f.derivative(1)
        return np.stack([f(t), df(t)]).swapaxes(0, 1)

    def solve_anchor_pos_ik_null(self, hit_pos_2d, hit_dir_2d, q_0, solve_max_time):
        hit_pos = np.concatenate([hit_pos_2d, [self.env_info['robot']["ee_desired_height"]]])
        hit_dir = np.concatenate([hit_dir_2d, [0]])
        success, q_star = self.optimizer.solve_hit_config_ik_null(hit_pos, hit_dir, q_0, max_time=solve_max_time)
        return q_star

    def stop(self):
        self.restart = True
