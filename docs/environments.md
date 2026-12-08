# Environments

## General Concept

`AirHockeyChallengeWrapper` is a wrapper of a single MJLab environment (`base_env`): `reset()` returns one observation and `step(action)` returns `(observation, reward, absorbing, info)`. The evaluation itself runs many environments in one batch, see [Challenge Framework](framework.md) and [MJLab](mjlab.md).

We try to make the simulated environment close to the real-world setup. The robot is controlled by a tracking controller, a feedforward-PD controller, which sends the torque command $\tau_{cmd}$ to the robot:

$$\tau_{cmd} = M(q)\ddot{q}_{d} + c(q, \dot{q}) + g(q) + K_p (q_{d} - q) + K_d (\dot{q}_{d} - \dot{q})$$

A trajectory interpolator, a cubic polynomial by default, is used to interpolate the trajectory points between two consecutive commands. To avoid the interpolator generating irrational set points, i.e., the command exceeds the position or velocity limits, we also modify the set point $q_d, \dot{q}_d$ by a joint safety limiter, following [Joint Safety Limits](http://wiki.ros.org/pr2_controller_manager/safety_limits). The torque is finally clipped to the actuator limits.

![Control paradigm](assets/control_paradigm.png)

## Specification of the Environment

Here we list all important specifications about the environment:

| | |
|---|---|
| **Simulation Frequency** | 1000 Hz |
| **Control Frequency** | 50 Hz |
| **Observation** | Puck's X-Y position, yaw angle: $[x, y, \theta]$ |
| | Puck's velocity: $[\dot{x}, \dot{y}, \dot{\theta}]$ |
| | Joint position / velocity: $[q, \dot{q}]$ |
| | Opponent's mallet position (if applicable): $[x_o, y_o, z_o]$ |
| **Control Command** | Desired joint position / velocity |
| **Available Environments** | **Qualifying**: `hit`, `defend`, `prepare`, `tournament` |

The observation contains `puck_pos (3)`, `puck_vel (3)`, `joint_pos (7)`, `joint_vel (7)` and, in `hit` and `tournament`, the opponent's mallet position `(3)`: 20 values in the single-robot environments and 23 in the two-robot ones. Use the index arrays of [`env_info`](#env_info) instead of hard-coding the layout.

### Air Hockey Table

The dimensions of the table, puck and mallet are specified in the following figure.

![Air hockey table](assets/air_hockey_table.png)

The origin of the table frame is the center of the table surface, and $x$ points towards the opponent's goal.

### KUKA iiwa14 LBR Robot

For the KUKA robot, we add a universal joint on the end-effector to increase the robot's flexibility. The universal joint is a passive joint that adapts its joint position based on contacts. In the simulation, we compute the joint's angle to keep the mallet vertical. The position of the universal joint is not observed.

We define the end-effector as the tip of the extension rod before the universal joint. The end-effector's position can be fully determined by the robot's joint position and forward kinematics. The desired end-effector height is 0.1645 m above the base frame. The base positions of the robots are depicted in the figure.

![KUKA environment](assets/kuka_env.png)

The positions in the observation (the puck and the opponent's mallet) are expressed in the robot's own base frame: the table frame shifted by 1.51 m along $x$ and 0.1 m along $z$, so the puck's $x$ is its distance from the base. The base frame of the second robot is additionally rotated by 180° about $z$. The initial positions on the [Qualifying](qualifying.md) page are given in the same base frame.

## Environment Construction

You can construct the environment by

```python
import numpy as np
from air_hockey_challenge.framework import AirHockeyChallengeWrapper

# Available Environments [hit, defend, prepare, tournament, hit_single]
env = AirHockeyChallengeWrapper("hit")

print(dict(env.env_info))

obs = env.reset()
action = np.vstack([obs[env.env_info["joint_pos_ids"]], np.zeros(7)])  # hold the current position, see the Action Interface
obs, reward, absorbing, info = env.step(action)
env.close()
```

For many environments at once use `make_challenge_env`, see [MJLab](mjlab.md).

In the `tournament` environment, the score, the faults and the serving side persist across the points of a game.

<a id="env_info"></a>

## env_info

The environment's information is specified in a nested dictionary `env_info`. `env_info` is passed to the `AgentBase` constructor. Here we provide a quick reference table for convenience.

```python
env_info = {
    "env_name": str,                        # Name of the environment
    "n_agents": int,                        # Number of agents, [1, 2]
    "dt": 0.02,                             # Delta time between two control signals
    "puck_pos_ids": ndarray(int),           # Observation's indices of the puck's position
    "puck_vel_ids": ndarray(int),           # Observation's indices of the puck's velocity
    "joint_pos_ids": ndarray(int),          # Observation's indices of the robot joint position
    "joint_vel_ids": ndarray(int),          # Observation's indices of the robot joint velocity
    "opponent_ee_ids": ndarray(int),        # Observation's indices of the opponent's ee position (if applicable)

    "rl_info": {"horizon": int,             # 500; 45000 for the tournament
                "gamma": 0.99, ...},        # Information for RL algorithms

    "table": {
        "length": 1.948,
        "width": 1.038,
        "goal_width": 0.25,
    },

    "puck": {
        "radius": 0.03165,
    },

    "mallet": {
        "radius": 0.04815,
    },

    # Specifications of the robot
    "robot": {
        "n_joints": 7,                      # Number of robot's joints
        "base_frame": list(ndarray(4, 4)),  # The transformation matrices of the base frames
        "ee_desired_height": 0.1645,        # The height of the end-effector w.r.t. the base frame
        "universal_height": 0.0645,         # The height of the universal joint
        "joint_pos_limit": ndarray(2, 7),   # The lower and upper limits of joint position
        "joint_vel_limit": ndarray(2, 7),   # The lower and upper limits of joint velocity
        "joint_acc_limit": ndarray(2, 7),   # The lower and upper limits of joint acceleration
        "control_frequency": 50,
        "robot_model": mujoco.MjModel,      # The MjModel of the robot-only model, for kinematics computation
        "robot_data": mujoco.MjData,        # The MjData of the robot-only model, for kinematics computation
    },

    "constraints": ConstraintSet,           # An object for the constraints computation
    "interpolation_orders": tuple,          # Interpolation order of each agent
    "action_shape": list,                   # Shape of the action of each agent
}
```

`rl_info` also contains `observation_space`, `action_space` and `dt`; its entries can be read as keys or as attributes.
