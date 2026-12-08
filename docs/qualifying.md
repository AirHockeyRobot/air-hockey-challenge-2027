# Qualifying

In this stage, you will train an agent using simulation environments with a 7-DoF KUKA iiwa robot. A baseline agent will be provided to help you get started. Along with an environment to play the whole game, we provide three different environments to train your agent. The environments are designed to simulate different scenarios that a robot might encounter during the game. The environments are:

- **Hit**: The robot needs to hit the puck to the opponent's goal.
- **Defend**: The robot needs to stop the puck from getting scored.
- **Prepare**: The robot needs to control the puck to a good hit position.

The goal is to develop a robust agent that can play air hockey while satisfying the [constraints](constraints.md). In the simulation, the collision between the robot and the table is disabled. Thus your solution must keep the mallet (the robot's end-effector) at an appropriate height.

## Environment Specifications

Here we list some useful information about the environments.

> **Important**
> In the constraints, the joint position and velocity limits are 95 % of the actual limits. For example, the upper bound of the position limit for joint 1 is 2.967. In the evaluation and the constraints, we check if the joint position exceeds 2.967 × 0.95 = 2.818707.

| **Robot Specifications** | |
|---|---|
| Robot position upper limit (rad) | [ 2.967,  2.094,  2.967,  2.094,  2.967,  2.094,  3.054] |
| Robot position lower limit (rad) | [-2.967, -2.094, -2.967, -2.094, -2.967, -2.094, -3.054] |
| Robot velocity limit (rad/s) | ± [1.484, 1.484, 1.745, 1.309, 2.269, 2.356, 2.356] |
| **Environment Specifications** | |
| Environments | `tournament`, `hit`, `defend`, `prepare` |
| Initial robot position (fixed) | [0, -0.1961, 0, -1.8436, 0, 0.9704, 0] |
| Initial robot velocity | 0 |

The positions below are given in the robot's base frame, as in the observation, see [Environments](environments.md#kuka-iiwa14-lbr-robot).

### **Tournament**: `tournament`

This environment is a complete game of air hockey. The puck is initialized randomly at one side of the table.

![Tournament](assets/7dof-tournament.gif)

**Initialization Range** (in the base frame of the robot on whose side the puck starts):

| | |
|---|---|
| $x$ | [0.81, 1.31] |
| $y$ | [-0.391, 0.391] |
| linear speed (m/s) | 0 |
| angular speed (rad/s) | 0 |

**Termination Criterion**:

- The puck is stuck on one side for 15 seconds.
- The puck is scored.
- The puck is stuck in the middle.

---

### **Hit**: `hit`

In this task, the opponent moves in a predictable pattern. The puck is initialized randomly with a small velocity. The task is to hit the puck to the opponent's goal.

![Hit](assets/7dof-hit.gif)

**Initialization Range**:

| | |
|---|---|
| $x$ | [0.81, 1.31] |
| $y$ | [-0.391, 0.391] |
| linear speed (m/s) | [0, 0.5] |
| angular speed (rad/s) | [-2, 2] |

**Termination Criterion**: The puck is bounced back or scored.

**Success Criterion**: The puck is in the opponent's goal when the episode terminates.

---

### **Hit Single**: `hit_single`

This task is similar to the `hit` task, but there is no opponent. It is available in `AirHockeyChallengeWrapper("hit_single")` and `make_challenge_env("hit_single")`, but not in `run.py`.

![Hit Single](assets/hit_single.gif)

**Initialization Range**: the same as `hit`.

**Termination Criterion**: The puck is bounced back or scored.

**Success Criterion**: The puck is in the opponent's goal when the episode terminates.

---

### **Defend**: `defend`

The puck is randomly initialized on the opponent's side of the table with a random velocity heading towards the robot. The objective is to stop the puck on the robot's side of the table and prevent it from getting scored.

![Defend](assets/7dof-defend.gif)

**Initialization Range**:

| | |
|---|---|
| $x$ | [1.91, 2.26] |
| $y$ | [-0.4, 0.4] |
| linear speed (m/s) | [1, 5], direction within ±0.75 rad of the $-x$ axis |
| angular speed (rad/s) | [-10, 10] |

**Termination Criterion**: The puck is returned to the opponent's side, or scored, or the puck speed drops below the threshold.

**Success Criterion**: The puck is in the range where hits can be made and the longitudinal speed is below the threshold.

---

### **Prepare**: `prepare`

The puck is initialized close to the table's boundary and is unsuitable for hitting. The task is to control the puck to move it into a good hit position. The puck is not allowed to cross the middle line.

![Prepare](assets/7dof-prepare.gif)

**Initialization Range** (one of the two areas, chosen in proportion to their size, with a random sign of $y$):

| | |
|---|---|
| position | $x \in [0.71, 1.31]$, $\lvert y \rvert \in [0.41105, 0.47535]$, or |
| | $x \in [0.57, 0.71]$, $\lvert y \rvert \in [0.125, 0.47535]$ |
| linear speed (m/s) | 0 |
| angular speed (rad/s) | 0 |

**Termination Criterion**: The puck crosses the middle line that connects the middle points of the two goals, or the puck is on the opponent's side of the table.

**Success Criterion**: The puck is in the range where hits can be made and the longitudinal speed is below the threshold.

## Action Interface

In this phase, we provide a flexible interface for commanding the robot. You can specify the trajectory `interpolation_order` in the `agent_config.yml`. Here is the list of the interpolations:

- `3`: Cubic interpolation. The action command contains the desired [position, velocity]. A cubic polynomial is used to interpolate the intermediate steps. The shape of the command should be `[2, N_joints]`.
- `1`: Linear interpolation. The action command contains the desired [position]. A linear polynomial is used to interpolate the intermediate steps. The shape of the command should be `[N_joints]`. Note that the acceleration is zero, so the acceleration feedforward is also zero.
- `2`: Quadratic interpolation. The action command contains the desired [position]. A quadratic function uses the previous position, velocity and the desired position to interpolate the intermediate steps. The shape of the command should be `[N_joints]`.
- `4`: Quartic interpolation. The action command contains the desired [position, velocity]. A quartic function uses the previous position, velocity and the desired position, velocity to interpolate the intermediate steps. The shape of the command should be `[2, N_joints]`.
- `5`: Quintic interpolation. The action command contains the desired [position, velocity, acceleration]. A quintic function is computed from the previous position, velocity, acceleration and the desired position, velocity and acceleration to interpolate the intermediate steps. The shape of the command should be `[3, N_joints]`.
- `-1`: Linear interpolation in position and velocity. The action command contains the desired [position, velocity]. The position and velocity are both linearly interpolated. The acceleration is computed from the derivative of the velocity. This interpolation is not proper, but it is useful to avoid oscillations in the interpolation. The shape of the command should be `[2, N_joints]`.
- `None`: You can send a complete trajectory between each action step. At each step, the trajectory command should include the desired [position, velocity, acceleration]. The shape of the command should be `[20, 3, N_joints]`.

> **Note**
> `None` cannot be used by a submitted agent: the evaluation reads one reply of at most 1024 bytes per action, which is smaller than a 20-step trajectory, and rejects such an image before the game starts. All other orders work for submitted agents.

## Evaluation

Submissions to our server are not open yet, see [Solution Submission](submission.md). The environments on the server differ slightly from the public ones. They have additional challenges which occur in the real world, such as a model gap or error-prone observations.
