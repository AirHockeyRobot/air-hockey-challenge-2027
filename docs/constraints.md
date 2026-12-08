# Constraints

We also provide a util class to compute the constraints. The `ConstraintSet` is available in `env_info["constraints"]`. Here is a simple example explaining how to use the constraint functions.

Here is an example of how to access the constraints:

```python
from air_hockey_challenge.framework import AirHockeyChallengeWrapper

env = AirHockeyChallengeWrapper("hit")

# Set up the environment
obs = env.reset()

env_info = env.env_info

# Get the keys of the available constraints
print(env_info["constraints"].keys())
# ('joint_pos_constr', 'joint_vel_constr', 'ee_constr', 'link_constr')

# Get the joint position and velocity from the observation
q = obs[env_info["joint_pos_ids"]]
dq = obs[env_info["joint_vel_ids"]]

# Get a dictionary of the constraint functions {"constraint_name": ndarray}
c = env_info["constraints"].fun(q, dq)

# Get a dictionary of the constraint Jacobians {"constraint_name": 2d ndarray}
jac = env_info["constraints"].jacobian(q, dq)

# Get the value of the constraint function by name
c_ee = env_info["constraints"].get("ee_constr").fun(q, dq)

# Get the Jacobian of the constraint function by name
jac_vel = env_info["constraints"].get("joint_vel_constr").jacobian(q, dq)

env.close()
```

A positive value of a constraint function is a violation. `fun` and `jacobian` take NumPy arrays (returning NumPy arrays) or PyTorch tensors (returning tensors, with any leading batch dimensions). The Jacobian columns are ordered `[d/dq, d/ddq]`, where the second block is the derivative with respect to the joint velocity.

We also list all of the available constraints here:

| Constraint | Key | Output Dim | Description |
|---|---|---|---|
| Joint position | `"joint_pos_constr"` | 2 × num_joints | $q_l < q_{cmd} < q_u$ |
| Joint velocity | `"joint_vel_constr"` | 2 × num_joints | $\dot{q}_l < \dot{q}_{cmd} < \dot{q}_u$ |
| End-effector | `"ee_constr"` | 5 | $l_x < x_{ee}$, $l_y < y_{ee} < u_y$, $z_{ee} > \mathrm{table\ height} - \mathrm{tolerance}$, $z_{ee} < \mathrm{table\ height} + \mathrm{tolerance}$ |
| Link | `"link_constr"` | 2 | $z_{wrist} > 0.25$, $z_{elbow} > 0.25$ |

For the position and velocity constraints the limits are 95 % of the joint limits. The height tolerance of the end-effector is 0.02 m around the desired height of 0.1645 m. How violations are counted in the evaluation is described in [Evaluation](evaluation.md#metric).
