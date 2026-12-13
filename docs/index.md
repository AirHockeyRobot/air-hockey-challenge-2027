# Documentation for Robot Air Hockey Challenge 2027

![Air Hockey Challenge - Cover Page](assets/cover_page.png)

[Robot Air Hockey Challenge](https://airhockeyrobot.github.io/air-hockey-website/) provides a platform for researchers in the field of robot learning to interact with each other on a realistic robotic task. In this competition, teams will design and build their air hockey agents, competing against each other in different subtasks (in simulation) and finally in an entire game (both in simulation and in the real world).

The main part of the challenge consists of three stages: [Qualifying](qualifying.md), Simulated Tournament, and Real-world Finals. Each stage consists of different tasks required for robot air hockey. Besides preparing your agents for executing the desired movements in the environments that are provided to you, they should also be robust and capable of adapting to environmental changes. Finally, the top four teams will be able to deploy their agent on the real robot.

The challenge's library is built on [MJLab](https://github.com/mujocolab/mjlab), MuJoCo Warp and PyTorch. Many environments are simulated in one batch, on a GPU or on a CPU, both for training your agent and for its evaluation.

The goal of this document is to provide a basic introduction to the challenge's library, including [Installation](installation.md), [Challenge Framework](framework.md), [Environments](environments.md), [MJLab](mjlab.md), [Agent](agent.md), [Evaluation](evaluation.md), [Constraints](constraints.md), and [Solution Submission](submission.md).

For information about general rules, such as registration and important dates, please see the [challenge website](https://airhockeyrobot.github.io/air-hockey-website/).

## Contents

1. [Getting Started](getting_started.md)
    1. [Installation](installation.md)
    2. [Challenge Framework](framework.md)
    3. [Environments](environments.md)
    4. [MJLab](mjlab.md)
    5. [Agent](agent.md)
    6. [Constraints](constraints.md)
    7. [Solution Submission](submission.md)
    8. [Evaluation](evaluation.md)
2. [Qualifying](qualifying.md)
