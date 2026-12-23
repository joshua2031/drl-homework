# Deep Reinforcement Learning

Core PyTorch implementations, experiment settings and reports for seven deep reinforcement learning assignments. The original `TODO` comments identify the implementation exercises.

| Homework | Topic | Implementation | Experiments | Report |
| --- | --- | --- | --- | --- |
| [HW1](hw1/deep_rl) | Behavioral cloning and DAgger | [Trainer](hw1/deep_rl/infrastructure/bc_trainer.py) · [MLP policy](hw1/deep_rl/policies/MLP_policy.py) · [Network builder](hw1/deep_rl/infrastructure/pytorch_util.py) · [Rollouts](hw1/deep_rl/infrastructure/utils.py) · [Replay buffer](hw1/deep_rl/infrastructure/replay_buffer.py) | [BC vs. DAgger](hw1/experiments/model128_seed1) | [PDF](hw1/report.pdf) |
| [HW2](hw2/deep_rl) | Policy gradients, GAE and PPO | [Advantage estimation](hw2/deep_rl/agents/pg_agent.py) · [Policy updates](hw2/deep_rl/networks/policies.py) · [Value function](hw2/deep_rl/networks/critics.py) · [Rollouts](hw2/deep_rl/infrastructure/utils.py) | [Experiment runner](hw2/experiment_tools) · [Commands](hw2/experiment_tools/strict_assignment_commands.sh) | [PDF](hw2/report.pdf) |
| [HW3](hw3/deep_rl) | DQN and Double DQN | [Q-learning updates](hw3/deep_rl/agents/dqn_agent.py) · [Training loop](hw3/deep_rl/scripts/run_hw3.py) · [Rollouts](hw3/deep_rl/infrastructure/utils.py) · [Overestimation bias example](hw3/deep_rl/scripts/run_ddqn_toy_exp.py) | [DQN configs](hw3/experiments/dqn) | [PDF](hw3/report.pdf) |
| [HW4](hw4/deep_rl) | Soft Actor-Critic | [Actor and critic updates](hw4/deep_rl/agents/sac_agent.py) · [Training loop](hw4/deep_rl/scripts/run_hw4.py) | [SAC configs](hw4/experiments/sac) | [PDF](hw4/report.pdf) |
| [HW5](hw5/deep_rl) | Offline reinforcement learning | [Conservative Q-learning loss](hw5/deep_rl/critics/cql_critic.py) | Commands in §4 of the report | [PDF](hw5/report.pdf) |
| [HW6](hw6/deep_rl) | Model-based control | [Dynamics ensemble and CEM planning](hw6/deep_rl/agents/model_based_agent.py) · [Data collection and training](hw6/deep_rl/scripts/run_hw6.py) | [MPC configs](hw6/experiments/mpc) | [PDF](hw6/report.pdf) |
| [HW7](hw7/deep_rl) | Reinforcement learning from human feedback | [Reward predictor](hw7/deep_rl/networks/reward_predictor.py) · [Policy gradient agent](hw7/deep_rl/agents/pg_agent.py) · [Preference collection and training](hw7/deep_rl/scripts/run_hw7.py) | [Feedback and evaluation](hw7/experiment_work) · [Recording](hw7/deep_rl/scripts/run_recorded_hw7.py) | [PDF](hw7/report.pdf) |

## Running the experiments

Each assignment uses its own version of `deep_rl`. Start with the matching course starter project and its dependencies. Copy the files for that assignment into the same relative paths and run commands from the assignment directory.

- **HW1** requires expert demonstrations in `deep_rl/expert_data/` and expert policies in `deep_rl/policies/experts/`. For the HalfCheetah comparison, copy the two Python scripts and `input_manifest.json` from `experiments/model128_seed1/` into the assignment root. The runner checks the original input files and requires CUDA.
- **HW2** lists the 16 configured runs with `python experiment_tools/run_experiments.py --dry-run`. The separate shell script contains the 18-command variant.
- **HW3, HW4 and HW6** accept YAML files via `-cfg`. For example, in HW3 use `python deep_rl/scripts/run_hw3.py -cfg experiments/dqn/cartpole.yaml -nvid 0`.
- **HW5** specifies the Pointmass experiment commands in the report.
- **HW7** includes a Colab feedback setup script and two evaluators for saved checkpoints. Both evaluators accept `--seed` and default to `1` in this public version. Individual rollouts may differ from the report.

The PDFs preserve the submitted analyses and figures. Personal identifiers have been removed. Datasets, checkpoints, notebooks, logs and standalone media are excluded.
