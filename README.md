# Deep Reinforcement Learning

Selected PyTorch implementations from seven homework assignments. The original `TODO` comments mark the sections implemented in each file.

| Homework | Topic | Implementation |
| --- | --- | --- |
| [HW1](hw1/deep_rl) | Behavioral cloning and DAgger | [Trainer](hw1/deep_rl/infrastructure/bc_trainer.py) · [MLP policy](hw1/deep_rl/policies/MLP_policy.py) · [Network builder](hw1/deep_rl/infrastructure/pytorch_util.py) · [Rollouts](hw1/deep_rl/infrastructure/utils.py) · [Replay buffer](hw1/deep_rl/infrastructure/replay_buffer.py) |
| [HW2](hw2/deep_rl) | Policy gradients, GAE and PPO | [Advantage estimation](hw2/deep_rl/agents/pg_agent.py) · [Policy updates](hw2/deep_rl/networks/policies.py) · [Value function](hw2/deep_rl/networks/critics.py) · [Rollouts](hw2/deep_rl/infrastructure/utils.py) |
| [HW3](hw3/deep_rl) | DQN and Double DQN | [Q-learning updates](hw3/deep_rl/agents/dqn_agent.py) · [Training loop](hw3/deep_rl/scripts/run_hw3.py) · [Rollouts](hw3/deep_rl/infrastructure/utils.py) · [Overestimation bias example](hw3/deep_rl/scripts/run_ddqn_toy_exp.py) |
| [HW4](hw4/deep_rl) | Soft Actor-Critic | [Actor and critic updates](hw4/deep_rl/agents/sac_agent.py) · [Training loop](hw4/deep_rl/scripts/run_hw4.py) |
| [HW5](hw5/deep_rl) | Offline reinforcement learning | [Conservative Q-learning loss](hw5/deep_rl/critics/cql_critic.py) |
| [HW6](hw6/deep_rl) | Model-based control | [Dynamics ensemble and CEM planning](hw6/deep_rl/agents/model_based_agent.py) · [Data collection and training](hw6/deep_rl/scripts/run_hw6.py) |
| [HW7](hw7/deep_rl) | Reinforcement learning from human feedback | [Reward predictor](hw7/deep_rl/networks/reward_predictor.py) · [Policy gradient agent](hw7/deep_rl/agents/pg_agent.py) · [Preference collection and training](hw7/deep_rl/scripts/run_hw7.py) |

## Running the code

Each folder preserves the paths from its own assignment. To run a training loop, use the matching starter project and its dependencies, then copy the files into the corresponding `deep_rl/` directories. Each assignment has its own version of that package.

HW1 also requires expert demonstrations in `deep_rl/expert_data/` and expert policies in `deep_rl/policies/experts/`. The repository omits datasets, checkpoints, notebooks and run outputs.
