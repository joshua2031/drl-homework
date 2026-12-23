import argparse
import os
from typing import Optional

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")  # save to file only; Colab forces an inline backend on subprocesses
import matplotlib.pyplot as plt
import numpy as np
import torch
from gymnasium import spaces


class EqualValueBanditEnv(gym.Env):
    def __init__(self, num_actions: int, reward_mean: float = 0.0, reward_std: float = 1.0):
        self.num_actions = num_actions
        self.reward_mean = reward_mean
        self.reward_std = reward_std

        self.observation_space = spaces.Discrete(1)
        self.action_space = spaces.Discrete(num_actions)

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        return 0, {}

    def step(self, action: int):
        reward = self.np_random.normal(self.reward_mean, self.reward_std)
        terminated, done = True, True
        # there is only one state, so the observation is always 0
        return 0, float(reward), terminated, done, {}

    def true_values(self) -> torch.Tensor:
        return torch.full((self.num_actions,), self.reward_mean)


def estimate_q_values(env: EqualValueBanditEnv, q_table: torch.Tensor) -> torch.Tensor:
    """Noisy estimates of Q(s, a), from one sampled reward for each action."""
    for action in range(env.action_space.n):
        env.reset()
        _, reward, _, _, _ = env.step(action)
        # TODO(student): In this toy experiment, approximate the Q-value of each action directly with the single reward it received.
        # HINT: there is only one state, so q_table[a] holds the Q-value estimate of action a
        q_table[action] = reward
    return q_table


def q_learning_value(q_values: torch.Tensor) -> torch.Tensor:
    # TODO(student): select the greedy action with Q, and evaluate it with Q
    # use torch.argmax() for selecting greedy action
    # index the q array using the action (e.g. q_array[action])
    action = q_values.argmax()
    value = q_values[action]
    return value


def double_q_learning_value(q_values: torch.Tensor, q_prime_values: torch.Tensor) -> torch.Tensor:
    # TODO(student): select the greedy action with Q, but evaluate it with Q' (q_prime_values)
    # use torch.argmax() for selecting greedy action
    # index the q array using the action (e.g. q_array[action])
    action = q_values.argmax()
    value = q_prime_values[action]
    return value


def run_toy_experiment(num_actions, num_repetitions, seed=1):
    env = EqualValueBanditEnv(num_actions=num_actions)
    env.reset(seed=seed)
    v_star = env.true_values().max()

    q_errors, double_q_errors = [], []
    for _ in range(num_repetitions):
        # create double Q and Q' as torch tensors of shape (num_actions,)
        q_values = torch.zeros(num_actions)
        q_prime_values = torch.zeros(num_actions)

        q_values = estimate_q_values(env, q_values)
        q_prime_values = estimate_q_values(env, q_prime_values)

        single_q_error = q_learning_value(q_values) - v_star
        double_q_error = double_q_learning_value(q_values, q_prime_values) - v_star

        q_errors.append(single_q_error.item())
        double_q_errors.append(double_q_error.item())
    return np.mean(q_errors), np.mean(double_q_errors)


def plot_errors(num_actions_list, q_errors, double_q_errors, save_path):
    x = np.arange(len(num_actions_list))
    width = 0.3

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(x - width / 2, q_errors, width, color="#DD4411", edgecolor="black", linewidth=0.5,
           label=r"Q-learning: $\mathrm{max}_a Q(s,a) - V_*(s)$")
    ax.bar(x + width / 2, double_q_errors, width, color="#7799FF", edgecolor="black", linewidth=0.5,
           label=r"Double Q-learning: $Q'(s, \mathrm{argmax}_a Q(s,a)) - V_*(s)$")
    ax.axhline(0.0, color="gray", linestyle=":", linewidth=1.5)

    ax.set_xticks(x)
    ax.set_xticklabels(num_actions_list, rotation=-60)
    ax.set_xlabel("Number of actions")
    ax.set_ylabel("Error")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False)

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_actions", type=int, nargs="+", default=[2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
    parser.add_argument("--num_repetitions", "-n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    q_errors, double_q_errors = [], []
    for i, num_actions in enumerate(args.num_actions):
        q_error, double_q_error = run_toy_experiment(num_actions, args.num_repetitions, seed=args.seed + i)
        print(f"{num_actions:>11} | {q_error:>+10.3f} | {double_q_error:>+17.3f}")
        q_errors.append(q_error)
        double_q_errors.append(double_q_error)

    data_path = os.path.normpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "../../data"))
    os.makedirs(data_path, exist_ok=True)
    save_path = os.path.join(data_path, "overestimation_toy.png")
    plot_errors(args.num_actions, q_errors, double_q_errors, save_path)
    print(f"Saved plot to {save_path} (exists={os.path.exists(save_path)})")


if __name__ == "__main__":
    main()
