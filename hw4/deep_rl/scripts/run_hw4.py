import os
import yaml
import argparse

import gymnasium as gym
from gymnasium import wrappers
import numpy as np
import torch
import tqdm

import deep_rl.env_configs
from deep_rl.agents.sac_agent import SoftActorCritic
from deep_rl.infrastructure.replay_buffer import ReplayBuffer
from deep_rl.infrastructure.logger import Logger
from deep_rl.infrastructure import pytorch_util as ptu
from deep_rl.infrastructure import utils
from deep_rl.scripts.scripting_utils import make_logger, make_config


def run_training_loop(config: dict, logger: Logger, args: argparse.Namespace):
    # set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    ptu.init_gpu(use_gpu=not args.no_gpu, gpu_id=args.which_gpu)

    # make the gym environment
    env = config["make_env"]()
    eval_env = config["make_env"]()
    render_env = config["make_env"](render=True)

    # set environment random seeds
    for e in (env, eval_env, render_env):
        e.reset(seed=args.seed)
    env.action_space.seed(args.seed)

    ep_len = config["ep_len"] or env.spec.max_episode_steps

    discrete = isinstance(env.action_space, gym.spaces.Discrete)
    assert (
        not discrete
    ), "Our actor-critic implementation only supports continuous action spaces. (This isn't a fundamental limitation, just a current implementation decision.)"

    ob_shape = env.observation_space.shape
    ac_dim = env.action_space.shape[0]

    # Use the environment's playback rate, which includes MuJoCo frame skipping.
    fps = render_env.metadata["render_fps"]

    # initialize agent
    agent = SoftActorCritic(
        ob_shape,
        ac_dim,
        **config["agent_kwargs"],
    )

    replay_buffer = ReplayBuffer(config["replay_buffer_capacity"])

    observation, _ = env.reset()
    checkpoint_path = getattr(args, 'checkpoint_path', None)
    checkpoint_interval = getattr(args, 'checkpoint_interval', 10000)
    start_step = 0
    if checkpoint_path:
        from deep_rl.infrastructure.sac_checkpoint import load_checkpoint, save_checkpoint
        restored = load_checkpoint(checkpoint_path, agent, replay_buffer,
                                   (env, eval_env, render_env), logger,
                                   args.checkpoint_identity)
        if restored is not None:
            start_step, observation = restored

    for step in tqdm.trange(start_step, config["total_steps"], dynamic_ncols=True):
        if step < config["random_steps"]:
            action = env.action_space.sample()
        else:
            # TODO(student): Select an action
            action = agent.get_action(observation)

        # step the environment and add the data to the replay buffer
        next_observation, reward, done, truncated, info = env.step(action)
        replay_buffer.insert(
            observation=observation,
            action=action,
            reward=reward,
            next_observation=next_observation,
            done=done,
        )

        if done or truncated:
            logger.log_scalar(info["episode"]["r"], "train_return", step)
            logger.log_scalar(info["episode"]["l"], "train_ep_len", step)
            observation, _ = env.reset()
        else:
            observation = next_observation

        # train SAC agent
        if step >= config["training_starts"]:
            # TODO(student): Sample a batch of config["batch_size"] transitions from the replay buffer
            # Please refer to deep_rl/infrastructure/replay_buffer.py
            batch = replay_buffer.sample(config["batch_size"])

            # convert to PyTorch tensors
            batch = ptu.from_numpy(batch)

            # TODO(student): Train the agent using the `update` method. `batch` is a dictionary of PyTorch tensors.
            update_info = agent.update(batch["observations"], batch["actions"], batch["rewards"], batch["next_observations"], batch["dones"], step)

            # logging
            update_info["actor_lr"] = agent.actor_lr_scheduler.get_last_lr()[0]
            update_info["critic_lr"] = agent.critic_lr_scheduler.get_last_lr()[0]

            if step % args.log_interval == 0:
                for k, v in update_info.items():
                    logger.log_scalar(v, k, step)
                logger.flush()

        # run evaluation
        if step % args.eval_interval == 0:
            trajectories = utils.sample_n_trajectories(
                eval_env,
                policy=agent,
                ntraj=args.num_eval_trajectories,
                max_length=ep_len,
            )
            returns = [t["episode_statistics"]["r"] for t in trajectories]
            ep_lens = [t["episode_statistics"]["l"] for t in trajectories]

            logger.log_scalar(np.mean(returns), "eval_return", step)
            logger.log_scalar(np.mean(ep_lens), "eval_ep_len", step)

            logger.log_scalar(step, "Train_EnvstepsSoFar", step)
            logger.log_scalar(np.mean(returns), "Eval_AverageReturn", step)
            print(f"Returns at step {step} : {np.mean(returns)}")

            if len(returns) > 1:
                logger.log_scalar(np.std(returns), "eval/return_std", step)
                logger.log_scalar(np.max(returns), "eval/return_max", step)
                logger.log_scalar(np.min(returns), "eval/return_min", step)
                logger.log_scalar(np.std(ep_lens), "eval/ep_len_std", step)
                logger.log_scalar(np.max(ep_lens), "eval/ep_len_max", step)
                logger.log_scalar(np.min(ep_lens), "eval/ep_len_min", step)

            if (
                args.num_render_trajectories > 0
                and step % args.video_log_interval == 0
            ):
                video_trajectories = utils.sample_n_trajectories(
                    render_env,
                    agent,
                    args.num_render_trajectories,
                    ep_len,
                    render=True,
                )

                logger.log_paths_as_videos(
                    video_trajectories,
                    step,
                    fps=fps,
                    max_videos_to_save=args.num_render_trajectories,
                    video_title="eval_rollouts",
                )

        if checkpoint_path and ((step + 1) % checkpoint_interval == 0
                                or step + 1 == config['total_steps']):
            save_checkpoint(checkpoint_path, agent, replay_buffer,
                            (env, eval_env, render_env), observation, step + 1,
                            logger, args.checkpoint_identity)
        if getattr(args, 'stop_after_step', None) == step + 1:
            break

    env.close()
    eval_env.close()
    render_env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", "-cfg", type=str, required=True)

    parser.add_argument("--eval_interval", "-ei", type=int, default=5000)
    parser.add_argument("--num_eval_trajectories", "-neval", type=int, default=10)
    parser.add_argument("--num_render_trajectories", "-nvid", type=int, default=0)
    parser.add_argument("--video_log_interval", type=int, default=100000)

    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no_gpu", "-ngpu", action="store_true")
    parser.add_argument("--which_gpu", "-g", default=0)
    parser.add_argument("--log_interval", type=int, default=1000)

    args = parser.parse_args()

    # create directory for logging
    logdir_prefix = "hw4_sac_"  # keep for autograder

    config = make_config(args.config_file)
    logger = make_logger(logdir_prefix, config)

    run_training_loop(config, logger, args)


if __name__ == "__main__":
    main()
