"""Paired BC/DAgger experiment with isolated evaluation and conditional extension."""
import argparse
import contextlib
import copy
import hashlib
import json
import pickle
import random
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from deep_rl.agents.bc_agent import BCAgent
from deep_rl.infrastructure.bc_trainer import BCTrainer
from deep_rl.infrastructure.utils import MJ_ENV_KWARGS, rollout_trajectory, rollout_trajectories
from deep_rl.policies.loaded_gaussian_policy import LoadedGaussianPolicy


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])


class SeededReset:
    def __init__(self, env, seed):
        self.env, self.seed = env, seed

    def reset(self):
        return self.env.reset(seed=self.seed)

    def step(self, action):
        return self.env.step(action)


def evaluate(actor, env, count):
    """Use identical held-out reset/action seeds; leave training RNG untouched."""
    saved = rng_state()
    was_training = actor.training
    returns, lengths = [], []
    try:
        actor.eval()
        with torch.no_grad():
            for episode in range(count):
                torch.manual_seed(30000 + episode)
                np.random.seed(20000 + episode)
                traj = rollout_trajectory(SeededReset(env, 10000 + episode), actor, 1000)
                returns.append(float(traj['reward'].sum()))
                lengths.append(len(traj['reward']))
    finally:
        actor.train(was_training)
        restore_rng(saved)
    return dict(mean=float(np.mean(returns)), rollout_sd=float(np.std(returns)),
                episode_returns=returns, episode_lengths=lengths,
                episodes=count, environment_steps=sum(lengths))


def policy_hash(actor):
    digest = hashlib.sha256()
    for key, value in sorted(actor.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


class Run:
    def __init__(self, env, seed, algorithm, root, expert_trajs):
        self.env_name, self.seed, self.algorithm = env, seed, algorithm
        self.folder = root / f'{algorithm}_seed{seed}'
        self.folder.mkdir()
        params = dict(logdir=str(self.folder), seed=seed, no_gpu=False, which_gpu=0,
                      env_name=env, env_kwargs=dict(MJ_ENV_KWARGS[env]), ep_len=1000,
                      video_log_freq=-1, scalar_log_freq=1, train_batch_size=100,
                      num_agent_train_steps_per_iter=1000, agent_class=BCAgent,
                      agent_params=dict(n_layers=2, size=64, learning_rate=.005,
                                        max_replay_buffer_size=1000000))
        self.trainer = BCTrainer(params)
        random.seed(seed)
        self.trainer.agent.add_to_replay_buffer(copy.deepcopy(expert_trajs))
        self.rng = rng_state()
        self.records = []
        self.metadata = dict(env=env, seed=seed, algorithm=algorithm,
                             initial_policy_sha256=policy_hash(self.trainer.agent.actor),
                             records=self.records)
        self.training_steps = 0

    def advance(self, target_blocks, expert, eval_env):
        restore_rng(self.rng)
        for block in range(len(self.records), target_blocks):
            new_steps = 0
            if self.algorithm == 'dagger' and block > 0:
                with torch.no_grad():
                    trajs, new_steps = rollout_trajectories(
                        self.trainer.env, self.trainer.agent.actor, 1000, 1000)
                    trajs = self.trainer.do_relabel_with_expert(expert, trajs)
                self.trainer.agent.add_to_replay_buffer(trajs)
            self.training_steps += new_steps
            if self.algorithm == 'bc':
                assert len(self.trainer.agent.replay_buffer) == 2000
            logs = self.trainer.train_agent()
            # All curves use the same five episodes. Endpoints additionally use 20.
            evaluation = evaluate(self.trainer.agent.actor, eval_env,
                                  20 if block + 1 in (10, 20) else 5)
            curve_returns = evaluation['episode_returns'][:5]
            record = dict(iteration=block, gradient_updates=(block + 1) * 1000,
                          dataset_transitions=len(self.trainer.agent.replay_buffer),
                          new_expert_labels=new_steps, training_envsteps=self.training_steps,
                          training_loss=float(logs[-1]['Training Loss']),
                          policy_sha256=policy_hash(self.trainer.agent.actor),
                          curve_mean=float(np.mean(curve_returns)),
                          curve_rollout_sd=float(np.std(curve_returns)), **evaluation)
            self.records.append(record)
            write_json(self.folder/'results.json', self.metadata)
            self.trainer.agent.save(str(self.folder/f'policy_updates_{(block+1)*1000}.pt'))
            print('PROGRESS ' + json.dumps(dict(env=self.env_name, seed=self.seed,
                  algorithm=self.algorithm, **record)), flush=True)
        self.rng = rng_state()
        # Sufficient state to resume training from the next full episode boundary.
        torch.save(dict(model=self.trainer.agent.actor.state_dict(),
                        optimizer=self.trainer.agent.actor.optimizer.state_dict(),
                        rng=self.rng,
                        env_rng=self.trainer.env.unwrapped.np_random.bit_generator.state,
                        replay_buffer=self.trainer.agent.replay_buffer,
                        metadata=self.metadata), self.folder/'training_state.pt')

    def close(self):
        self.trainer.logger.flush()
        self.trainer.env.close()


def summarize(runs, blocks):
    values = {algo: [r.records[blocks-1]['mean'] for r in runs if r.algorithm == algo]
              for algo in ('bc', 'dagger')}
    differences = np.array(values['dagger']) - np.array(values['bc'])
    return dict(gradient_updates=blocks*1000,
                bc=dict(seed_means=values['bc'], mean=float(np.mean(values['bc'])),
                        seed_sd=float(np.std(values['bc'], ddof=1))),
                dagger=dict(seed_means=values['dagger'], mean=float(np.mean(values['dagger'])),
                            seed_sd=float(np.std(values['dagger'], ddof=1))),
                paired_dagger_minus_bc=differences.tolist(),
                mean_difference=float(np.mean(differences)),
                difference_seed_sd=float(np.std(differences, ddof=1)))


def main(env, output):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    data_path = Path(f'deep_rl/expert_data/expert_data_{env}.pkl')
    with data_path.open('rb') as stream:
        expert_trajs = pickle.load(stream)
    assert sum(len(t['reward']) for t in expert_trajs) == 2000
    expert = LoadedGaussianPolicy(f'deep_rl/policies/experts/{env.removesuffix("-v4")}.pkl').cpu()
    kwargs = dict(MJ_ENV_KWARGS[env], render_mode=None)
    eval_env = gym.make(env, **kwargs)
    protocol = dict(env=env, training_seeds=list(range(1, 6)), updates_per_iteration=1000,
                    initial_iterations=10, extension_iterations=20,
                    extension_rule='Extend both methods to 20 iterations if BC five-seed mean > DAgger at 10 iterations. Stop at 20 regardless of outcome.',
                    initial_expert_transitions=2000, learning_rate=.005, minibatch_size=100,
                    hidden_layers=[64, 64], activation='tanh', max_episode_length=1000,
                    eval_curve_episodes=5, eval_endpoint_episodes=20,
                    eval_environment_seeds=list(range(10000, 10020)),
                    eval_action_seeds=list(range(30000, 30020)),
                    evaluation_rng_isolated=True, evaluation_actions='sampled Gaussian',
                    dagger_new_data_per_iteration='at least 1000 steps; complete episodes',
                    expert_data_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
                    source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sorted(Path('deep_rl').rglob('*.py'))})
    write_json(root/'protocol.json', protocol)
    runs = []
    try:
        for seed in range(1, 6):
            pair = []
            for algorithm in ('bc', 'dagger'):
                run = Run(env, seed, algorithm, root, expert_trajs)
                runs.append(run)
                pair.append(run)
                run.advance(10, expert, eval_env)
            assert pair[0].metadata['initial_policy_sha256'] == pair[1].metadata['initial_policy_sha256']
            assert pair[0].records[0]['policy_sha256'] == pair[1].records[0]['policy_sha256']
            assert pair[0].records[0]['episode_returns'] == pair[1].records[0]['episode_returns']
            print('PAIRED_INITIALIZATION_VERIFIED ' + str(seed), flush=True)
        first = summarize(runs, 10)
        summary = dict(env=env, at_10000=first, extended=first['bc']['mean'] > first['dagger']['mean'])
        write_json(root/'summary.json', summary)
        print('STAGE_SUMMARY '+json.dumps(summary), flush=True)
        if summary['extended']:
            for run in runs:
                run.advance(20, expert, eval_env)
            summary['at_20000'] = summarize(runs, 20)
        summary['status'] = 'complete'
        write_json(root/'summary.json', summary)
        print('ENV_COMPLETE '+json.dumps(summary), flush=True)
    finally:
        for run in runs:
            run.close()
        eval_env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env', choices=['Ant-v4', 'HalfCheetah-v4'], required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    main(args.env, args.output_dir)
