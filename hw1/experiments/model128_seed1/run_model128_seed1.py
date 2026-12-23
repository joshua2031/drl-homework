"""HalfCheetah: paired BC/DAgger, 2x128 tanh, 10x5000 updates, seed 1."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import pickle
import platform
import random
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from run_multiseed_comparison import (
    BCAgent, BCTrainer, LoadedGaussianPolicy, MJ_ENV_KWARGS,
    evaluate, policy_hash, restore_rng, rng_state, rollout_trajectories, write_json,
)


class Run128:
    def __init__(self, algorithm, root, expert_trajs):
        self.algorithm = algorithm
        self.folder = root / f'{algorithm}_seed1'
        self.folder.mkdir()
        params = dict(
            logdir=str(self.folder), seed=1, no_gpu=False, which_gpu=0,
            env_name='HalfCheetah-v4', env_kwargs=dict(MJ_ENV_KWARGS['HalfCheetah-v4']),
            ep_len=1000, video_log_freq=-1, scalar_log_freq=1,
            train_batch_size=100, num_agent_train_steps_per_iter=5000,
            agent_class=BCAgent,
            agent_params=dict(n_layers=2, size=128, learning_rate=.005,
                              max_replay_buffer_size=1000000),
        )
        self.trainer = BCTrainer(params)
        random.seed(1)
        self.trainer.agent.add_to_replay_buffer(copy.deepcopy(expert_trajs))
        self.rng = rng_state()
        self.records = []
        self.metadata = dict(
            env='HalfCheetah-v4', seed=1, algorithm=algorithm,
            hidden_layers=[128, 128], updates_per_iteration=5000,
            initial_policy_sha256=policy_hash(self.trainer.agent.actor),
            parameter_count=sum(p.numel() for p in self.trainer.agent.actor.parameters()),
            records=self.records,
        )
        self.training_steps = 0

    def advance(self, block, expert, eval_env):
        assert block == len(self.records)
        restore_rng(self.rng)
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
        evaluation = evaluate(self.trainer.agent.actor, eval_env, 20 if block == 9 else 5)
        updates = (block + 1) * 5000
        record = dict(
            iteration=block, gradient_updates=updates,
            dataset_transitions=len(self.trainer.agent.replay_buffer),
            new_expert_labels=new_steps, training_envsteps=self.training_steps,
            training_loss=float(logs[-1]['Training Loss']),
            policy_sha256=policy_hash(self.trainer.agent.actor),
            curve_mean=float(np.mean(evaluation['episode_returns'][:5])),
            curve_rollout_sd=float(np.std(evaluation['episode_returns'][:5])),
            **evaluation,
        )
        self.records.append(record)
        self.rng = rng_state()
        write_json(self.folder / 'results.json', self.metadata)
        self.trainer.agent.save(str(self.folder / f'policy_updates_{updates}.pt'))
        torch.save(dict(
            model=self.trainer.agent.actor.state_dict(),
            optimizer=self.trainer.agent.actor.optimizer.state_dict(), rng=self.rng,
            env_rng=self.trainer.env.unwrapped.np_random.bit_generator.state,
            replay_buffer=self.trainer.agent.replay_buffer, metadata=self.metadata,
        ), self.folder / 'training_state.pt')
        print('PROGRESS ' + json.dumps(dict(algorithm=self.algorithm, **record)), flush=True)

    def close(self):
        self.trainer.logger.flush()
        self.trainer.env.close()


def main(output):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(Path('input_manifest.json').read_text())
    for name, digest in manifest['sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    assert torch.cuda.is_available(), 'The requested GPU runtime is not available'
    data_path = Path('deep_rl/expert_data/expert_data_HalfCheetah-v4.pkl')
    data = pickle.loads(data_path.read_bytes())
    assert sum(len(t['reward']) for t in data) == 2000
    protocol = dict(
        env='HalfCheetah-v4', training_seeds=[1], hidden_layers=[128, 128],
        activation='tanh', learning_rate=.005, minibatch_size=100,
        iterations=10, updates_per_iteration=5000, total_updates_per_method=50000,
        initial_expert_transitions=2000, max_episode_length=1000,
        dagger_new_data_per_iteration='at least 1000 steps, retaining complete episodes',
        dagger_aggregation_rounds=9, eval_intermediate_episodes=5, eval_final_episodes=20,
        eval_environment_seeds=list(range(10000,10020)),
        eval_numpy_seeds=list(range(20000,20020)),
        eval_action_seeds=list(range(30000,30020)),
        evaluation_rng_isolated=True, evaluation_actions='sampled Gaussian',
        endpoint_selection='Final iteration fixed before running; no best-checkpoint selection',
        versions={name: importlib.metadata.version(name)
                  for name in ['gymnasium','mujoco','numpy','torch']},
        python=platform.python_version(), gpu=torch.cuda.get_device_name(0),
        source_sha256=manifest['sha256'],
    )
    write_json(root/'protocol.json', protocol)
    print('PROTOCOL ' + json.dumps(protocol), flush=True)
    expert = LoadedGaussianPolicy('deep_rl/policies/experts/HalfCheetah.pkl').cpu()
    eval_env = gym.make('HalfCheetah-v4', **dict(MJ_ENV_KWARGS['HalfCheetah-v4'], render_mode=None))
    runs = []
    try:
        runs = [Run128(a, root, data) for a in ['bc','dagger']]
        assert runs[0].metadata['initial_policy_sha256'] == runs[1].metadata['initial_policy_sha256']
        for block in range(10):
            for run in runs:
                run.advance(block, expert, eval_env)
            if block == 0:
                assert runs[0].records[0]['policy_sha256'] == runs[1].records[0]['policy_sha256']
                assert runs[0].records[0]['episode_returns'] == runs[1].records[0]['episode_returns']
                print('PAIRED_INITIAL_BC_VERIFIED', flush=True)
        assert sum(r['new_expert_labels'] > 0 for r in runs[1].records) == 9
        result = dict(status='complete', env='HalfCheetah-v4', seed=1,
                      hidden_layers=[128,128], updates_per_iteration=5000,
                      iterations=10, total_updates=50000,
                      bc=runs[0].records[-1], dagger=runs[1].records[-1],
                      dagger_minus_bc=runs[1].records[-1]['mean']-runs[0].records[-1]['mean'])
        write_json(root/'comparison.json', result)
        print('MODEL128_COMPLETE ' + json.dumps(result), flush=True)
    finally:
        for run in runs:
            run.close()
        eval_env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True)
    main(parser.parse_args().output_dir)
