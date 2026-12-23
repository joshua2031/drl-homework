python deep_rl/scripts/run_hw2.py --env_name CartPole-v0 -n 100 -b 1000 --exp_name cartpole

python deep_rl/scripts/run_hw2.py --env_name CartPole-v0 -n 100 -b 1000 -rtg --exp_name cartpole_rtg

python deep_rl/scripts/run_hw2.py --env_name CartPole-v0 -n 100 -b 1000 -na --exp_name cartpole_na

python deep_rl/scripts/run_hw2.py --env_name CartPole-v0 -n 100 -b 1000 -rtg -na --exp_name cartpole_rtg_na

python deep_rl/scripts/run_hw2.py --env_name CartPole-v0 -n 100 -b 4000 --exp_name cartpole_lb

python deep_rl/scripts/run_hw2.py --env_name CartPole-v0 -n 100 -b 4000 -rtg --exp_name cartpole_lb_rtg

python deep_rl/scripts/run_hw2.py --env_name CartPole-v0 -n 100 -b 4000 -na --exp_name cartpole_lb_na

python deep_rl/scripts/run_hw2.py --env_name CartPole-v0 -n 100 -b 4000 -rtg -na --exp_name cartpole_lb_rtg_na

python deep_rl/scripts/run_hw2.py --env_name HalfCheetah-v4 -n 100 -b 5000 -rtg --discount 0.95 -lr 0.01 --exp_name cheetah

python deep_rl/scripts/run_hw2.py --env_name HalfCheetah-v4 -n 100 -b 5000 -rtg --discount 0.95 -lr 0.01 --use_baseline -blr 0.01 -bgs 5 --exp_name cheetah_baseline

python deep_rl/scripts/run_hw2.py --env_name HalfCheetah-v4 -n 100 -b 5000 -rtg --discount 0.95 -lr 0.01 --use_baseline -blr 0.01 -bgs 1 --exp_name cheetah_baseline_bgs1

python deep_rl/scripts/run_hw2.py --env_name HalfCheetah-v4 -n 100 -b 5000 -rtg --discount 0.95 -lr 0.01 -na --exp_name cheetah_na

python deep_rl/scripts/run_hw2.py --env_name HalfCheetah-v4 -n 100 -b 5000 -rtg --discount 0.95 -lr 0.01 --use_baseline -blr 0.01 -bgs 5 -na --exp_name cheetah_baseline_na

python deep_rl/scripts/run_hw2.py --env_name HumanoidStandup-v5 --ep_len 100 --discount 0.99 -n 50 -l 3 -s 128 -b 2000 -lr 0.001 --use_reward_to_go --use_baseline --gae_lambda 0 --exp_name HumanoidStandup_lambda0

python deep_rl/scripts/run_hw2.py --env_name HumanoidStandup-v5 --ep_len 100 --discount 0.99 -n 50 -l 3 -s 128 -b 2000 -lr 0.001 --use_reward_to_go --use_baseline --gae_lambda 0.95 --exp_name HumanoidStandup_lambda0.95

python deep_rl/scripts/run_hw2.py --env_name HumanoidStandup-v5 --ep_len 100 --discount 0.99 -n 50 -l 3 -s 128 -b 2000 -lr 0.001 --use_reward_to_go --use_baseline --gae_lambda 1 --exp_name HumanoidStandup_lambda1

python deep_rl/scripts/run_hw2.py --env_name Reacher-v4 --ep_len 1000 --discount 0.99 -n 100 -b 5000 -lr 0.003 -na --use_reward_to_go --use_baseline --gae_lambda 0.97 --exp_name reacher

python deep_rl/scripts/run_hw2.py --env_name Reacher-v4 --ep_len 1000 --discount 0.99 -n 100 -b 5000 -lr 0.003 -na --use_reward_to_go --use_baseline --gae_lambda 0.97 --use_ppo --n_ppo_epochs 4 --n_ppo_minibatches 4 --exp_name reacher_ppo
