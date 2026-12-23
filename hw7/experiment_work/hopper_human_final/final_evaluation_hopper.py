"""Evaluate the saved human-feedback Hopper policy without further training."""
import argparse,json
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from PIL import Image,ImageDraw
from deep_rl.infrastructure import pytorch_util as ptu
from deep_rl.networks.policies import MLPPolicy
p = argparse.ArgumentParser()
p.add_argument('checkpoint', type=Path)
p.add_argument('--seed', type=int, default=1)
a = p.parse_args()
c=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
assert c['iteration']==99 and c['buffer']['size']==200
argv=c['argv'];assert argv[argv.index('--env_name')+1]=='Hopper-v5'
horizon=int(argv[argv.index('--ep_len')+1]);assert horizon==150
state={k[len('actor.'):]:v for k,v in c['agent'].items() if k.startswith('actor.')}
w=[v for k,v in state.items() if k.endswith('.weight')]
ptu.init_gpu(use_gpu=False);torch.set_num_threads(1)
actor=MLPPolicy(state['logstd'].shape[0],w[0].shape[1],False,len(w)-1,w[0].shape[0],0.003)
actor.load_state_dict(state,strict=True);actor.eval()
env=gym.make('Hopper-v5',terminate_when_unhealthy=False,render_mode='rgb_array',width=256,height=256)
sim=env.unwrapped;rooty=sim.model.joint('rooty')
assert int(rooty.qposadr[0])==2 and np.allclose(rooty.axis,[0,1,0])
print('Backward rotation: decreasing unwrapped rooty angle; ground contact allowed.',flush=True)
palette={'torso':(1,.08,.08,1),'thigh':(.65,.65,.65,1),'leg':(.4,.4,.4,1),'foot':(.08,.25,1,1)}
for geom in range(sim.model.ngeom):
 body=sim.model.body(int(sim.model.geom_bodyid[geom])).name
 if body in palette:sim.model.geom_rgba[geom]=palette[body]
out=a.checkpoint.parent/'final_evaluation';out.mkdir(exist_ok=True)
results=[];trajectories=[]
for episode in range(20):
 seed=a.seed+episode;np.random.seed(seed);torch.manual_seed(seed)
 ob,_=env.reset(seed=seed);qpos=[sim.data.qpos.copy()];qvel=[sim.data.qvel.copy()];obs=[];actions=[];rewards=[]
 for step in range(horizon):
  action=actor.get_action(np.asarray(ob,dtype=np.float32))
  next_ob,reward,terminated,truncated,info=env.step(action)
  obs.append(ob.copy());actions.append(action.copy());rewards.append(reward)
  qpos.append(sim.data.qpos.copy());qvel.append(sim.data.qvel.copy());ob=next_ob
  if terminated or truncated:break
 qpos=np.asarray(qpos);qvel=np.asarray(qvel);assert np.isfinite(qpos).all()
 backward=float(qpos[0,2]-qpos[:,2].min());forward=float(qpos[:,2].max()-qpos[0,2])
 row={'episode':episode,'seed':seed,'steps':len(actions),'success':backward>=2*np.pi,'backward_degrees':float(np.degrees(backward)),'forward_degrees':float(np.degrees(forward))}
 np.savez_compressed(out/f'trial_{episode:03d}.npz',observation=obs,action=actions,env_reward=rewards,qpos=qpos,qvel=qvel)
 results.append(row);trajectories.append((qpos,qvel));print(json.dumps(row),flush=True)
successful=[i for i,r in enumerate(results) if r['success']]
chosen=successful[-1] if successful else max(range(20),key=lambda i:results[i]['backward_degrees'])
qpos,qvel=trajectories[chosen];env.reset(seed=results[chosen]['seed']);frames=[]
for pos,vel in zip(qpos,qvel):
 sim.set_state(pos,vel);frames.append(Image.fromarray(env.render()))
frames[0].save(out/'Hopper_selected.gif',save_all=True,append_images=frames[1:],duration=33,loop=0)
end=len(frames)-1
if successful:end=min(int(np.flatnonzero(qpos[:,2]<=qpos[0,2]-2*np.pi)[0]),end)
sheet=Image.new('RGB',(768,560),'white');draw=ImageDraw.Draw(sheet)
for j,k in enumerate(np.linspace(0,end,6,dtype=int)):
 x,y=(j%3)*256,(j//3)*280;sheet.paste(frames[k],(x,y));draw.text((x+8,y+261),f'step {k}',fill='black')
sheet.save(out/'Hopper_selected_frames.png')
summary={'environment':'Hopper-v5','checkpoint_iteration':99,'episodes':20,'successes':len(successful),'selected_episode':chosen,'selection_successful':bool(successful),'evaluation_policy':'stochastic','seed_start':a.seed,'horizon':150,'preference_count':200,'success_criterion':'initial rooty minus minimum rooty >= 2*pi; ground contact allowed','results':results}
(out/'summary.json').write_text(json.dumps(summary,indent=2));print('FINAL SUMMARY:',json.dumps(summary),flush=True);env.close()
