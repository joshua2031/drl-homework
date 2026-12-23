"""Evaluate a saved HW7 policy and render its actual recorded simulator states."""
import argparse, json
from pathlib import Path
import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
from PIL import Image, ImageDraw
from deep_rl.infrastructure import pytorch_util as ptu
from deep_rl.networks.policies import MLPPolicy

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--episodes",type=int,default=20)
    parser.add_argument("--seed",type=int,default=1)
    parser.add_argument("--expected-iteration",type=int)
    parser.add_argument("--expected-preferences",type=int)
    args=parser.parse_args()
    checkpoint=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
    if args.expected_iteration is not None:
        assert checkpoint["iteration"]==args.expected_iteration, checkpoint["iteration"]
    if args.expected_preferences is not None:
        assert checkpoint["buffer"]["size"]==args.expected_preferences, checkpoint["buffer"]["size"]
    assert args.episodes > 0
    argv=checkpoint["argv"]
    env_name=argv[argv.index("--env_name")+1]
    horizon=int(argv[argv.index("--ep_len")+1])
    actor_state={k[len("actor."):]:v for k,v in checkpoint["agent"].items() if k.startswith("actor.")}
    weights=[v for k,v in actor_state.items() if k.endswith(".weight")]
    ob_dim,ac_dim=weights[0].shape[1],actor_state["logstd"].shape[0]
    ptu.init_gpu(use_gpu=False)
    torch.set_num_threads(1)
    actor=MLPPolicy(ac_dim,ob_dim,False,len(weights)-1,weights[0].shape[0],0.003)
    actor.load_state_dict(actor_state,strict=True)
    actor.eval()
    maze=env_name.startswith("PointMaze")
    kwargs=dict(render_mode="rgb_array",width=256,height=256)
    if maze:
        kwargs["maze_map"]=[[1,1,1,1,1,1],[1,"g",0,0,0,1],[1,1,1,0,1,1],[1,0,0,0,1,1],[1,0,0,0,1,1],[1,0,0,"r",1,1],[1,1,1,1,1,1]]
    else:
        kwargs["terminate_when_unhealthy"]=False
    env=gym.make(env_name,**kwargs)
    simulator=env.unwrapped.point_env if maze else env.unwrapped
    if not maze:
        rooty=simulator.model.joint("rooty")
        assert int(rooty.qposadr[0])==2
        assert env_name=="Hopper-v5", env_name
        assert np.allclose(rooty.axis, [0,1,0]), rooty.axis
        print("Hopper rooty axis:",rooty.axis.tolist(),flush=True)
        # Positive y-axis pitch takes the upright torso toward +x (forward).
        # Therefore an unwrapped qpos decrease of 2*pi is one backward revolution.
        palette={"torso":(1.0,0.08,0.08,1.0),"thigh":(0.65,0.65,0.65,1.0),"leg":(0.40,0.40,0.40,1.0),"foot":(0.08,0.25,1.0,1.0)}
        for geom in range(simulator.model.ngeom):
            body=simulator.model.body(int(simulator.model.geom_bodyid[geom])).name
            if body in palette:simulator.model.geom_rgba[geom]=palette[body]
    destination=args.checkpoint.parent/"final_evaluation"
    destination.mkdir(exist_ok=True)
    results=[];trajectories=[]
    for episode in range(args.episodes):
        seed=args.seed+episode
        np.random.seed(seed);torch.manual_seed(seed)
        observation,_=env.reset(seed=seed)
        qpos=[simulator.data.qpos.copy()];qvel=[simulator.data.qvel.copy()]
        states=[];actions=[];rewards=[];goals=[];success=False
        for step in range(horizon):
            state=observation["observation"] if maze else observation
            if maze:goals.append(np.asarray(observation["desired_goal"]).copy())
            action=actor.get_action(np.asarray(state,dtype=np.float32))
            next_observation,reward,terminated,truncated,info=env.step(action)
            states.append(state.copy());actions.append(action.copy());rewards.append(reward)
            qpos.append(simulator.data.qpos.copy());qvel.append(simulator.data.qvel.copy())
            if maze:success=success or bool(info.get("success",False))
            observation=next_observation
            if terminated or truncated:break
        qpos=np.asarray(qpos);qvel=np.asarray(qvel)
        if maze:
            distances=np.linalg.norm(np.asarray(states)[:,:2]-np.asarray(goals),axis=1)
            details={"minimum_goal_distance":float(distances.min())}
        else:
            assert np.isfinite(qpos).all(), "Non-finite simulator state"
            angles=qpos[:,2]
            backward=float(angles[0]-angles.min());forward=float(angles.max()-angles[0])
            success=backward>=2*np.pi
            details={"backward_degrees":float(np.degrees(backward)),"forward_degrees":float(np.degrees(forward))}
        row={"episode":episode,"seed":seed,"steps":len(actions),"success":success,**details}
        np.savez_compressed(destination/f"trial_{episode:03d}.npz",observation=states,action=actions,env_reward=rewards,qpos=qpos,qvel=qvel,desired_goal=goals)
        results.append(row);trajectories.append((qpos,qvel,np.asarray(goals)))
        print(json.dumps(row),flush=True)
    successful=[i for i,row in enumerate(results) if row["success"]]
    if successful:chosen=successful[-1]
    elif maze:chosen=min(range(len(results)),key=lambda i:results[i]["minimum_goal_distance"])
    else:chosen=max(range(len(results)),key=lambda i:results[i]["backward_degrees"])
    env.reset(seed=results[chosen]["seed"])
    qpos,qvel,goals=trajectories[chosen]
    if maze and not np.allclose(goals,goals[0]):raise RuntimeError("Goal changed within the episode.")
    frames=[]
    for positions,velocities in zip(qpos,qvel):
        simulator.set_state(positions,velocities)
        frames.append(Image.fromarray(env.render()))
    fps=50 if maze else 30
    prefix="PointMaze" if maze else "Hopper"
    frames[0].save(destination/f"{prefix}_selected.gif",save_all=True,append_images=frames[1:],duration=round(1000/fps),loop=0)
    end=len(frames)-1
    if not maze and results[chosen]["success"]:
        end=min(int(np.flatnonzero(qpos[:,2]<=qpos[0,2]-2*np.pi)[0]),end)
    indices=np.linspace(0,end,6,dtype=int)
    width,height=frames[0].size
    sheet=Image.new("RGB",(3*width,2*(height+24)),"white");draw=ImageDraw.Draw(sheet)
    for j,frame in enumerate(indices):
        x,y=(j%3)*width,(j//3)*(height+24)
        sheet.paste(frames[frame],(x,y));draw.text((x+8,y+height+5),f"step {frame}",fill="black")
    sheet.save(destination/f"{prefix}_selected_frames.png")
    summary={"environment":env_name,"checkpoint_iteration":checkpoint["iteration"],"episodes":args.episodes,"successes":len(successful),"selected_episode":chosen,"selection_successful":bool(successful),"evaluation_policy":"stochastic","seed_start":args.seed,"horizon":horizon,"preference_count":int(checkpoint["buffer"]["size"]),"success_criterion":"Hopper: qpos[0,2] - min(qpos[:,2]) >= 2*pi; ground contact allowed" if not maze else "PointMaze: any info.success", "results":results}
    (destination/"summary.json").write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)
    env.close()

if __name__=="__main__":main()
