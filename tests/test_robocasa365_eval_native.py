import copy
import json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from examples.simBenchmarks.Robocasa_365.eval_files.model2robocasa365_interface import (
    CAMERAS, STATE_KEY_ORDER, STATE_DIMS, ACTION_SLICES, PolicyWarper, validate_metadata)
from examples.simBenchmarks.Robocasa_365.eval_files.simulation_env import (
    Args, evaluation_plan, rollout_batch, summarize)

def metadata():
    return dict(action_chunk_size=16, training_obs_image_size=[224,224],
                action_keys=list(ACTION_SLICES), default_unnorm_key="robocasa365_native",
                action_contract=dict(
                    name="robocasa365-native-v1", action_representation="native_controller_commands",
                    action_order=["eef_position_3","eef_rotvec_3","gripper_1","base_torso_4","control_mode_1"],
                    binary_dims=[6,11], include_state=True, state_dim=16,
                    action_horizon=16, action_start_offset=0, camera_order=list(CAMERAS),
                    image_size=[224,224],
                    state_normalization={"min":[-2.]*16,"max":[2.]*16}))

class Client:
    def __init__(self):
        self.meta=metadata()
        self.actions=np.tile(np.arange(12,dtype=np.float32)/20,(2,16,1))
        self.actions[...,6]=1;self.actions[...,11]=0
    def get_server_metadata(self):return self.meta
    def predict_action(self, data):
        self.query=data
        return {"data":{"actions":self.actions}}
    def close(self):pass

def observations(batch=2):
    obs={}
    for i,c in enumerate(CAMERAS):
        # Nonuniform RGB tests interpolation and orientation, not just shape.
        image=np.arange(256*256*3,dtype=np.uint8).reshape(256,256,3)
        obs["video."+c]=np.stack([np.roll(image,i*10,axis=0) for _ in range(batch)])[:,None]
    for k,d in zip(STATE_KEY_ORDER,STATE_DIMS):
        obs[k]=np.ones((batch,1,d),np.float32)
    obs["annotation.human.task_description"]=["task "+str(i) for i in range(batch)]
    return obs

def test_three_view_raw16_normalization_and_native_action_slices():
    from starVLA.dataloader.robocasa_native import normalize_state
    c=Client();p=PolicyWarper(client=c);obs=observations()
    out=p.step(obs)["actions"]
    for b,example in enumerate(c.query["examples"]):
        assert example["lang"]=="task "+str(b)
        assert example["state"].shape==(1,16)
        np.testing.assert_array_equal(example["state"],normalize_state(np.ones((1,16),np.float32),c.meta["action_contract"]["state_normalization"]))
        for i,cam in enumerate(CAMERAS):
            np.testing.assert_array_equal(example["image"][i],
                np.asarray(Image.fromarray(obs["video."+cam][b,0]).resize((224,224))))
    for k,(s,e) in ACTION_SLICES.items():
        np.testing.assert_array_equal(out[k],c.actions[:,:8,s:e])
    assert "num_ddim_steps" not in c.query  # preserve checkpoint inference settings

@pytest.mark.parametrize("key,value",[("state_dim",32),("include_state",False),("action_horizon",8),
                                      ("camera_order",list(reversed(CAMERAS))),("name","legacy")])
def test_reject_wrong_contract(key,value):
    m=metadata();m["action_contract"][key]=value
    with pytest.raises(ValueError):validate_metadata(m,(224,224),8)

def test_reject_bad_state_and_nonfinite_or_unconverted_actions():
    c=Client();p=PolicyWarper(client=c);obs=observations()
    obs[STATE_KEY_ORDER[0]][0,0,0]=np.nan
    with pytest.raises(ValueError):p.step(obs)
    obs=observations();c.actions[0,0,6]=-1
    with pytest.raises(ValueError):p.step(obs)
    c.actions[0,0,6]=np.nan
    with pytest.raises(ValueError):p.step(obs)

class Env:
    def __init__(self,success_step=None,truncated_step=None):
        self.success_step=success_step;self.truncated_step=truncated_step
        self.reset_seeds=[];self.counts=[]
    def obs(self):return {"state.fake":np.array([self.n]),"annotation.human.task_description":"x"}
    def reset(self,seed):
        self.reset_seeds.append(seed);self.counts.append(0);self.n=0
        return self.obs(),{}
    def step(self,action):
        self.n+=1;self.counts[-1]+=1
        return self.obs(),0.,False,self.n==self.truncated_step,{"success":self.n==self.success_step}

class Model:
    def step(self,obs):
        return {"actions":{"x":np.zeros((len(obs["state.fake"]),8,1))}}

def test_horizon_counts_low_level_steps_and_no_extra_episode():
    envs=[Env(),Env()]
    rows=rollout_batch(Model(),envs,[10,11,12],10)
    assert len(rows)==3 and [r["seed"] for r in rows]==[10,11,12]
    assert all(r["steps"]==10 and r["queries"]==2 and r["end_reason"]=="horizon" for r in rows)
    assert sorted(sum([e.counts for e in envs],[]))==[10,10,10]

def test_transient_success_inside_chunk_and_early_truncation():
    rows=rollout_batch(Model(),[Env(success_step=3),Env(truncated_step=2)],[1,2],10)
    assert rows[0]["success"] and rows[0]["steps"]==3
    assert not rows[1]["success"] and rows[1]["steps"]==2 and rows[1]["end_reason"]=="truncated"

def test_seed_and_horizon_independent_of_shard_and_task_selection():
    registry={"atomic_seen":["A","B"],"composite_seen":["C"],"composite_unseen":["D"]}
    horizons={"A":450,"B":600,"C":1500,"D":2400}
    plan=evaluation_plan(Args(),registry,horizons.__getitem__)
    assert [p["horizon"] for p in plan]==[450,600,1500,2400]
    shard=evaluation_plan(Args(num_shards=2,shard_index=1),registry,horizons.__getitem__)
    single=evaluation_plan(Args(env_name="robocasa/B"),registry,horizons.__getitem__)
    assert single[0]==shard[0]==plan[1]
    over=evaluation_plan(Args(env_name="B",max_episode_steps=500),registry,horizons.__getitem__)
    assert over[0]["horizon"]==500 and over[0]["official_horizon"]==600

def test_summary_is_episode_weighted():
    result=summarize([dict(group="a",episodes=900,successes=900),
                      dict(group="b",episodes=800,successes=0),
                      dict(group="c",episodes=800,successes=0)])
    assert result["success_rate"]==.36
