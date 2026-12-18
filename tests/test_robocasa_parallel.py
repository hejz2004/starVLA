import threading
from types import SimpleNamespace
import numpy as np
import pytest
from examples.simBenchmarks.Robocasa_365.eval_files.parallel_eval import (
    OwnedEnv, noise_seed, valid_records, record_path, atomic_json, claim)


class Env:
    def __init__(self, calls, barrier=None):
        self.calls, self.barrier, self.steps = calls, barrier, 0
        self.owner = threading.get_ident()
        self.unwrapped = SimpleNamespace(env=SimpleNamespace(
            sim=SimpleNamespace(data=SimpleNamespace(qpos=np.zeros(2), qvel=np.zeros(2)))))
        self.check("create")
    def check(self, op):
        assert threading.get_ident() == self.owner
        self.calls.append(op)
    def reset(self, seed):
        self.check("reset")
        self.steps = 0
        return {"seed": seed}, {}
    def step(self, action):
        self.check("step")
        if self.barrier:
            self.barrier.wait(timeout=3)
        self.steps += 1
        return {"step": self.steps}, 0, False, False, {"success": action == 1}
    def close(self):
        self.check("close")


def test_owner_thread_lifetime_and_success():
    calls = []
    env = OwnedEnv(lambda: Env(calls))
    obs, digest = env.reset(7)
    assert obs == {"seed":7} and len(digest) == 64
    out = env.advance([0,1,0],10).result()
    assert out[1:5] == (2,True,True,"success")
    env.close()
    assert calls == ["create","reset","step","step","close"]


def test_environments_really_overlap():
    barrier = threading.Barrier(2)
    envs = [OwnedEnv(lambda: Env([], barrier)) for _ in range(2)]
    try:
        futures = [e.advance([0],1) for e in envs]
        assert all(f.result()[4] == "horizon" for f in futures)
    finally:
        for e in envs:e.close()


def test_exact_partial_chunk():
    env = OwnedEnv(lambda: Env([]))
    try:
        assert env.advance([0]*8,3).result()[1:5] == (3,True,False,"horizon")
    finally:env.close()


def test_seed_identity_and_step():
    assert noise_seed(7,0) == noise_seed(7,0)
    assert len({noise_seed(s,t) for s in range(10) for t in [0,8,16]}) == 30


def test_claim_is_exclusive(tmp_path):
    for d in ["pending","running"]:(tmp_path/"queue"/d).mkdir(parents=True)
    atomic_json(tmp_path/"queue/pending/000-task.json",{"task":"x"})
    path, item = claim(tmp_path,0)
    assert item == {"task":"x"} and path.exists()
    assert claim(tmp_path,1) == (None,None)


def test_resume_validates_record_identity(tmp_path):
    task = dict(task="x",seeds=[7,8],horizon=10)
    row = dict(task="x",index=0,seed=7,steps=10,success=False,run_hash="hash")
    atomic_json(record_path(tmp_path,"x",0),row)
    assert valid_records(tmp_path,task,"hash") == [row]
    with pytest.raises(ValueError):valid_records(tmp_path,task,"different")
    row["seed"] = 8
    atomic_json(record_path(tmp_path,"x",0),row)
    with pytest.raises(ValueError):valid_records(tmp_path,task,"hash")


def test_flow_noise_independent_of_batch_and_global_rng():
    import torch
    from starVLA.model.modules.action_model.LayerwiseFM_ActionHeader import LayerwiseFlowmatchingActionHead
    head = SimpleNamespace(action_horizon=16, action_dim=12,
        num_inference_timesteps=1, num_timestep_buckets=1000, state_encoder=None,
        action_encoder=lambda actions,t: actions, config=SimpleNamespace(add_pos_embed=False),
        future_tokens=SimpleNamespace(weight=torch.zeros(0,12)),
        model=lambda hidden_states,**kw: torch.zeros_like(hidden_states),
        _decode_action_tokens=lambda values,h: values[:,-h:])
    predict = LayerwiseFlowmatchingActionHead.predict_action
    state = torch.random.get_rng_state().clone()
    batch = predict(head,[torch.zeros(2,1,12)],inference_seeds=[31,32])
    single = predict(head,[torch.zeros(1,1,12)],inference_seeds=[32])
    assert torch.equal(batch[1],single[0])
    assert torch.equal(state,torch.random.get_rng_state())
    with pytest.raises(ValueError):
        predict(head,[torch.zeros(2,1,12)],inference_seeds=[31])


def test_episode_windows_and_resume_skip_completed(tmp_path, monkeypatch):
    import sys
    import types
    from examples.simBenchmarks.Robocasa_365.eval_files.parallel_eval import run_task
    class WindowEnv(Env):
        def reset(self,seed):
            self.check("reset")
            return {"state.test":np.zeros(1)},{}
        def step(self,action):
            self.check("step")
            return {"state.test":np.zeros(1)},0,False,False,{"success":False}
    gym = types.ModuleType("gymnasium")
    calls=[]
    gym.make=lambda *a,**kw:WindowEnv(calls)
    for name in ["robocasa","robocasa.wrappers","robocasa.wrappers.gym_wrapper"]:
        monkeypatch.setitem(sys.modules,name,types.ModuleType(name))
    monkeypatch.setitem(sys.modules,"gymnasium",gym)
    class Model:
        def step(self,obs,**kw):
            return {"actions":{"action":np.zeros((len(kw["inference_seeds"]),8,1))}}
    task=dict(task="x",group="atomic_seen",seeds=[7,8,9,10],horizon=3,
              episode_indices=[1,3],item_id="x-window")
    manifest={"run_hash":"hash"}
    result=run_task(tmp_path,task,manifest,Model(),2)
    assert [row["index"] for row in result["rollouts"]] == [1,3]
    assert all(row["steps"]==3 for row in result["rollouts"])
    count=len(calls)
    again=run_task(tmp_path,task,manifest,Model(),2)
    assert len(calls)==count and again["rollouts"]==result["rollouts"]
