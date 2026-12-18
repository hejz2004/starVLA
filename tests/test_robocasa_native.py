import json
import numpy as np
import pytest
import torch
from PIL import Image
from starVLA.dataloader.robocasa_native import (
    normalize_action, decode_action, action_to_gym, normalize_state, RoboCasaNativeDataset, ACTION_ORDER)
from starVLA.training.trainer_utils.group_cosine import cosine_per_group

def test_native_roundtrip_and_binary_threshold():
    raw=np.array([[.2,.3,.4,.5,-1,.6,.7,.8,.9,-.3,-.6,1]],np.float32)
    stats={"min":[-1]*12,"max":[1]*12}
    norm=normalize_action(raw,stats)
    assert norm[0,6]==1 and norm[0,11]==0
    decoded=decode_action(norm,stats)
    np.testing.assert_allclose(decoded[0,:6],raw[0,5:11],atol=1e-7)
    np.testing.assert_allclose(decoded[0,7:11],raw[0,:4],atol=1e-7)
    gym=action_to_gym(decoded[0])
    assert gym["action.gripper_close"]==1 and gym["action.control_mode"]==0
    norm[0,6]=.49;norm[0,11]=.51
    decoded=decode_action(norm,stats)
    assert decoded[0,6]==0 and decoded[0,11]==1

def test_constant_state_dimension_and_finite_scaling():
    s=normalize_state(np.array([3.,5.,7.]),{"min":[3.,1.,3.],"max":[3.,9.,11.]})
    np.testing.assert_allclose(s,[0.,0.,0.])
    assert np.isfinite(s).all()

def test_episode_boundaries_temporal_alignment_and_camera_offsets(tmp_path):
    cache=tmp_path/"cache"/"task";cache.mkdir(parents=True)
    n=40
    raw=np.zeros((n,12),np.float32);raw[:,5]=np.arange(n)/100
    raw[:,4]=-1;raw[:,11]=1
    state=np.zeros((n,16),np.float32);state[:,0]=np.arange(n)/100
    for key,arr in {"action":raw,"state":state,"timestamp":np.tile(np.arange(20)/20,2),
                    "instruction":np.repeat([0,1],20)}.items():np.save(cache/(key+".npy"),arr)
    eps=[]
    for i in range(2):
        eps.append({"start":i*20,"windows":5,"videos":[{"path":str(c),"from_timestamp":100*i+c} for c in range(3)]})
    stats={"action":{"min":[-1]*12,"max":[1]*12},"proprio":{"min":[-1]*16,"max":[1]*16}}
    a={"contract":{"name":"robocasa365-native-v1","action_horizon":16},"source_root":str(tmp_path),
       "cache_root":str(tmp_path/"cache"),"tasks":[{"name":"task","episodes":eps,"instructions":{"0":"first","1":"second"}}],
       "statistics":stats,"summary":{"windows":10}}
    path=tmp_path/"manifest.json";path.write_text(json.dumps(a))
    ds=RoboCasaNativeDataset(path)
    seen=[]
    def image(path,t):
        seen.append((path,t));return Image.new("RGB",(224,224))
    ds.read_image=image
    sample=ds.get_at(0,1,4)
    np.testing.assert_allclose(sample["action"][:,0],np.arange(24,40)/100,atol=1e-7)
    np.testing.assert_allclose(sample["state"][0,0],.24,atol=1e-7)
    assert sample["lang"]=="second"
    assert seen==[("0",100.2),("1",101.2),("2",102.2)]
    with pytest.raises(IndexError):ds.get_at(0,1,5)

def test_absolute_lr_floor_each_group():
    params=[torch.nn.Parameter(torch.zeros(1)) for _ in range(2)]
    opt=torch.optim.AdamW([{"params":[params[0]],"lr":1e-5},{"params":[params[1]],"lr":1e-4}])
    sch=cosine_per_group(opt,5000,100000,1e-6)
    for step,expected in [(0,[0,0]),(5000,[1e-5,1e-4]),(100000,[1e-6,1e-6])]:
        actual=[p*f(step) for p,f in zip(sch.base_lrs,sch.lr_lambdas)]
        np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-12)


def test_server_uses_checkpoint_native_normalization(monkeypatch):
    from deployment.model_server import policy_norm_processor as mod
    stats={"action":{"min":[-1]*12,"max":[1]*12},
           "proprio":{"min":[-1]*16,"max":[1]*16},
           "action_contract":{"name":"robocasa365-native-v1","action_horizon":16}}
    monkeypatch.setattr(mod,"read_mode_config",lambda _: ({},{"robocasa365_native":stats}))
    proc=mod.PolicyNormProcessor("unused.pt")
    x=np.zeros((16,12),np.float32);x[:,6]=.9;x[:,11]=.1
    result=proc.unapply_actions(x)
    assert (result[:,6]==1).all() and (result[:,11]==0).all()
    assert proc.action_contract["action_horizon"]==16
    assert proc.action_representation=="native_controller_commands"
