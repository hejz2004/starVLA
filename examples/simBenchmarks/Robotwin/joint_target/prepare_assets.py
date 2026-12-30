from pathlib import Path
import os,json,numpy as np,h5py
R=Path(os.environ['ROBOTWIN_RUN_ROOT']).resolve()
from starVLA.dataloader.robotwin_hdf5 import prepare_assets
from starVLA.dataloader.umi_normalization import content_fingerprint
source=str(Path(os.environ['ROBOTWIN_DATA_ROOT']).resolve())
p=R/'assets/index.json'
idx=json.loads(p.read_text()) if p.exists() else prepare_assets(source,p)
if idx['source_root'] != source:
 raise ValueError('Use a new ROBOTWIN_RUN_ROOT for a different dataset')
lo=np.full(14,np.inf);hi=-lo;tasks={}
for r in idx['episodes']:
 with h5py.File(Path(source)/r['path'],'r') as f:
  x=np.asarray(f['joint_action/vector'][1:],dtype=np.float32)
  assert x.shape==(r['frames']-1,14) and np.isfinite(x).all()
  lo=np.minimum(lo,x.min(0));hi=np.maximum(hi,x.max(0))
 tasks[r['task']]=tasks.get(r['task'],0)+r['frames']-1
paired=dict(index_fingerprint=idx['fingerprint'],task_windows=tasks,statistics=dict(state=idx['statistics']['state'],abs_joint_target=dict(normalization='joint_min_max_gripper_binary_v1',min=lo.tolist(),max=hi.tolist(),gripper_indices=[6,13],binary_threshold=0.5,fit_population='all future joint targets, frames1..N-1; terminal repetition leaves extrema unchanged')))
paired['fingerprint']=content_fingerprint(paired)
(R/'assets/paired.json').write_text(json.dumps(paired,indent=2)+'\n')
from padded_joint_data import TerminalPaddedJointDataset,TaskBalancedSampler
from action_contract import JOINTS
D=TerminalPaddedJointDataset(p,R/'assets/paired.json',source_root=source,image_size=(224,224),max_open_files=8,include_state=False,return_metadata=True)
start=0;seen=set()
for r in D.records:
 if r['task'] not in seen:
  for i in [start,start+r['windows']-1]:
   s=D[i];assert s['action'].shape==(50,14) and len(s['image'])==3 and 'state' not in s
   raw=D.raw(i)[1];back=D.normalizer.inverse(s['action']);np.testing.assert_allclose(back[:,JOINTS],raw[:,JOINTS],atol=1e-6)
  seen.add(r['task'])
 start+=r['windows']
S=TaskBalancedSampler(D);a=np.array(list(S));S.set_epoch(1);b=np.array(list(S));assert not np.array_equal(a,b)
assert len(seen)==50 and len(D.records)==2500 and len(S)%128==0
D.close()
(R/'assets/VALIDATED.json').write_text(json.dumps(dict(tasks=50,episodes=2500,windows=len(D),sampler_epoch_samples=len(S),sampler_epoch_steps=len(S)//128,epoch_stream_changes=True,task_balanced=True,image_tasks_checked=len(seen),joint_roundtrip_atol=1e-6),indent=2)+'\n')
print('ASSETS VALIDATED',len(D),flush=True)
