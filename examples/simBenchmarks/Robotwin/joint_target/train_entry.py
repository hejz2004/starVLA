"""Paired all-task RoboTwin training, with runtime contract and state-only retention."""
from pathlib import Path
import sys,json,os,re,shutil,time,math

def main():
 import torch,numpy as np
 from omegaconf import OmegaConf
 from accelerate.utils import set_seed
 import importlib.metadata
 R=Path(os.environ['ROBOTWIN_RUN_ROOT']).resolve()
 from starVLA.training import train_starvla as T
 from padded_joint_data import build_dataloader
 cfg=OmegaConf.load(sys.argv[1])
 OmegaConf.resolve(cfg)
 cfg=T.apply_config_compat(cfg);cfg.config_yaml=sys.argv[1]
 assert importlib.metadata.version('swanlab')=='0.10.5'
 assert T.accelerator.num_processes==cfg.experiment.world_size==8
 assert cfg.trainer.max_train_steps==150000 and cfg.trainer.save_interval==15000
 assert cfg.datasets.vla_data.per_device_batch_size==16 and cfg.trainer.gradient_accumulation_steps==1
 assert not cfg.trainer.gradient_checkpointing and not cfg.framework.qwenvl.gradient_checkpointing
 assert not cfg.trainer.is_resume and cfg.trainer.pretrained_checkpoint is None
 assert cfg.framework.action_model.action_horizon==50 and cfg.framework.action_model.action_dim==14
 assert cfg.trainer.keep_latest_state_only and cfg.trainer.keep_last_checkpoints==0
 rank=T.accelerator.process_index;out=Path(cfg.run_root_dir)/cfg.run_id;out.mkdir(parents=True,exist_ok=True)
 def publish(path,x):
  temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');temp.replace(path)
 set_seed(int(cfg.seed));T.build_dataloader=build_dataloader
 original_build=T.build_framework
 def build(c):
  m=original_build(c);v=m.qwen_vl_interface.model;vision=v.model.visual
  assert not any(getattr(x,'gradient_checkpointing',False) for x in m.modules())
  assert m.action_model.state_encoder is None
  assert isinstance(m.action_model.decoder_input_norm,torch.nn.LayerNorm)
  assert m.action_model.model.config.cross_condition_norm=='layer_norm'
  audit=dict(architecture=str(c.framework.name),gc=False,use_state=False,horizon=50,action_dim=14,norms='layer_norm',total_parameters=sum(p.numel() for p in m.parameters()))
  if c.framework.name=='DualStreamPI':
   assert vision.dual_stream_interaction_indexes==[5,11,17,23]
   assert tuple(vision.shared_init.shape)==(64,1024)
   assert vision.config.batch_vision_attention
   added=vision.shared_init.numel()+sum(p.numel() for p in vision.interaction_stages.parameters());assert added==117653504
   for stage in vision.interaction_stages.values():
    assert stage.fusion_mode=='cross_attention_ffn'
    for attr in ['o3','patch_ffn_fc2']:
     lin=getattr(stage,attr);assert 0.9e-4<lin.weight.float().std().item()<1.1e-4 and lin.bias.count_nonzero()==0
   audit.update(shared_tokens=64,interaction_layers=[5,11,17,23],extra_parameters=added)
  publish(out/f'architecture-rank{rank}.json',audit)
  return m
 T.build_framework=build
 original_step=T.VLATrainer._train_step
 def step(self,batch,*args,**kwargs):
  if self.completed_steps==0:
   assert len(batch)==16 and self._calculate_total_batch_size()==cfg.experiment.global_batch==128
   assert self.model.gradient_accumulation_steps()==1
   for x in batch:
    assert x['action'].shape==(50,14) and len(x['image'])==3 and 'state' not in x
   assert not any(getattr(x,'gradient_checkpointing',False) for x in self.model.modules())
   publish(out/f'training-mode-rank{rank}.json',dict(world_size=8,per_device_bs=16,global_batch=128,ga=1,gc=False,task_count=50,no_state=True,both_norms=True))
  result=original_step(self,batch,*args,**kwargs)
  assert all(math.isfinite(float(v)) for v in result.values())
  # A global mean is comparable across the two models; retain local rank values too.
  local=float(result['action_dit_loss']);z=torch.tensor(local,device=self.accelerator.device)
  torch.distributed.all_reduce(z);result['action_dit_loss']=z.item()/self.accelerator.num_processes
  if self.completed_steps<3 or (self.completed_steps+1)%100==0:
   publish(out/f'progress-rank{rank}.json',dict(step=self.completed_steps+1,time=time.time(),local_loss=local,global_loss=result['action_dit_loss'],peak_memory_gib=torch.cuda.max_memory_allocated()/2**30))
  return result
 T.VLATrainer._train_step=step
 def prune(self):
  # Called on rank0 only AFTER all 8 ranks finish save_state and flat weights.
  parent=Path(self.checkpoint_dir);latest=parent/f'steps_{self.completed_steps}'
  assert latest.is_dir() and not latest.is_symlink()
  optim=list(latest.rglob('*optim_states.pt'));rng=list(latest.glob('random_states_*.pkl'))
  assert len(optim)==8 and len(rng)==8,(len(optim),len(rng))
  assert (latest/'scheduler.bin').is_file() and list(latest.glob('custom_checkpoint_*.pkl'))
  flat=parent/f'steps_{self.completed_steps}_pytorch_model.pt';assert flat.stat().st_size>1000000
  assert all(p.stat().st_size>0 for p in optim+rng)
  publish(latest/'COMPLETE.json',dict(step=self.completed_steps,world_size=8,optimizer_shards=8,rng_states=8,flat_weights=str(flat),time=time.time()))
  removed=[]
  for old in parent.iterdir():
   match=re.fullmatch(r'steps_(\d+)',old.name)
   if match and int(match[1])<self.completed_steps and old.is_dir() and not old.is_symlink():
    shutil.rmtree(old);removed.append(old.name)
  with (out/'state_retention.jsonl').open('a') as f:f.write(json.dumps(dict(latest=str(latest),removed_states=removed,flat_weights_preserved=True))+'\n')
  OmegaConf.save(cfg,out/'config.yaml',resolve=True)
 T.VLATrainer._prune_old_checkpoints=prune
 original_save=T.VLATrainer._save_checkpoint
 def save(self):
  # Atomic mkdir provides a cross-node lock even on NFS mounts with nolock.
  lock=R/'checkpoint-save.lock';owned=False
  if rank==0:
   deadline=time.time()+1200
   while True:
    try:lock.mkdir();owned=True;break
    except FileExistsError:
     if time.time()>deadline:raise TimeoutError('Checkpoint writer lock exceeds 20 minutes')
     time.sleep(2)
   publish(lock/'owner.json',dict(run_id=str(cfg.run_id),step=self.completed_steps,time=time.time()))
  try:
   self.accelerator.wait_for_everyone()
   if rank==0:
    params=sum(p.numel() for p in self.accelerator.unwrap_model(self.model).parameters())
    assert shutil.disk_usage(R).free>params*16+2**30, 'Insufficient flash storage for atomic state replacement'
   self.accelerator.wait_for_everyone()
   original_save(self)
   self.accelerator.wait_for_everyone()
  finally:
   if owned:shutil.rmtree(lock)
 T.VLATrainer._save_checkpoint=save
 T.main(cfg)
 if rank==0:
  OmegaConf.save(cfg,out/'config.yaml',resolve=True)
  publish(out/'TRAINING_COMPLETE.json',dict(steps=150000,world_size=8,global_batch=128,state_retention='latest only',checkpoint_interval=15000))
if __name__=='__main__':main()
