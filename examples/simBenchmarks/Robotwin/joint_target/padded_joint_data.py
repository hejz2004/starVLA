"""Candidate dataset view matching official absolute-action terminal padding.

Wraps the frozen dataset for source identity checks, decoding and normalization.
It leaves original assets/code untouched. No GPU work or training is launched.
"""
import copy,json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from paired_data import PairedDataset,TaskBalancedSampler,decode_image,CAMERAS,TASKS
from starVLA.dataloader.robotwin_hdf5 import collate_fn
from starVLA.dataloader.umi_normalization import content_fingerprint

HORIZON=50

class TerminalPaddedJointDataset(Dataset):
    def __init__(self,assets_path,paired_path,**kwargs):
        if kwargs.get('include_state',False):
            raise ValueError('Terminal-padding candidate is explicitly images and language only')
        self.base=PairedDataset(assets_path,paired_path,'abs_joint_target',**kwargs)
        self.mode='abs_joint_target'
        self.records=copy.deepcopy(self.base.records)
        for record in self.records:record['windows']=record['frames']-1
        self.ends=np.cumsum([r['windows'] for r in self.records],dtype=np.int64)
        self.normalizer=self.base.normalizer
        self.sampling_contract=dict(version='robotwin_absjoint_terminal_padding_h50_v1',
            source_index_fingerprint=self.base.assets['fingerprint'],
            source_paired_fingerprint=self.base.paired['fingerprint'],
            image_anchors='0..N-2 inclusive',future_offset=1,horizon=HORIZON,
            future_indices='min(anchor+1+offset,N-1) for offset0..49',
            padding='repeat final absolute action, including absolute gripper',
            padding_loss='all50 targets included; no padding mask',
            windows=int(self.ends[-1]))
        self.sampling_contract['fingerprint']=content_fingerprint(self.sampling_contract)
    def __len__(self):return int(self.ends[-1])
    def locate(self,index):
        if not 0<=index<len(self):raise IndexError(index)
        ep=int(np.searchsorted(self.ends,index,side='right'))
        return ep,int(index-(self.ends[ep-1] if ep else 0))
    def set_epoch(self,epoch):
        sampler=getattr(self,'_epoch_sampler',None)
        if sampler is not None:sampler.set_epoch(epoch)
    def close(self):self.base.close()
    def target_indices(self,index):
        ep,t=self.locate(index)
        return np.minimum(t+1+np.arange(HORIZON),self.records[ep]['frames']-1)
    def raw(self,index):
        ep,t=self.locate(index);h,poses=self.base._episode(ep)
        # h5py fancy indexing requires unique indices; repeat only after reading.
        joint=np.asarray(h['joint_action/vector'][t:t+HORIZON+1],dtype=np.float32)
        target=joint[np.minimum(np.arange(1,HORIZON+1),len(joint)-1)].copy()
        state=poses[t:t+1].copy();state[:,[7,15]]=joint[:1,[6,13]]
        return state,target
    def __getitem__(self,index):
        ep,t=self.locate(index);h,_=self.base._episode(ep);_,action=self.raw(index);record=self.records[ep]
        sample=dict(image=[decode_image(h[f'observation/{cam}/rgb'][t],self.base.assets['image_encoding'],self.base.image_size) for cam in CAMERAS],
            lang=record['instructions'][np.random.randint(len(record['instructions']))],
            robot_tag='robotwin_paired',action=self.normalizer.apply(action,'action'),input_modality='images_language_only')
        if self.base.return_metadata:
            sample['robotwin_metadata']=dict(task=record['task'],episode=record['episode'],anchor=t,targets=self.target_indices(index).tolist(),terminal_padding=bool(t+HORIZON>=record['frames']))
        return sample
    def save_dataset_statistics(self,path):
        meta=dict(mode='abs_joint_target',horizon=HORIZON,future_offset=1,
            index_fingerprint=self.sampling_contract['fingerprint'],
            source_index_fingerprint=self.base.assets['fingerprint'],paired_fingerprint=self.base.paired['fingerprint'],
            image_size=list(self.base.image_size),image_encoding=self.base.assets['image_encoding'],
            quaternion_order='xyzw',include_state=False,task_balanced=True,
            action_contract_version='robotwin_absjoint_minmax_binary_h50_v1',
            image_resize='cv2.INTER_AREA',gripper='absolute binary threshold0.5',sampling_contract=self.sampling_contract)
        Path(path).write_text(json.dumps({'robotwin_paired':dict(self.normalizer.statistics,meta=meta)},indent=2)+'\n')


def build_dataloader(cfg,dataset_py=None):
    """Keep the baseline sampling and batching; change only terminal windows."""
    import torch.distributed as dist
    data=cfg.datasets.vla_data
    assert data.action_pose_repr=='abs_joint_target'
    assert data.terminal_padding=='repeat_last_absolute_action'
    assert not data.include_state and not cfg.framework.action_model.use_state
    assert int(cfg.framework.action_model.action_dim)==14
    assert int(cfg.framework.action_model.state_dim)==16  # unused: state encoder absent
    assert HORIZON==int(cfg.framework.action_model.action_horizon)==50
    dataset=TerminalPaddedJointDataset(data.assets_path,data.paired_path,
        source_root=data.data_root_dir,image_size=tuple(data.image_size),
        max_open_files=int(data.max_open_files),include_state=False,return_metadata=True)
    dataset._epoch_sampler=TaskBalancedSampler(dataset,int(cfg.seed))
    options=dict(batch_size=int(data.per_device_batch_size),sampler=dataset._epoch_sampler,
        generator=torch.Generator().manual_seed(int(cfg.seed)),num_workers=int(data.num_workers),
        pin_memory=False,drop_last=True,collate_fn=collate_fn)
    if options['num_workers']:
        options.update(persistent_workers=True,prefetch_factor=2,multiprocessing_context='spawn')
    loader=DataLoader(dataset,**options)
    if not dist.is_initialized() or dist.get_rank()==0:
        dataset.save_dataset_statistics(Path(cfg.output_dir)/'dataset_statistics.json')
    return loader
