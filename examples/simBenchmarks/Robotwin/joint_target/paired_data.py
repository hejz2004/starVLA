"""Paired native QwenPI experiment: identical observations, two future labels.

No simulator or GT replay is involved. Accelerate is the only distributed
sharder. Both runs consume the same deterministic task-balanced index stream.
"""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler
from starVLA.dataloader.robotwin_hdf5 import (
    RobotwinHDF5Dataset, CAMERAS, HORIZON, decode_image as legacy_decode_image, read_poses,
    prepare_assets, _atomic_json, collate_fn,
)
from starVLA.dataloader.umi_pose import actions_to_current_frame, actions_to_world_frame
from starVLA.dataloader.umi_normalization import content_fingerprint

TASKS = ['adjust_bottle', 'beat_block_hammer', 'blocks_ranking_rgb', 'blocks_ranking_size', 'click_alarmclock', 'click_bell', 'dump_bin_bigbin', 'grab_roller', 'handover_block', 'handover_mic', 'hanging_mug', 'lift_pot', 'move_can_pot', 'move_pillbottle_pad', 'move_playingcard_away', 'move_stapler_pad', 'open_laptop', 'open_microwave', 'pick_diverse_bottles', 'pick_dual_bottles', 'place_a2b_left', 'place_a2b_right', 'place_bread_basket', 'place_bread_skillet', 'place_burger_fries', 'place_can_basket', 'place_cans_plasticbox', 'place_container_plate', 'place_dual_shoes', 'place_empty_cup', 'place_fan', 'place_mouse_pad', 'place_object_basket', 'place_object_scale', 'place_object_stand', 'place_phone_stand', 'place_shoe', 'press_stapler', 'put_bottles_dustbin', 'put_object_cabinet', 'rotate_qrcode', 'scan_object', 'shake_bottle', 'shake_bottle_horizontally', 'stack_blocks_three', 'stack_blocks_two', 'stack_bowls_three', 'stack_bowls_two', 'stamp_seal', 'turn_switch']
MODES = ('abs_joint_target', 'relative_eef_actual')


from action_contract import JointMinMaxBinaryGripper


def decode_image(value, encoding, image_size=None):
    import cv2
    from PIL import Image
    image=legacy_decode_image(value,encoding,None)
    if image_size:
        image=Image.fromarray(cv2.resize(np.asarray(image),tuple(image_size),interpolation=cv2.INTER_AREA))
    return image


class Normalizer:
    def __init__(self, statistics):
        self.statistics=statistics
        a=statistics['action']
        assert a['normalization']=='joint_min_max_gripper_binary_v1'
        assert a['gripper_indices']==[6,13] and a['binary_threshold']==0.5
        self.action=JointMinMaxBinaryGripper(a['min'],a['max'])
    def apply(self,values,name):
        assert name=='action', 'This recipe does not feed model state'
        return self.action.encode(values)
    def inverse(self,values,name='action'):
        assert name=='action'
        return self.action.decode(values)


class PairedDataset(RobotwinHDF5Dataset):
    def __init__(self, assets_path, paired_path, mode, **kwargs):
        super().__init__(assets_path, **kwargs)
        assert mode == "abs_joint_target"
        self.mode = mode
        self.paired = json.loads(Path(paired_path).read_text())
        assert self.paired['fingerprint'] == content_fingerprint({k:v for k,v in self.paired.items() if k!='fingerprint'})
        assert self.paired['index_fingerprint'] == self.assets['fingerprint']
        self.normalizer = Normalizer({'state':self.paired['statistics']['state'],
                                     'action':self.paired['statistics'][mode]})

    def set_epoch(self, epoch):
        # Accelerate 1.5.2 falls back to dataset.set_epoch for BatchSamplerShard.
        sampler = getattr(self, "_epoch_sampler", None)
        if sampler is not None:
            sampler.set_epoch(epoch)

    def raw(self, index):
        ep, t = self.locate(index)
        h5, poses = self._episode(ep)
        joint = np.asarray(h5['joint_action/vector'][t:t+HORIZON+1], dtype=np.float32)
        assert joint.shape == (HORIZON+1,14)
        state, future = poses[t:t+1].copy(), poses[t+1:t+1+HORIZON].copy()
        state[:,[7,15]], future[:,[7,15]] = joint[:1,[6,13]], joint[1:,[6,13]]
        action = joint[1:] if self.mode == MODES[0] else actions_to_current_frame(state, future)
        return state, action

    def __getitem__(self, index):
        ep, t = self.locate(index)
        h5, _ = self._episode(ep)
        state, action = self.raw(index)
        record = self.records[ep]
        sample = dict(image=[decode_image(h5[f'observation/{cam}/rgb'][t], self.assets['image_encoding'],
                                         self.image_size) for cam in CAMERAS],
                      lang=record['instructions'][np.random.randint(len(record['instructions']))],
                      robot_tag='robotwin_paired', action=self.normalizer.apply(action,'action'),
                      input_modality='images_language_only')
        if self.return_metadata:
            sample['robotwin_metadata'] = dict(task=record['task'], episode=record['episode'], anchor=t,
                                              targets=list(range(t+1,t+17)))
        return sample

    def save_dataset_statistics(self, path):
        _atomic_json(path, {'robotwin_paired':dict(self.normalizer.statistics, meta=dict(
            mode=self.mode, horizon=HORIZON, future_offset=1,
            index_fingerprint=self.assets['fingerprint'], paired_fingerprint=self.paired['fingerprint'],
            image_size=list(self.image_size), image_encoding=self.assets['image_encoding'],
            quaternion_order='xyzw', include_state=False, task_balanced=True,
            action_contract_version='robotwin_absjoint_minmax_binary_v1', image_resize='cv2.INTER_AREA',
            gripper='absolute binary threshold0.5'))})


class TaskBalancedSampler(Sampler):
    def __init__(self, dataset, seed=42):
        self.seed, self.epoch = int(seed), 0
        self.pools = {}
        start = 0
        for record in dataset.records:
            self.pools.setdefault(record['task'], []).append(np.arange(start, start+record['windows']))
            start += record['windows']
        self.pools = {k:np.concatenate(v) for k,v in sorted(self.pools.items())}
        # Round to a multiple of both the 128-sample batch and the task count.
        quantum = int(np.lcm(128, len(self.pools)))
        self.length = ((len(dataset)+quantum-1)//quantum)*quantum

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.length

    def __iter__(self):
        rng = np.random.default_rng(self.seed+self.epoch)
        indices = np.concatenate([rng.choice(pool, size=self.length//len(self.pools), replace=True)
                                  for pool in self.pools.values()])
        rng.shuffle(indices)
        return iter(indices.tolist())


def build_dataloader(cfg, dataset_py=None):
    import torch.distributed as dist
    data = cfg.datasets.vla_data
    dataset = PairedDataset(data.assets_path, data.paired_path, data.action_pose_repr,
                            source_root=data.data_root_dir, image_size=tuple(data.image_size),
                            max_open_files=int(data.max_open_files),return_metadata=True)
    assert not cfg.framework.action_model.use_state and not data.include_state
    assert int(cfg.framework.action_model.action_dim) == (14 if dataset.mode == MODES[0] else 16)
    assert int(cfg.framework.action_model.state_dim) == HORIZON == int(cfg.framework.action_model.action_horizon) == 16
    dataset._epoch_sampler = TaskBalancedSampler(dataset, int(cfg.seed))
    options = dict(batch_size=int(data.per_device_batch_size), sampler=dataset._epoch_sampler,
                   generator=torch.Generator().manual_seed(int(cfg.seed)), num_workers=int(data.num_workers),
                   pin_memory=False, drop_last=True, collate_fn=collate_fn)
    if options['num_workers']:
        options.update(persistent_workers=True, prefetch_factor=2, multiprocessing_context='spawn')
    loader = DataLoader(dataset, **options)
    if not dist.is_initialized() or dist.get_rank()==0:
        dataset.save_dataset_statistics(Path(cfg.output_dir)/'dataset_statistics.json')
    return loader
