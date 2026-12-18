"""Regression: worker epoch propagation and strict-resume sample position."""
import json
from pathlib import Path
import pytest
import torch
from omegaconf import OmegaConf
from accelerate.data_loader import prepare_data_loader
import starVLA.dataloader.robocasa_native as native

class SamplingProbe(native.RoboCasaNativeDataset):
    def get_at(self, task_idx, episode_idx, offset):
        return (task_idx, episode_idx, offset)
    def __getitem__(self, index):
        if not hasattr(self, "visited"): self.visited=[]
        self.visited.append(int(index))
        return (int(index), self.epoch, *super().__getitem__(index))

@pytest.fixture
def config(tmp_path, monkeypatch):
    asset=dict(source_root=str(tmp_path),cache_root=str(tmp_path),
        contract=dict(name=native.MINMAX_CONTRACT,action_horizon=50,include_state=False,state_dim=0),
        statistics={},summary=dict(windows=1024),
        tasks=[dict(name="a",episodes=[dict(windows=10000)]),
               dict(name="b",episodes=[dict(windows=20000)])])
    p=tmp_path/"manifest.json";p.write_text(json.dumps(asset))
    monkeypatch.setattr(native,"RoboCasaNativeDataset",SamplingProbe)
    return OmegaConf.create(dict(seed=42,output_dir=str(tmp_path),
        datasets=dict(vla_data=dict(assets_path=str(p),data_root_dir=str(tmp_path),
            include_state=False,num_workers=4,per_device_batch_size=16,prefetch_factor=2)),
        framework=dict(action_model=dict(action_horizon=50,use_state=False,state_dim=0))))

def prepare(cfg, rank=0, world=1):
    loader=native.make_robocasa_dataloader(cfg)
    return prepare_data_loader(loader,device=torch.device("cpu"),num_processes=world,
                               process_index=rank,put_on_device=False,rng_types=[])

def rows(loader, epoch):
    loader.set_epoch(epoch)
    return [row for batch in loader for row in batch]

def test_epoch_propagates_to_workers_and_remaps_samples(config):
    loader=prepare(config)
    assert loader.num_workers==4 and not loader.persistent_workers
    first,second=rows(loader,0),rows(loader,1)
    assert {r[1] for r in first}=={0}
    assert {r[1] for r in second}=={1}
    a,b={r[0]:r[2:] for r in first},{r[0]:r[2:] for r in second}
    assert a.keys()==b.keys()
    assert sum(a[i]!=b[i] for i in a)>1000
    assert [r[0] for r in first]!=[r[0] for r in second]

@pytest.mark.parametrize("workers",[0,4])
def test_explicit_nonpersistent_config(config,workers):
    config.datasets.vla_data.num_workers=workers
    config.datasets.vla_data.persistent_workers=False
    loader=native.make_robocasa_dataloader(config)
    assert loader.num_workers==workers and not loader.persistent_workers

@pytest.mark.parametrize("rank",[0,1])
def test_resume_matches_sharded_suffix_and_next_epoch_without_decoding_prefix(config,rank):
    config.datasets.vla_data.num_workers=0
    original=prepare(config,rank,world=2)
    expected=rows(original,0)
    expected_next=rows(original,1)
    restored=prepare(config,rank,world=2)
    skipped=5
    resumed=native.resume_robocasa_loader(restored,skipped,epoch=0)
    actual=[row for batch in resumed for row in batch]
    assert actual==expected[skipped*16:]
    assert restored.dataset.visited==[r[0] for r in actual]
    assert rows(restored,1)==expected_next


def test_resume_from_legacy_persistent_epoch0_keeps_remaining_samples(config):
    config.datasets.vla_data.persistent_workers=True
    original=prepare(config)
    expected=rows(original,0)
    original.base_dataloader._iterator._shutdown_workers()
    config.datasets.vla_data.persistent_workers=False
    restored=prepare(config)
    resumed=native.resume_robocasa_loader(restored,5,epoch=0)
    actual=[row for batch in resumed for row in batch]
    assert actual==expected[5*16:]
    assert {r[1] for r in rows(restored,1)}=={1}
