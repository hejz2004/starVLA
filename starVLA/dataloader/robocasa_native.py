"""RoboCasa365 native PandaOmron actions; no pose re-anchoring.

The preparation artifact fixes global min/max statistics across the selected
target tasks. Model order is EEF xyz, EEF rotvec, gripper, base+torso, mode.
Each sample is state/image[t] -> action[t:t+horizon], without crossing an episode.
"""
import bisect
from collections import OrderedDict
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from starVLA.robocasa_contract import (LEGACY_CONTRACT, MINMAX_CONTRACT, minmax_action, normalize_state)

CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
ACTION_ORDER = (5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4)
BINARY_DIMS = (6, 11)
KEY = "robocasa365_native"


def normalize_action(action, stats):
    a = np.asarray(action, dtype=np.float32)[..., list(ACTION_ORDER)]
    if stats.get("normalization_mode") == "min_max":
        return minmax_action(a, stats)
    lo, hi = np.asarray(stats["min"]), np.asarray(stats["max"])
    span = hi - lo
    out = np.zeros_like(a)
    np.divide(2 * (a - lo), span, out=out, where=span > 0)
    out[..., span > 0] -= 1
    out[..., list(BINARY_DIMS)] = (a[..., list(BINARY_DIMS)] > 0.5).astype(np.float32)
    return out


def decode_action(normalized, stats):
    """Decode using the checkpoint contract; legacy binary01 or upstream min/max."""
    x = np.asarray(normalized, dtype=np.float32)
    if stats.get("normalization_mode") == "min_max":
        return minmax_action(x, stats, inverse=True)
    lo, hi = np.asarray(stats["min"]), np.asarray(stats["max"])
    out = (np.clip(x, -1, 1) + 1) * 0.5 * (hi - lo) + lo
    out[..., list(BINARY_DIMS)] = (x[..., list(BINARY_DIMS)] > 0.5).astype(np.float32)
    return out.astype(np.float32)


def action_to_gym(action):
    a = np.asarray(action)
    return {"action.end_effector_position": a[..., :3],
            "action.end_effector_rotation": a[..., 3:6],
            "action.gripper_close": a[..., 6:7],
            "action.base_motion": a[..., 7:11],
            "action.control_mode": a[..., 11:12]}



class RoboCasaNativeDataset(Dataset):
    def __init__(self, manifest_path, source_root=None, seed=42, image_size=(224,224), max_open_videos=6):
        self.manifest_path = str(manifest_path)
        self.assets = json.loads(Path(manifest_path).read_text())
        assert self.assets["contract"]["name"] in (LEGACY_CONTRACT, MINMAX_CONTRACT)
        self.root = Path(source_root or self.assets["source_root"])
        self.cache = Path(self.assets["cache_root"])
        self.tasks = self.assets["tasks"]
        self.horizon = self.assets["contract"]["action_horizon"]
        self.seed = int(seed)
        self.epoch = 0
        self.image_size = tuple(image_size)
        self.max_open_videos = int(max_open_videos)
        self._arrays = {}
        self._videos = OrderedDict()
        self._cumulative = [np.cumsum([e["windows"] for e in t["episodes"]]).tolist() for t in self.tasks]
        self.length = int(self.assets["summary"]["windows"])
        self.dataset_statistics = {KEY: self.assets["statistics"]}

    def __len__(self):
        return self.length

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_arrays"] = {}
        d["_videos"] = OrderedDict()
        return d

    def _load(self, task_idx):
        if task_idx not in self._arrays:
            p = self.cache / self.tasks[task_idx]["name"]
            self._arrays[task_idx] = {k: np.load(p / (k + ".npy"), mmap_mode="r")
                                      for k in ("action", "state", "timestamp", "instruction")}
        return self._arrays[task_idx]

    def read_image(self, relative_path, timestamp):
        path = str(self.root / relative_path)
        if path in self._videos:
            container = self._videos.pop(path)
        else:
            container = av.open(path)
            container.streams.video[0].thread_type = "SLICE"
            container.streams.video[0].codec_context.thread_count = 1
        self._videos[path] = container
        while len(self._videos) > self.max_open_videos:
            _, old = self._videos.popitem(last=False)
            old.close()
        stream = container.streams.video[0]
        container.seek(max(0, int(timestamp / stream.time_base)), stream=stream,
                       backward=True, any_frame=False)
        best, error = None, float("inf")
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            tm = float(frame.pts * stream.time_base)
            d = abs(tm - timestamp)
            if d < error:
                best, error = frame, d
            if tm >= timestamp - 1e-6:
                break
        if best is None or error > 0.026:
            raise RuntimeError(f"Missing camera frame {path} t={timestamp} nearest_error={error}")
        return Image.fromarray(best.to_ndarray(format="rgb24")).resize(self.image_size)

    def get_at(self, task_idx, episode_idx, offset):
        task = self.tasks[task_idx]
        ep = task["episodes"][episode_idx]
        if not 0 <= offset < ep["windows"]:
            raise IndexError(offset)
        arr = self._load(task_idx)
        row = ep["start"] + offset
        stats = self.assets["statistics"]
        actions = normalize_action(arr["action"][row:row+self.horizon], stats["action"])
        assert actions.shape == (self.horizon, 12)
        elapsed = float(arr["timestamp"][row] - arr["timestamp"][ep["start"]])
        images = [self.read_image(v["path"], v["from_timestamp"] + elapsed) for v in ep["videos"]]
        instruction = task["instructions"][str(int(arr["instruction"][row]))]
        sample = {"action": actions, "image": images, "lang": instruction, "robot_tag": KEY}
        if self.assets["contract"].get("include_state", True):
            sample["state"] = normalize_state(arr["state"][row], stats["proprio"])[None]
        return sample

    def __getitem__(self, index):
        # Stateless task-balanced sampling: reproducible across ranks and workers.
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, int(index)]))
        ti = int(rng.integers(len(self.tasks)))
        cumulative = self._cumulative[ti]
        pos = int(rng.integers(cumulative[-1]))
        ei = bisect.bisect_right(cumulative, pos)
        offset = pos - (cumulative[ei-1] if ei else 0)
        return self.get_at(ti, ei, offset)

    def save_dataset_statistics(self, path):
        Path(path).write_text(json.dumps(self.dataset_statistics, indent=2) + "\n")


def collate(batch):
    return batch


def make_robocasa_dataloader(cfg):
    data = cfg.datasets.vla_data
    ds = RoboCasaNativeDataset(data.assets_path, source_root=data.data_root_dir,
                              seed=cfg.seed, image_size=data.get("image_size", [224,224]))
    contract = ds.assets["contract"]
    action_cfg = cfg.framework.action_model
    if int(action_cfg.action_horizon) != int(contract["action_horizon"]):
        raise ValueError("Dataset/model action horizon mismatch")
    include_state = bool(contract.get("include_state", True))
    if bool(data.get("include_state", True)) != include_state or bool(action_cfg.get("use_state", True)) != include_state:
        raise ValueError("Dataset/model state usage mismatch")
    if int(action_cfg.state_dim) != int(contract.get("state_dim", 16)):
        raise ValueError("Dataset/model state dimension mismatch")
    if int(__import__("os").environ.get("RANK", "0")) == 0:
        ds.save_dataset_statistics(Path(cfg.output_dir) / "dataset_statistics.json")
    workers = int(data.get("num_workers", 4))
    kw = dict(dataset=ds, batch_size=int(data.per_device_batch_size), shuffle=True,
              generator=torch.Generator().manual_seed(int(cfg.seed)), num_workers=workers,
              collate_fn=collate, pin_memory=True, drop_last=True)
    if workers:
        # Workers must receive the updated dataset epoch when a new iterator starts.
        # Persistent process-local copies would freeze index -> sample mappings.
        kw.update(multiprocessing_context="spawn",
                  persistent_workers=bool(data.get("persistent_workers", False)),
                  prefetch_factor=int(data.get("prefetch_factor", 2)))
    return DataLoader(**kw)


def resume_robocasa_loader(loader, skipped_batches, epoch):
    """Resume the same index stream without decoding already consumed samples."""
    from accelerate import skip_first_batches
    resumed = skip_first_batches(loader, num_batches=int(skipped_batches))
    if callable(getattr(resumed, "set_epoch", None)):
        resumed.set_epoch(int(epoch))
    return resumed
