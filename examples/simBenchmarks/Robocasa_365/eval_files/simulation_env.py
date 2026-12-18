"""Target50 evaluation with task-specific low-level horizons and explicit seeds.

Environment stepping is synchronous; n_envs batches policy inference. For CPU
parallelism, launch independent processes using num_shards/shard_index.
"""
from __future__ import annotations
import dataclasses
import hashlib
import importlib.metadata
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import numpy as np

from examples.simBenchmarks.Robocasa_365.eval_files.model2robocasa365_interface import PolicyWarper


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def batch_observations(observations):
    result = {}
    for key in observations[0]:
        if key.startswith("video.") or key.startswith("state."):
            result[key] = np.stack([x[key] for x in observations])[:, None]
        elif key == "annotation.human.task_description":
            result[key] = [x[key] for x in observations]
    return result


def rollout_batch(model, envs, seeds, horizon, on_episode=None):
    """Count native env.step calls, including the remainder of the final chunk.

    Explicit per-episode reset avoids vector auto-reset dummy actions and seed drift.
    Any success during a chunk counts. Stop on success/termination/truncation.
    """
    if horizon <= 0:
        raise ValueError("Episode horizon must be positive")
    pending = iter(enumerate(seeds))
    active = {}
    records = []
    def assign(slot):
        item = next(pending, None)
        if item is None:
            return
        index, seed = item
        obs, _ = envs[slot].reset(seed=int(seed))
        active[slot] = dict(index=index, seed=int(seed), obs=obs, steps=0, queries=0)
    for slot in range(min(len(envs), len(seeds))):
        assign(slot)
    while active:
        slots = list(active)
        output = model.step(batch_observations([active[s]["obs"] for s in slots]))["actions"]
        chunk = next(iter(output.values())).shape[1]
        if chunk < 1:
            raise ValueError("Empty policy action chunk")
        for batch_index, slot in enumerate(slots):
            row = active[slot]
            row["queries"] += 1
            for i in range(min(chunk, horizon-row["steps"])):
                action = {k: value[batch_index, i].copy() for k, value in output.items()}
                obs, _, terminated, truncated, info = envs[slot].step(action)
                row["steps"] += 1
                row["obs"] = obs
                if row["steps"] % 80 == 0:
                    print(f"episode={row['index']} seed={row['seed']} "
                          f"steps={row['steps']}/{horizon} queries={row['queries']}", flush=True)
                success = bool(np.any(info["success"]))
                if success or terminated or truncated or row["steps"] >= horizon:
                    reason = ("success" if success else "terminated" if terminated else
                              "truncated" if truncated else "horizon")
                    record = {k: row[k] for k in ("index", "seed", "steps", "queries")}
                    record.update(success=success, end_reason=reason)
                    records.append(record)
                    if on_episode:
                        on_episode(record)
                    del active[slot]
                    assign(slot)
                    break
    return sorted(records, key=lambda x: x["index"])


@dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 5678
    pretrained_path: Optional[str] = None
    output_dir: str = "results/robocasa365_target50"
    env_name: Optional[str] = None
    task_set: tuple[str, ...] = ("atomic_seen", "composite_seen", "composite_unseen")
    split: str = "target"
    n_episodes: int = 50
    n_envs: int = 1
    max_episode_steps: Optional[int] = None
    n_action_steps: Optional[int] = None
    seed: int = 7
    unnorm_key: Optional[str] = None
    num_shards: int = 1
    shard_index: int = 0
    plan_only: bool = False


def evaluation_plan(args, registry, get_horizon):
    if args.split != "target":
        raise ValueError("This target50 evaluator requires split=target")
    if args.n_episodes <= 0 or args.n_envs <= 0 or args.seed < 0:
        raise ValueError("Episode/env counts must be positive and seed nonnegative")
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard")
    if args.max_episode_steps is not None and args.max_episode_steps <= 0:
        raise ValueError("Episode horizon override must be positive")
    membership = {task: group for group in ("atomic_seen", "composite_seen", "composite_unseen")
                  for task in registry[group]}
    if args.env_name:
        names = [args.env_name.removeprefix("robocasa/")]
        if names[0] not in membership:
            raise ValueError("Explicit task is not in target50")
    else:
        if not args.task_set or any(g not in ("atomic_seen", "composite_seen", "composite_unseen") for g in args.task_set):
            raise ValueError("Unknown/empty task set")
        names = sorted({task for group in args.task_set for task in registry[group]})
    plan = []
    for task in names[args.shard_index::args.num_shards]:
        official = int(get_horizon(task))
        if official <= 0:
            raise ValueError(f"Invalid official horizon for {task}")
        # Stable across task selection, parallelism, model, and restart.
        offset = int.from_bytes(hashlib.sha256(task.encode()).digest()[:4], "little")
        seeds = [(args.seed+offset+i) % (2**32) for i in range(args.n_episodes)]
        plan.append(dict(task=task, group=membership[task], official_horizon=official,
                         horizon=args.max_episode_steps or official, seeds=seeds))
    if not plan:
        raise ValueError("Shard contains no tasks")
    return plan


def summarize(task_results):
    groups = {}
    for r in task_results:
        g = groups.setdefault(r["group"], dict(tasks=0, successes=0, episodes=0))
        g["tasks"] += 1; g["successes"] += r["successes"]; g["episodes"] += r["episodes"]
    for g in groups.values():
        g["success_rate"] = g["successes"]/g["episodes"]
    successes = sum(r["successes"] for r in task_results)
    episodes = sum(r["episodes"] for r in task_results)
    return dict(tasks=len(task_results), episodes=episodes, successes=successes,
                success_rate=successes/episodes if episodes else None, groups=groups)


def main(args: Args):
    import robocasa
    from robocasa.utils import dataset_registry
    from robocasa.utils.dataset_registry_utils import get_task_horizon
    plan = evaluation_plan(args, dataset_registry.TASK_SET_REGISTRY, get_task_horizon)
    registry_file = Path(dataset_registry.__file__)
    root = Path(args.output_dir)
    if args.num_shards > 1:
        root = root / f"shard-{args.shard_index:03d}"
    root.mkdir(parents=True, exist_ok=True)
    manifest = dict(arguments=dataclasses.asdict(args), tasks=plan,
                    robocasa_version=getattr(robocasa, "__version__", "unknown"),
                    registry_sha256=hashlib.sha256(registry_file.read_bytes()).hexdigest(),
                    horizon_unit="native control steps", control_frequency_hz=20,
                    nonstandard_horizon=args.max_episode_steps is not None)
    if args.plan_only:
        atomic_json(root/"plan.json", manifest)
        print(json.dumps(manifest, indent=2))
        return
    if (root/"manifest.json").exists():
        raise FileExistsError("Use a new output directory to avoid mixing evaluation runs")
    import gymnasium as gym
    import robocasa.wrappers.gym_wrapper  # registers environments
    manifest["gymnasium_version"] = importlib.metadata.version("gymnasium")
    model = PolicyWarper(policy_ckpt_path=args.pretrained_path, unnorm_key=args.unnorm_key,
                         host=args.host, port=args.port, n_action_steps=args.n_action_steps)
    manifest["server_metadata"] = model.metadata
    manifest["n_action_steps_resolved"] = model.n_action_steps
    atomic_json(root/"manifest.json", manifest)
    task_results = []
    try:
        for task in plan:
            started = time.time()
            envs = []
            try:
                for _ in range(min(args.n_envs, args.n_episodes)):
                    # Set BOTH the simulator and outer runner budget. horizon counts
                    # low-level steps, not policy queries; no premature default cap.
                    envs.append(gym.make("robocasa/"+task["task"], enable_render=True,
                                         split=args.split, horizon=task["horizon"],
                                         control_freq=20, seed=task["seeds"][len(envs)]))
                rows = rollout_batch(model, envs, task["seeds"], task["horizon"],
                    on_episode=lambda r: atomic_json(root/task["task"]/f"episode-{r['index']:03d}.json", r))
            finally:
                for env in envs:
                    env.close()
            result = dict(task=task["task"], group=task["group"], horizon=task["horizon"],
                          episodes=len(rows), successes=sum(r["success"] for r in rows),
                          success_rate=float(np.mean([r["success"] for r in rows])),
                          elapsed_seconds=time.time()-started, rollouts=rows)
            atomic_json(root/task["task"]/"stats.json", result)
            task_results.append(result)
            atomic_json(root/"summary.json", dict(summarize(task_results), complete=False,
                        expected_tasks=len(plan)))
            print(task["task"], result["success_rate"], flush=True)
        atomic_json(root/"summary.json", dict(summarize(task_results), complete=True,
                    expected_tasks=len(plan)))
    finally:
        model.close()


if __name__ == "__main__":
    import tyro
    tyro.cli(main)
