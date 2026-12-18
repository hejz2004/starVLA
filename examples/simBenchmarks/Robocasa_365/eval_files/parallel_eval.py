"""Parallel target50 evaluation, persistent episode records and bounded retries.

Environment owners are dedicated threads. All EGL operations stay on the owner.
Worker processes claim whole tasks; completed episodes survive task retries.
"""
from __future__ import annotations
import argparse
import concurrent.futures as cf
import fcntl
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import numpy as np
from .simulation_env import Args, evaluation_plan, batch_observations, atomic_json, summarize
from .model2robocasa365_interface import PolicyWarper

VERSION = "robocasa365-target-parallel-v1"


def release_temporary_memory():
    """Return freed reset/model-build allocations to the OS on Linux."""
    gc.collect()
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None)
        trim = getattr(libc, "malloc_trim", None)
        if trim is not None:
            trim.argtypes = [ctypes.c_size_t]
            trim.restype = ctypes.c_int
            trim(0)


def noise_seed(episode_seed, step):
    return int.from_bytes(hashlib.sha256(
        f"rc365-noise-v1:{episode_seed}:{step}".encode()).digest()[:8], "little") % (2**63)


def read_json(path):
    return json.loads(Path(path).read_text())


def record_path(root, task, index):
    return Path(root) / "episodes" / task / f"{index:03d}.json"


def valid_records(root, task, run_hash):
    rows = []
    for index, seed in enumerate(task["seeds"]):
        path = record_path(root, task["task"], index)
        if not path.exists():
            continue
        row = read_json(path)
        if (row["run_hash"] != run_hash or row["task"] != task["task"]
                or row["index"] != index or row["seed"] != seed
                or not 0 < row["steps"] <= task["horizon"]
                or type(row["success"]) is not bool):
            raise ValueError(f"Inconsistent episode record: {path}")
        rows.append(row)
    return rows


class OwnedEnv:
    """A lifetime-bound owner thread, including construction, reset and cleanup."""
    def __init__(self, factory):
        self.pool = cf.ThreadPoolExecutor(1)
        try:
            self.env = self.pool.submit(factory).result()
        except BaseException:
            self.pool.shutdown()
            raise

    def reset(self, seed):
        def call():
            observation, _ = self.env.reset(seed=int(seed))
            raw = self.env.unwrapped.env
            physics = np.concatenate([raw.sim.data.qpos, raw.sim.data.qvel])
            fingerprint = hashlib.sha256(physics.tobytes()).hexdigest()
            release_temporary_memory()
            return observation, fingerprint
        return self.pool.submit(call).result()

    def advance(self, actions, remaining):
        def call():
            started = time.perf_counter()
            for i, action in enumerate(actions[:remaining], 1):
                obs, _, terminated, truncated, info = self.env.step(action)
                success = bool(np.any(info["success"]))
                if success or terminated or truncated or i == remaining:
                    reason = ("success" if success else "terminated" if terminated else
                              "truncated" if truncated else "horizon")
                    return obs, i, True, success, reason, time.perf_counter()-started
            return obs, i, False, False, None, time.perf_counter()-started
        return self.pool.submit(call)

    def close(self):
        def close_and_release():
            self.env.close()
            self.env = None
            release_temporary_memory()
        try:
            self.pool.submit(close_and_release).result()
        finally:
            self.pool.shutdown()


def run_task(root, task, manifest, model, n_envs, serial=False):
    run_hash = manifest["run_hash"]
    eligible = set(task.get("episode_indices", range(len(task["seeds"]))))
    done = {x["index"] for x in valid_records(root, task, run_hash)} & eligible
    todo = iter((i, s) for i, s in enumerate(task["seeds"]) if i in eligible and i not in done)
    item_id = task.get("item_id", task["task"])
    import gymnasium as gym
    import robocasa.wrappers.gym_wrapper
    envs, active = [], {}
    task_started = time.perf_counter()
    last_progress = task_started
    timing = dict(create_s=0., reset_s=0., policy_s=0., advance_wall_s=0., summed_env_s=0.)
    def assign(slot):
        pair = next(todo, None)
        if pair is None:
            return
        index, seed = pair
        started = time.perf_counter()
        obs, fingerprint = envs[slot].reset(seed)
        timing["reset_s"] += time.perf_counter()-started
        active[slot] = dict(index=index, seed=seed, obs=obs, steps=0, queries=0,
                            initial_state_sha256=fingerprint)
    try:
        for slot in range(min(n_envs, len(eligible)-len(done))):
            started = time.perf_counter()
            envs.append(OwnedEnv(lambda slot=slot: gym.make(
                "robocasa/"+task["task"], enable_render=True, split="target",
                horizon=task["horizon"], control_freq=20, seed=task["seeds"][slot])))
            timing["create_s"] += time.perf_counter()-started
        for slot in range(len(envs)):
            assign(slot)
        while active:
            slots = list(active)
            started = time.perf_counter()
            output = model.step(batch_observations([active[s]["obs"] for s in slots]),
                    inference_seeds=[noise_seed(active[s]["seed"], active[s]["steps"]) for s in slots])["actions"]
            timing["policy_s"] += time.perf_counter()-started
            chunk = next(iter(output.values())).shape[1]
            started = time.perf_counter()
            replies = {}
            for b, slot in enumerate(slots):
                actions = [{k: v[b, i].copy() for k, v in output.items()} for i in range(chunk)]
                future = envs[slot].advance(actions, task["horizon"]-active[slot]["steps"])
                replies[slot] = future.result() if serial else future
            if not serial:
                replies = {slot: future.result() for slot, future in replies.items()}
            timing["advance_wall_s"] += time.perf_counter()-started
            for slot in slots:
                obs, steps, finished, success, reason, env_seconds = replies[slot]
                timing["summed_env_s"] += env_seconds
                row = active[slot]
                row["obs"] = obs
                row["steps"] += steps
                row["queries"] += 1
                if finished:
                    row = {k: v for k, v in row.items() if k != "obs"}
                    row.update(task=task["task"], success=success, end_reason=reason, run_hash=run_hash)
                    path = record_path(root, task["task"], row["index"])
                    if path.exists():
                        raise RuntimeError(f"Duplicate episode write: {path}")
                    atomic_json(path, row)
                    print(json.dumps(dict(event="episode", **row)), flush=True)
                    del active[slot]
            if time.perf_counter() - last_progress >= 15:
                atomic_json(Path(root)/"active"/(item_id+".json"),
                            dict(task=task["task"], pid=os.getpid(), updated_unix=time.time(),
                                 episodes=[{k: row[k] for k in ("index","steps","queries")}
                                           for row in active.values()]))
                last_progress = time.perf_counter()
            # Refill only after all replies, preserving deterministic ordering.
            for slot in slots:
                if slot not in active:
                    assign(slot)
    finally:
        errors = []
        for env in envs:
            try:
                env.close()
            except Exception as e:
                errors.append(repr(e))
        if errors:
            raise RuntimeError(f"Environment cleanup failed: {errors}")
    (Path(root)/"active"/(item_id+".json")).unlink(missing_ok=True)
    rows = [row for row in valid_records(root, task, run_hash) if row["index"] in eligible]
    if len(rows) != len(eligible):
        raise RuntimeError("Task ended with missing episodes")
    timing["task_wall_s"] = time.perf_counter()-task_started
    return dict(task=task["task"], group=task["group"], episodes=len(rows),
                successes=sum(x["success"] for x in rows), rollouts=rows, timing=timing)


def claim(root, worker_id):
    queue = Path(root)/"queue"
    for pending in sorted((queue/"pending").glob("*.json")):
        target = queue/"running"/f"{worker_id}-{pending.name}"
        try:
            pending.rename(target)
        except FileNotFoundError:
            continue
        return target, read_json(target)
    return None, None


def worker(args):
    root = Path(args.output)
    manifest = read_json(root/"manifest.json")
    model = PolicyWarper(policy_ckpt_path=manifest["checkpoint"], port=args.port)
    try:
        if model.metadata != manifest["server_metadata"]:
            # Server replica IDs are intentionally not in metadata.
            raise ValueError("Worker connected to a different server contract")
        while True:
            claimed, task = claim(root, args.worker_id)
            if task is None:
                return
            result = run_task(root, task, manifest, model, args.n_envs, args.serial)
            atomic_json(root/"tasks"/(task.get("item_id", task["task"])+".json"), result)
            claimed.unlink()
    finally:
        model.close()


def collect(root, manifest):
    results = []
    for task in manifest["tasks"]:
        rows = valid_records(root, task, manifest["run_hash"])
        results.append(dict(task=task["task"], group=task["group"], episodes=len(rows),
                            successes=sum(x["success"] for x in rows)))
    summary = summarize([r for r in results if r["episodes"]])
    summary["tasks"] = len(results)
    summary.update(expected_episodes=sum(len(t["seeds"]) for t in manifest["tasks"]),
                   completed_tasks=sum(r["episodes"] == len(t["seeds"])
                                       for r,t in zip(results, manifest["tasks"])),
                   run_hash=manifest["run_hash"], task_results=results)
    summary["complete"] = summary["episodes"] == summary["expected_episodes"]
    return summary


def coordinator(args):
    import robocasa
    from robocasa.utils import dataset_registry
    from robocasa.utils.dataset_registry_utils import get_task_horizon
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    lock = (root/".coordinator.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    a = Args(n_episodes=args.episodes, seed=args.seed, max_episode_steps=args.max_steps)
    plan = evaluation_plan(a, dataset_registry.TASK_SET_REGISTRY, get_task_horizon)
    if args.tasks:
        selected = set(args.tasks.split(","))
        plan = [t for t in plan if t["task"] in selected]
        if {t["task"] for t in plan} != selected:
            raise ValueError("Unknown tasks")
    ports = [int(p) for p in args.ports.split(",")]
    metadata = None
    for port in ports:
        client = PolicyWarper(policy_ckpt_path=args.checkpoint, port=port)
        try:
            if client.metadata.get("inference_rng") != "per-example-seed-v1":
                raise ValueError("Missing seeded inference support")
            if metadata is not None and client.metadata != metadata:
                raise ValueError("Model replicas disagree")
            metadata = client.metadata
        finally:
            client.close()
    from robosuite.utils.binding_utils import MjRenderContext
    if getattr(MjRenderContext, "_roboscope_owning_context_cleanup", None) != 2:
        raise RuntimeError("Threaded evaluation requires owning-context EGL fixes")
    identity = dict(version=VERSION, checkpoint=str(Path(args.checkpoint).resolve()),
                    checkpoint_size=Path(args.checkpoint).stat().st_size,
                    checkpoint_mtime_ns=Path(args.checkpoint).stat().st_mtime_ns,
                    tasks=plan, server_metadata=metadata, control_freq=20,
                    action_steps=8, scene_split="target", image_size=[256,256],
                    inference_rng="episode-seed-and-control-step-v1",
                    simulator_patches="roboscope-egl2-counter-order-stack-rng-v1",
                    registry_sha256=hashlib.sha256(Path(dataset_registry.__file__).read_bytes()).hexdigest(),
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    identity["run_hash"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    manifest_path = root/"manifest.json"
    if manifest_path.exists():
        if not args.resume:
            raise FileExistsError("Output exists; explicit --resume required")
        if read_json(manifest_path) != identity:
            raise ValueError("Resume contract mismatch")
    else:
        atomic_json(manifest_path, identity)
    for d in ["pending","running"]:
        (root/"queue"/d).mkdir(parents=True, exist_ok=True)
        for old in (root/"queue"/d).glob("*.json"):
            old.unlink()
    # Longest first; only tasks with missing records enter the queue.
    ordinal = 0
    for task in sorted(plan, key=lambda t: (-t["horizon"], t["task"])):
        done = {r["index"] for r in valid_records(root, task, identity["run_hash"])}
        for first in range(0, len(task["seeds"]), args.episode_window):
            indices = list(range(first, min(first+args.episode_window, len(task["seeds"]))))
            if all(index in done for index in indices):
                continue
            item = dict(task)
            if args.episode_window < len(task["seeds"]):
                item.update(episode_indices=indices, item_id=f"{task['task']}-{first:03d}")
            atomic_json(root/"queue"/"pending"/f"{ordinal:04d}-{task['task']}.json", item)
            ordinal += 1
    (root/"logs").mkdir(exist_ok=True)
    started = time.perf_counter()
    processes, log_handles, attempts = {}, [], {}
    worker_count = args.workers
    def start(index):
        attempt = attempts.get(index, 0)
        log = (root/"logs"/f"worker-{index:03d}-attempt-{attempt}.log").open("a")
        log_handles.append(log)
        command = [sys.executable, "-u", "-m", "examples.simBenchmarks.Robocasa_365.eval_files.parallel_eval",
                   "--output", str(root), "--worker-id", str(index),
                   "--port", str(ports[index % len(ports)]), "--n-envs", str(args.n_envs)]
        if args.serial:
            command += ["--serial"]
        processes[index] = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                             start_new_session=True)
    def stop(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, stop)
    atomic_json(root/"execution.json", dict(ports=ports, workers=worker_count, n_envs=args.n_envs,
               serial=args.serial, episode_window=args.episode_window, lp_threads=os.getenv("LP_NUM_THREADS"),
               omp_threads=os.getenv("OMP_NUM_THREADS"), started_unix=time.time()))
    try:
        for index in range(worker_count):
            start(index)
            # Spread expensive environment construction; retain the requested concurrency.
            if index + 1 < worker_count:
                time.sleep(float(os.getenv("WORKER_START_INTERVAL", "0")))
        while processes:
            for index,p in list(processes.items()):
                code = p.poll()
                if code is None:
                    continue
                del processes[index]
                if code:
                    for claimed in (root/"queue"/"running").glob(f"{index}-*.json"):
                        claimed.rename(root/"queue"/"pending"/claimed.name.split("-",1)[1])
                    attempts[index] = attempts.get(index,0)+1
                    if attempts[index] > args.retries:
                        raise RuntimeError(f"Worker {index} failed repeatedly (exit {code}); inspect logs")
                    start(index)
            summary = collect(root, identity)
            summary["invocation_wall_s"] = time.perf_counter()-started
            atomic_json(root/"summary.json", summary)
            if processes:
                time.sleep(3)
        summary = collect(root, identity)
        if not summary["complete"]:
            raise RuntimeError("Workers exited with missing episodes")
        summary["invocation_wall_s"] = time.perf_counter()-started
        atomic_json(root/"summary.json", summary)
        print(json.dumps(summary), flush=True)
    finally:
        for p in processes.values():
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
        for p in processes.values():
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        for log in log_handles:
            log.close()
        lock.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint")
    p.add_argument("--output", required=True)
    p.add_argument("--ports", default="5688,5689")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--n-envs", type=int, default=2)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--episode-window", type=int, default=50)
    p.add_argument("--tasks", default="")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--serial", action="store_true")
    p.add_argument("--retries", type=int, default=1)
    p.add_argument("--worker-id", type=int)
    p.add_argument("--port", type=int)
    args = p.parse_args()
    if args.n_envs < 1 or args.workers < 1 or args.episode_window < 1:
        p.error("workers and n-envs must be positive")
    if args.worker_id is not None:
        worker(args)
    else:
        coordinator(args)


if __name__ == "__main__":
    main()
