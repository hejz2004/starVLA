"""One DLC node: independent PPU servers shared by simulation workers."""
import json,os,signal,socket,subprocess,time
from pathlib import Path

root=Path(os.environ["RUN_ROOT"])
source=Path(os.environ["SOURCE"])
ckpt=os.environ["CKPT_PATH"]
cards=int(os.getenv("NUM_CARDS","8"))
base_port=int(os.getenv("BASE_PORT","5790"))
servers=[]
handles=[]
client=None
env=dict(os.environ,PYTHONPATH=str(source))
def resource_snapshot():
    data = {"time": time.time(), "server_exit_codes": [p.poll() for p in servers]}
    for name in ["memory.current", "memory.peak", "memory.max", "memory.events",
                 "memory/memory.usage_in_bytes", "memory/memory.max_usage_in_bytes",
                 "memory/memory.limit_in_bytes", "memory/memory.failcnt",
                 "memory/memory.oom_control"]:
        path = Path("/sys/fs/cgroup")/name
        if path.exists():
            data[name] = path.read_text().strip()
    rows = []
    for path in Path("/proc").glob("[0-9]*/status"):
        try:
            fields = dict(line.split(":", 1) for line in path.read_text().splitlines() if ":" in line)
            rss = int(fields.get("VmRSS", "0 kB").split()[0])
            rows.append({"pid": int(path.parent.name), "rss_kib": rss,
                         "name": fields.get("Name", "").strip()})
        except (OSError, ValueError):
            continue
    data["processes"] = len(rows)
    data["rss_sum_gib"] = sum(row["rss_kib"] for row in rows)/1024**2
    data["largest_processes"] = sorted(rows, key=lambda x: -x["rss_kib"])[:12]
    with (root/"resources.jsonl").open("a") as out:
        out.write(json.dumps(data)+"\n")
    return data

def stop(sig,frame):
    raise KeyboardInterrupt(f"signal {sig}")
signal.signal(signal.SIGTERM,stop)
try:
    import torch
    assert torch.cuda.device_count() >= cards, "Missing requested PPUs"
    for index in range(cards):
        log=(root/f"server-{index:02d}.log").open("a"); handles.append(log)
        cmd=["/opt/ac2/bin/python","-u","-m",
             "examples.simBenchmarks.Robocasa_365.eval_files.parallel_server",
             "--ckpt_path",ckpt,"--port",str(base_port+index),
             "--use_bf16","--seed","7","--idle_timeout","-1"]
        servers.append(subprocess.Popen(cmd,cwd=source,env=dict(env,CUDA_VISIBLE_DEVICES=str(index)),
                         stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
    deadline=time.monotonic()+1200
    for index,p in enumerate(servers):
        while True:
            if p.poll() is not None:raise RuntimeError(f"Server {index} exited {p.returncode}")
            try:
                with socket.create_connection(("127.0.0.1",base_port+index),timeout=2):break
            except OSError:
                if time.monotonic()>deadline:raise TimeoutError("Model readiness timeout")
                time.sleep(3)
    sim_env=dict(env,PYTHONPATH=f"/opt/rc365-extra:/opt/robocasa:/opt/robosuite:{source}",
                 MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",LIBGL_ALWAYS_SOFTWARE="1",
                 EGL_PLATFORM="surfaceless",NUMBA_CACHE_DIR="/tmp/rc365-numba",
                 MPLCONFIGDIR="/tmp/rc365-mpl",XDG_CACHE_HOME="/tmp/rc365-cache")
    cmd=["/opt/rc365-sim/bin/python","-u","-m",
         "examples.simBenchmarks.Robocasa_365.eval_files.parallel_eval",
         "--checkpoint",ckpt,"--output",str(root/"results"),
         "--ports",",".join(str(base_port+i) for i in range(cards)),
         "--workers",os.getenv("SIM_WORKERS",str(cards*2)),
         "--n-envs",os.getenv("ENVS_PER_WORKER","2"),
          "--episodes",os.getenv("EPISODES_PER_TASK","50"),
         "--episode-window",os.getenv("EPISODE_WINDOW","10")]
    if os.getenv("TASKS"):cmd+=["--tasks",os.environ["TASKS"]]
    if os.getenv("MAX_STEPS"):cmd+=["--max-steps",os.environ["MAX_STEPS"]]
    if os.getenv("RESUME","0")=="1":cmd+=["--resume"]
    client=subprocess.Popen(cmd,cwd=source,env=sim_env,start_new_session=True)
    while client.poll() is None:
        resources = resource_snapshot()
        for index,p in enumerate(servers):
            if p.poll() is not None:
                raise RuntimeError(f"Server {index} died during evaluation, exit={p.returncode}; resources={resources}")
        time.sleep(5)
    resource_snapshot()
    if client.returncode:raise RuntimeError(f"Evaluation exited {client.returncode}")
    summary=json.loads((root/"results/summary.json").read_text())
    assert summary["complete"], "Incomplete matrix"
    (root/"completion.json").write_text(json.dumps(summary,indent=2))
finally:
    for p in [client,*servers]:
        if p is not None and p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
    for p in [client,*servers]:
        if p is None:continue
        try:p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL);p.wait()
    for f in handles:f.close()
