# RoboCasa365 local PPU evaluation image

Official installation: https://robocasa.ai/docs/build/html/introduction/installation.html
Generic robosuite: https://robosuite.ai/docs/installation.html

RoboCasa recommends Python 3.11 and robosuite master source. This image snapshots the compatible local runtime: Python 3.11.16, robosuite 1.5.2, RoboCasa 1.0.1, MuJoCo 3.3.1, NumPy 2.2.5. The PPU policy server runs separately in starvla-pai-check.

## Build on ppu-dev

Build context: playground/Artifacts/robocasa365_local_runtime_20261204.
sim-env snapshots /mnt/workspace/Anaconda/envs/LssRoboCasa. robocasa-source and robosuite-source snapshot /mnt/workspace/Foundation_Model_Merge/user/lss/robocasa-deps. Shared sources have no Git metadata; source hashes are recorded for provenance.
The RoboCasa snapshot includes robocasa365-readonly-assets.patch. This resolves mesh/texture paths with the same rule as robosuite MujocoXML.resolve_asset_dependency, then writes temporary XML into /tmp. Shared kitchen assets remain read-only, outside the image.

```bash
/etc/dsw/runtime/export_bin/docker build -t starvla-robocasa365-eval:20261204 playground/Artifacts/robocasa365_local_runtime_20261204
```

This build requires the local runtime snapshot; it is not an internet-only installation recipe. Never edit hardlinked sim-env files in place; use atomic replacements.

## Run simulator client

Start deployment.model_server.server_policy in starvla-pai-check with the selected PPU and checkpoint. Then:

```bash
repo=/mnt/workspace/Native_Policy/user/hjz/starVLA
assets=/mnt/workspace/Foundation_Model_Merge/user/lss/robocasa-deps/robocasa-main/robocasa/models/assets
/etc/dsw/runtime/export_bin/docker run --rm --network host --shm-size 8g \
  -v "$repo:/workspace/starVLA" \
  -v /mnt/workspace/Native_Policy/user/hjz:/mnt/workspace/Native_Policy/user/hjz \
  -v "$assets:/opt/robocasa/robocasa/models/assets:ro" \
  starvla-robocasa365-eval:20261204 \
  /opt/rc365-sim/bin/python -u -m examples.simBenchmarks.Robocasa_365.eval_files.simulation_env \
  --args.port 5688 --args.env-name OpenDrawer --args.n-episodes 1 \
  --args.pretrained-path "$CKPT" --args.seed 7 \
  --args.output-dir /workspace/starVLA/results/new-eval
```

Default rendering: EGL + Mesa llvmpipe software rendering (LIBGL_ALWAYS_SOFTWARE=1, LP_NUM_THREADS=4). PPU accelerates inference; this does not demonstrate PPU OpenGL/Vulkan hardware rendering. OSMesa is included as an optional fallback.
Official task-specific native control-step horizons are retained; predict 16 actions, execute 8. Base seed 7 deterministically derives per-task episode seeds recorded in plan.json.

Validation: playground/Reports/robocasa365-local-closedloop-20261204.
