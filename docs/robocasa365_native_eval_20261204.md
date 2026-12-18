# RoboCasa365 native-v1 evaluation (2026-12-04)

This evaluator targets the jointly trained target50 Baseline and DualStream v1.2
scene64 checkpoints on experiment/robocasa365-posttrain-eval. It rejects legacy
single-camera / sin-cos-state contracts.

## Observation and action agreement

- RGB cameras: left agentview, right agentview, wrist; same order as training.
- Images: PIL RGB resize to 224 x 224, using the same default resampling as the
  native training loader. Upstream Gym already flips the rendered images;
  the client does not flip them again.
- State: base xyz(3), base quaternion(4), relative EEF xyz(3), relative EEF
  quaternion(4), finger qpos(2). Normalize raw16 once with checkpoint min/max,
  including the same zero handling for constant dimensions; no clipping/sin-cos.
  The policy server currently forwards input state unchanged.
- Model action order: EEF xyz3, EEF rotvec3, gripper1, base/torso4, mode1.
  The server's PolicyNormProcessor uses the checkpoint continuous min/max and
  thresholds binary dimensions with >0.5. The client splits the decoded vector
  into the official Gym dict; it does not denormalize or threshold a second time.
  The upstream PandaOmron converter maps binary 0/1 to native -1/+1.
- Model horizon16, execute8 by default. Inference solver settings come from
  the checkpoint; the client no longer injects a legacy 10-step DDIM override.
- Metadata, camera count/order, shapes, binary outputs, finite values, and
  optional exact checkpoint identity are checked before sending actions.

## Episode length

Default: call the installed RoboCasa registry's get_task_horizon(task).
Do not use a universal 500-step cap. The maximum is measured in calls to native
env.step, not policy queries, MuJoCo integration substeps, or elapsed wall time.

Examples checked against upstream main on 2026-12-04:

| Task | Native steps | Simulated seconds at 20 Hz | Expert median / P95 frames in our target data |
| --- | ---: | ---: | ---: |
| OpenDrawer | 750 | 37.5 | 256 / 400 |
| OpenCabinet | 1050 | 52.5 | 411.5 / 557 |
| TurnOnSinkFaucet | 600 | 30 | 213 / 315.5 |
| PrepareCoffee | 1800 | 90 | 521 / 777 |
| LoadDishwasher | 1800 | 90 | 704 / 1044 |
| MakeIceLemonade | 3000 | 150 | 1285.5 / 1718 |

Local expert episodes longer than 500 frames: PrepareCoffee 57.6%,
LoadDishwasher 96.0%, MakeIceLemonade 100%. These are demonstration-duration
statistics, not policy success rates. They show why 500 steps is unsuitable,
but do not establish a new benchmark cutoff.

At 20 Hz, a 16-action prediction spans 0.8 simulated seconds; executing8 uses
0.4 simulated seconds before observing again. A 750-step budget needs up to94
queries; the final query executes only6 actions. The runner never rounds the
budget up to a full chunk. Success is checked after each native step and ends
the episode immediately; termination/truncation also stop it.

For the primary comparison use identical installed environment revision,
registry hash, per-task horizons, and seed lists for both models. Do not tune
budgets per model. An optional explicitly requested horizon override is marked
nonstandard in the manifest. If analyzing time-budget sensitivity later,
report success by elapsed control steps separately; do not mix overridden
scores with the standard table.

Official references:
- https://github.com/robocasa/robocasa/blob/main/robocasa/utils/dataset_registry.py
- https://github.com/robocasa/robocasa/blob/main/robocasa/utils/dataset_registry_utils.py
- https://github.com/robocasa-benchmark/Isaac-GR00T/blob/main/scripts/run_eval.py

## Commands

Run from the repository root, with separate model and RoboCasa environments.

```bash
CKPT=/absolute/path/to/checkpoints/steps_75000_pytorch_model.pt \
  bash examples/simBenchmarks/Robocasa_365/eval_files/run_eval.sh server

# Inspect all tasks, horizons, and seeds without loading a policy or rendering.
OUTPUT_DIR=playground/Evaluation/rc365-plan \
  bash examples/simBenchmarks/Robocasa_365/eval_files/run_eval.sh plan

# Full target50: 50 episodes per task, official horizons, execute8.
CKPT=/absolute/path/to/checkpoints/steps_75000_pytorch_model.pt \
OUTPUT_DIR=playground/Evaluation/rc365-baseline-75k \
  bash examples/simBenchmarks/Robocasa_365/eval_files/run_eval.sh client

# Select a single task; its horizon still comes from the registry.
ENV_NAME=robocasa/OpenDrawer N_EPISODES=2 \
OUTPUT_DIR=playground/Evaluation/rc365-open-drawer-check \
  bash examples/simBenchmarks/Robocasa_365/eval_files/run_eval.sh client
```

Optional CLI flags after client: --args.task-set atomic_seen,
--args.num-shards 8 --args.shard-index 0. Each shard uses its own directory.
N_ENVS batches policy inference; environment stepping within a process is
synchronous. Use separate shard processes for actual CPU simulation parallelism.
This change does not include a DLC submission launcher or cross-shard merger.

Each episode gets an explicit seed derived from base seed7, task name hash,
and episode index, independent of shard selection and N_ENVS. Inference-server
seed is recorded, but model RNG consumption may vary with batching/interleaving;
keep the same serving topology for reproducible paired comparisons.

Output includes manifest (server contract, seeds, registry hash/version, args),
per-episode records, per-task stats, and group/overall summaries for that shard.
Existing runs are not overwritten/resumed silently. No rollout videos are saved
by this runner. Metrics represent any official success observed during an episode.

## Validation and limits

See playground/Reports/robocasa365-eval-alignment-20261204/:
- unit-tests.log: 16 tests passed, including observation preprocessing,
  action slicing, contract rejection, finite checks, deterministic episode seeds,
  success inside a chunk, truncation, exact non-divisible horizon, and episode counts.
- cli-help.txt and shell/Python syntax checks.
- horizon-analysis.json: statistics from our full target50 episode metadata.
- checkpoint-inference.json: actual Baseline75k / v1.2 45k checkpoint inference
  using one real dataset sample through the new adapter and policy server wrapper.

The check container has no RoboCasa or Gymnasium installation. Full simulator
rendering and policy rollouts on PPU have NOT been validated in this change.
No evaluation jobs were submitted, and the running training jobs/frozen sources
were not changed.

## Complete upstream target50 horizon snapshot

Registry SHA256: 23e8e31bb56bae80de86c34eafadfe32dd1e1eba6608376152ba9fdda5532a4b


atomic_seen

| Task | Control steps | Seconds at 20 Hz |
| --- | ---: | ---: |
| CloseBlenderLid | 900 | 45.0 |
| CloseFridge | 900 | 45.0 |
| CloseToasterOvenDoor | 450 | 22.5 |
| CoffeeSetupMug | 600 | 30.0 |
| NavigateKitchen | 450 | 22.5 |
| OpenCabinet | 1050 | 52.5 |
| OpenDrawer | 750 | 37.5 |
| OpenStandMixerHead | 450 | 22.5 |
| PickPlaceCounterToCabinet | 750 | 37.5 |
| PickPlaceCounterToStove | 600 | 30.0 |
| PickPlaceDrawerToCounter | 750 | 37.5 |
| PickPlaceSinkToCounter | 900 | 45.0 |
| PickPlaceToasterToCounter | 600 | 30.0 |
| SlideDishwasherRack | 450 | 22.5 |
| TurnOffStove | 750 | 37.5 |
| TurnOnElectricKettle | 450 | 22.5 |
| TurnOnMicrowave | 450 | 22.5 |
| TurnOnSinkFaucet | 600 | 30.0 |

composite_seen

| Task | Control steps | Seconds at 20 Hz |
| --- | ---: | ---: |
| DeliverStraw | 2550 | 127.5 |
| GetToastedBread | 3000 | 150.0 |
| KettleBoiling | 1500 | 75.0 |
| LoadDishwasher | 1800 | 90.0 |
| PackIdenticalLunches | 3900 | 195.0 |
| PreSoakPan | 2400 | 120.0 |
| PrepareCoffee | 1800 | 90.0 |
| RinseSinkBasin | 1350 | 67.5 |
| ScrubCuttingBoard | 1200 | 60.0 |
| SearingMeat | 4350 | 217.5 |
| SetUpCuttingStation | 2400 | 120.0 |
| StackBowlsCabinet | 2100 | 105.0 |
| SteamInMicrowave | 2100 | 105.0 |
| StirVegetables | 2400 | 120.0 |
| StoreLeftoversInBowl | 2550 | 127.5 |
| WashLettuce | 1650 | 82.5 |

composite_unseen

| Task | Control steps | Seconds at 20 Hz |
| --- | ---: | ---: |
| ArrangeBreadBasket | 4350 | 217.5 |
| ArrangeTea | 2250 | 112.5 |
| BreadSelection | 1950 | 97.5 |
| CategorizeCondiments | 1650 | 82.5 |
| CuttingToolSelection | 1200 | 60.0 |
| GarnishPancake | 2700 | 135.0 |
| GatherTableware | 2250 | 112.5 |
| HeatKebabSandwich | 2700 | 135.0 |
| MakeIceLemonade | 3000 | 150.0 |
| PanTransfer | 1800 | 90.0 |
| PortionHotDogs | 2250 | 112.5 |
| RecycleBottlesByType | 2850 | 142.5 |
| SeparateFreezerRack | 2400 | 120.0 |
| WaffleReheat | 4050 | 202.5 |
| WashFruitColander | 3150 | 157.5 |
| WeighIngredients | 3000 | 150.0 |
