# RoboCasa365 后训练与测评复现说明

更新日期：2026-12-09。本文对应团队在 PPU 上实际运行的 RoboCasa365 **target50 human** 实验。
这些实验结果是团队内部结果；当前工作目录和历史任务的冻结源码可能不同，请按本文的版本路径复现。

## 1. 开发机与路径约定

开发机：`ppu-dev`。工作分支：`experiment/robocasa365-posttrain-eval`。

下文 shell 示例使用以下变量；每个新终端需要先定义：

```bash
export REPO=/mnt/workspace/Native_Policy/user/hjz/starVLA
export TRAIN_SRC="$REPO/playground/Artifacts/training_source/robocasa365-epochfix-20261208-234527"
export TRAIN_REPORT="$REPO/playground/Reports/robocasa365-worker-fix-relaunch-20261208-234320"
export EVAL_SRC="$REPO/playground/Artifacts/evaluation_source/robocasa365-baseline-h50-nostate-30k-target50-16ppu-20261208-130002"
export EVAL_REPORT="$REPO/playground/Reports/robocasa365-baseline-60k-epochfix-target50-16ppu-20261209-101511"
export BASELINE_RUN="$REPO/playground/Checkpoints/robocasa365-baseline-resume45k-to100k-epochfix-16ppu-20261208-234527"
export V12_RUN="$REPO/playground/Checkpoints/robocasa365-v12-scene64-fresh150k-epochfix-16ppu-20261208-234527"
```

- `TRAIN_SRC`：当前 baseline 和 v1.2 共用的、已修复 epoch 问题的冻结训练源码。
- `EVAL_SRC`：30K、45K、60K 评测共用的冻结评测源码；目录名称中的 30K 不限制评测权重步数。
- `TRAIN_REPORT/baseline`、`TRAIN_REPORT/v12`：各自完整配置、启动脚本、提交描述和检查记录。
- 实际任务在 `context.json` / `job.json` 中指定源码位置；仅依据 Git 分支名或 commit 不足以重建包含未提交改动的历史版本。
- 冻结源码不原地修改。派生实验使用新配置、新 run ID、新输出目录。

## 2. 训练与评测代码入口

### 训练：以下路径相对 TRAIN_SRC

| 文件 | 职责 |
|---|---|
| `starVLA/training/train_starvla.py` | 训练循环、优化器、LR 调度、保存、完整 state 恢复 |
| `starVLA/dataloader/robocasa_native.py` | 任务与窗口采样、视频读取、动作标签、worker 生命周期 |
| `starVLA/robocasa_contract.py` | 原生动作契约、min-max 归一化和逆变换 |
| `starVLA/model/framework/VLM4A/QwenPI.py` | Baseline 模型 |
| `starVLA/model/framework/VLM4A/DualStreamQwenPI.py` | v1.2 框架入口 |
| `starVLA/model/modules/vlm/QWen3DualStream.py` | 多视角 VLM 接口及新增参数初始化 |
| `starVLA/model/modules/vlm/qwen3_vl_dual/modeling_qwen3_vl.py` | scene tokens 和多视角交互实现 |
| `starVLA/training/trainer_utils/group_cosine.py` | 分组 cosine 学习率 |
| `examples/simBenchmarks/Robocasa_365/tools/prepare_aligned.py` | 当前动作接口对应的数据准备入口 |
| `tests/test_robocasa_epoch_workers.py` | 跨 epoch 采样与恢复位置回归测试 |

### 评测：以下路径相对 EVAL_SRC

| 文件 | 职责 |
|---|---|
| `examples/simBenchmarks/Robocasa_365/eval_files/parallel_eval.py` | 并行仿真、动态任务队列、恢复与结果汇总 |
| `examples/simBenchmarks/Robocasa_365/eval_files/parallel_server.py` | PPU 模型推理服务 |
| `examples/simBenchmarks/Robocasa_365/eval_files/model2robocasa365_interface.py` | 图像、语言、动作字段和执行长度对接 |
| `examples/simBenchmarks/Robocasa_365/eval_files/simulation_env.py` | 任务计划、分组及回合上限接口 |
| `deployment/model_server/policy_norm_processor.py` | 加载权重对应统计量、动作反归一化 |
| `examples/simBenchmarks/Robocasa_365/eval_files/pai_parallel/launch.sh` | 安装依赖、解包仿真运行时、启动节点 |
| `examples/simBenchmarks/Robocasa_365/eval_files/pai_parallel/run_node.py` | 启动各卡模型服务和仿真 worker |
| `examples/simBenchmarks/Robocasa_365/eval_files/pai_parallel/requirements.txt` | 推理侧附加依赖 |

## 3. 数据与输入

- 数据集：RoboCasa365 target50 human，50 个任务、25,307 条轨迹、14,957,899 帧。
- 50 步完整动作窗口：13,717,857 个。
- 数据根目录：`/mnt/workspace/Native_Policy/user/hjz/datasets/robocasa365_target50_v3`。
- 当前 manifest：`$TRAIN_REPORT/baseline/data_assets/manifest.json`；v1.2 使用相同内容的 manifest。
- manifest 的数组缓存目录：
  `$REPO/playground/Reports/robocasa365-target50-baseline-v12-64-100k-20261202-145823/data_assets/arrays`。
- manifest 中记录了 source_root、cache_root、各轨迹视频路径、时间偏移和窗口数。迁移到其他机器时，这些路径也必须对应，不能只改 YAML 的 data_root_dir。
- 输入三路相机，顺序为：
  `robot0_agentview_left`、`robot0_agentview_right`、`robot0_eye_in_hand`。
- 模型输入图像尺寸：224 × 224；仿真原始渲染尺寸与模型输入尺寸是不同的参数。
- 使用原始任务指令，`CoT_prompt: "{instruction}"`。
- **不输入 state**：`use_state=false`、`include_state=false`、`state_dim=0`。
  统计文件中可能仍保留 proprio 字段，这不代表模型实际使用了 state。

采样方式：先以相同概率抽取 50 个任务之一，再均匀抽取该任务内所有有效动作窗口。
这是任务均衡采样，不是先均匀抽轨迹；长轨迹因为有效窗口多，会被更频繁地选中。
完整窗口不跨轨迹，不做末尾补齐。

## 4. 动作接口、归一化与窗口

### 4.1 原生 12 维动作

数据源动作字段：

| 数据源索引 | 字段 | 含义 |
|---|---|---|
| 0:4 | base_motion | 底盘/躯干控制，共 4 维 |
| 4 | control_mode | -1 为手臂模式，+1 为底盘模式 |
| 5:8 | end_effector_position | 末端位置增量 |
| 8:11 | end_effector_rotation | 末端旋转增量，3 维 rotation vector |
| 11 | gripper_close | -1 张开，+1 闭合 |

模型内部顺序为：
`[eef_xyz(3), eef_rotvec(3), gripper(1), base_torso(4), mode(1)]`。

从数据源到模型的重排索引为：
`[5,6,7,8,9,10,11,0,1,2,3,4]`。
模型中的夹爪、控制模式索引为 6、11。评测接口把输出重新组织为 Gym 的命名字段。

动作保持原生逐步控制命令：不转换成 UMI 四元数动作，也不把整个 chunk 重锚定到第一个决策时刻。

### 4.2 全局逐维 min-max

使用 target50 全量数据的固定统计量，对全部动作字段做 min-max：

```text
normalize(a)   = 2 * (a - min) / (max - min) - 1
denormalize(x) = (x + 1) / 2 * (max - min) + min
```

- 不是 mean/std，也不是分位数归一化。
- 不是每个任务或每个 chunk 单独统计。
- min == max 的恒定维度归一化为 0，逆变换恢复原常数。
- 这两个变换函数不执行 clipping。
- 当前保存统计中，非恒定动作维度 min/max 为 -1/+1，一维为常量 0；非恒定维度的变换数值上相当于恒等映射。
- 夹爪和控制模式训练标签保留 -1/+1；反归一化后由 Gym 转换器按阈值 >=0.5 转为 +1，否则为 -1。不要额外把训练标签改成 0/1。
- 使用与权重匹配的 `dataset_statistics.json`，避免拿旧 binary01 接口统计或其他数据集统计替换。
- 当前契约名称：`robocasa365-native-minmax-v2`。

### 4.3 预测与执行

| 参数 | 设置 |
|---|---|
| action_horizon | 50 |
| future_action_window_size | 49 |
| action_start_offset | 0 |
| 训练标签 | `action[t:t+50]` |
| 每次实际执行 | 前 16 步，然后重新观测和预测 |
| 控制频率 | 20 Hz |
| 预测时域 / 执行时域 | 约 2.5 秒 / 0.8 秒 |

评测从 checkpoint 元数据读取执行长度；本次应为 16。
历史脚本曾把结果 manifest 的 action_steps 字段固定写成 8；本文 EVAL_SRC 已修正为读取实际值。

## 5. 当前训练配方

| 参数 | Baseline | v1.2 多视角 |
|---|---|---|
| framework | QwenPI | DualStreamPI |
| 预训练骨干 | Qwen3-VL-2B-Instruct | 相同 |
| scene tokens | 0 | 64 |
| 多视角融合 | 无新增交互模块 | cross_attention_ffn |
| 总训练步数 | 100K | 150K |
| 卡数 / 每卡 batch / 梯度累积 | 16 / 16 / 1 | 相同 |
| global batch | 256 | 256 |
| 原有骨干峰值 LR，包含原有 ViT | 1e-5 | 1e-5 |
| 动作头峰值 LR | 1e-4 | 1e-4 |
| 新增多视角参数峰值 LR | — | 1e-4 |
| Warmup | 5,000 步 | 5,000 步 |
| 调度 | 分组 cosine，100K 时到 1e-6 | 分组 cosine，150K 时到 1e-6 |
| 优化器 | AdamW，betas=(0.9,0.95)，eps=1e-8 | 相同 |
| 实际优化器 weight decay | 1e-8 | 相同 |
| 梯度裁剪 | 1.0 | 相同 |
| 精度 / 分布式 | BF16 / DeepSpeed ZeRO-2 | 相同 |
| Gradient checkpointing | 全部关闭 | 全部关闭 |
| decoder_input_norm | layer_norm | layer_norm |
| cross_condition_norm | layer_norm | layer_norm |
| Flow Matching repeat / 推理步数 | 1 / 4 | 相同 |
| 训练 seed / 动作头 seed | 42 / 43 | 相同 |
| 数据 workers / persistent_workers | 4 / false | 相同 |
| prefetch_factor | 2 | 2 |
| 权重保存 | 每 15K，另保存最终步 | 相同 |
| 保留策略 | 全部模型权重，完整 state 仅保留最新一次 | 相同 |
| 日志 | SwanLab，指标每 10 步记录 | 相同 |

v1.2 的交互层索引为 [5,11,17,23]，16 个 attention heads，FFN intermediate_size=4096，attention_dropout=0。
scene token 参数 `shared_init` 和 `interaction_stages` 分别设置 LR=1e-4，覆盖其所在骨干的 1e-5。
两个 patch 残差输出投影 `o3`、`patch_ffn_fc2` 使用 std=1e-4 的近零权重初始化，bias=0。
这是 v1.2 的初始化方式，不使用旧 gated 版本的 gamma。

当前 baseline 已从旧运行的 45K 完整 state 恢复，继续到总计 100K；v1.2 是重新从预训练骨干和新动作头开始的 150K。
两者总训练预算不同；比较架构时可另外对齐相同步数的 checkpoint。

## 6. Worker epoch 修复与恢复训练

问题：persistent worker 保留进程内 dataset 副本，主进程更新 epoch 后，worker 可能仍按 epoch=0 抽样。
即使 shuffle=True，也只是打乱固定的“索引 -> 底层样本”映射顺序。

当前修复：
- loader 从配置读取 persistent_workers，默认 false；两条任务显式设为 false。
- 每轮重建 worker，从而拿到新的 dataset epoch；四进程并行和预取继续保留。
- 本配置每轮 DataLoader 为 53,585 步。
- baseline 的严格恢复使用 sampler 层跳过已消费 batch，不重新解码前 45K 步的视频。
- 已验证关闭 persistent workers 后跨 epoch 映射更新，以及旧 persistent-worker 任务在 epoch 0 中途恢复的剩余样本序列一致。

恢复区别：
- `steps_N_pytorch_model.pt`：用于评测或权重初始化。
- `steps_N/`：完整训练 state，包括模型、16 卡优化器分片、scheduler、随机状态和 trainer 数据位置。
- baseline 的恢复 LR 曲线延续原训练，不重新 warmup。
- 本项目 `is_resume: true` 会从当前输出目录的 checkpoints 查找恢复点。
  不能把完整 state 目录当成普通 pretrained_checkpoint 权重文件。

参考测试：
`tests/test_robocasa_epoch_workers.py`、`tests/test_robocasa_aligned.py`、`tests/test_robocasa_native.py`。

## 7. 环境与启动方式

### 7.1 已验证的 PPU 环境

镜像：

```text
egslingjun-registry.cn-wulanchabu.cr.aliyuncs.com/egslingjun/training-xpu-pytorch:26.04.post1
```

当前运行记录的主要依赖：

```text
torch==2.9.0+ali.10.ppu2.1.0.cu130
torchvision==0.24.0+7a9db90
torchaudio==2.9.0+eaa9e4e
transformers==4.57.6+ali
accelerate==1.11.0+ali
deepspeed==0.18.8+ali
triton==3.5.0+ppu2.1.0.cu130
```

额外依赖见训练 report 的 requirements-ppu.txt；已运行环境快照见：
`$BASELINE_RUN/launch/packages.txt`、`core-constraints.txt`。
启动脚本会锁住镜像内的核心依赖，再安装附加包。

本机验证在 `starvla-pai-check` 容器内进行，Docker 路径：
`/etc/dsw/runtime/export_bin/docker`。其他硬件/镜像需要单独适配；不要直接覆盖 PPU 版 Torch。

### 7.2 训练启动入口

完整参考文件：

```text
$TRAIN_REPORT/baseline/train.yaml
$TRAIN_REPORT/baseline/launch.sh
$TRAIN_REPORT/baseline/job.json
$TRAIN_REPORT/v12/train.yaml
$TRAIN_REPORT/v12/launch.sh
$TRAIN_REPORT/v12/job.json
```

launch.sh 负责依赖、SwanLab、离线模型加载、环境检查和 torchrun。实际训练入口为：

```bash
# 在依赖、环境变量、数据挂载均按 launch.sh 配好后的 16 卡容器内：
cd "$TRAIN_SRC"
python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=16 --max-restarts=0 \
  starVLA/training/train_starvla.py --config_yaml "$YOUR_TRAIN_CONFIG"
```

YOUR_TRAIN_CONFIG 必须是为新实验准备的配置。
从头复现 baseline 时，复制配置后设置新的 run_id/output，并设 is_resume=false、pretrained_checkpoint=null。
恢复时需准备与卡数匹配的完整 state，并确认日志显示 Strict resume done，而非 weights-only 初始化。
派生任务的 context.json、preflight.py 和 source_manifest.json 需与实际路径、启动方式一致；原 report 的 preflight 与原任务绑定。

使用自己的 SwanLab 凭据，文档不包含密钥。原 launch.sh 通过 SWANLAB_API_KEY_FILE 读取已有凭据文件。

### 7.3 仿真运行时和资源

仿真运行时：

```text
$REPO/playground/Artifacts/robocasa365_parallel_runtime_20261204/runtime.tar.gz
$REPO/playground/Artifacts/robocasa365_parallel_runtime_20261204/manifest.json
```

资产目录：

```text
/mnt/workspace/Foundation_Model_Merge/user/lss/robocasa-deps/robocasa-main/robocasa/models/assets
```

运行时 manifest 记录 RoboScope commit 和实际应用的补丁校验值，涉及 EGL 上下文、binding_utils、counter、fixture_stack。
实际评测将模型服务和仿真放在两个 Python 环境：
- 模型：/opt/ac2/bin/python；
- 仿真：/opt/rc365-sim/bin/python，配合 /opt/robocasa、/opt/robosuite、/opt/rc365-extra。

launch.sh 会将运行时解包到 /opt 等绝对路径，请在匹配的专用容器内使用。
当前流程使用 Mesa 软件渲染，并行来自多个仿真进程和独立模型服务；没有启用 PPU 硬件渲染加速。

### 7.4 评测启动示例

以下示例用于匹配镜像和挂载的独立 **16 卡 PPU 容器**。
需要容器具备安装系统依赖和解包运行时的权限。修改 RUN_ROOT 为自己的新目录。

```bash
export SOURCE="$EVAL_SRC"
export RUNTIME_BUNDLE="$REPO/playground/Artifacts/robocasa365_parallel_runtime_20261204"
export ASSETS=/mnt/workspace/Foundation_Model_Merge/user/lss/robocasa-deps/robocasa-main/robocasa/models/assets
export CKPT_PATH="$BASELINE_RUN/checkpoints/steps_60000_pytorch_model.pt"
export RUN_ROOT="$REPO/playground/Evaluation/colleague-baseline60k-$(date +%Y%m%d-%H%M%S)"
export NUM_CARDS=16 SIM_WORKERS=320 ENVS_PER_WORKER=1
export EPISODES_PER_TASK=50 EPISODE_WINDOW=5
export BASE_PORT=5790 LP_NUM_THREADS=1 WORKER_START_INTERVAL=1
unset TASKS MAX_STEPS RESUME PREPARE_ONLY
bash "$SOURCE/examples/simBenchmarks/Robocasa_365/eval_files/pai_parallel/launch.sh"
```

- 16 个模型服务，每卡 20 个仿真 worker，共 320 个；每 worker 一个环境。
- target50：18 个原子任务、16 个已见组合任务、16 个未见组合任务。
- 每任务 50 回合，共 2,500 回合。
- seed=7，使用配套运行时的官方逐任务 horizon；不统一覆盖 MAX_STEPS。
- EPISODE_WINDOW=5 是任务队列每块的回合数，与 action_horizon=50、执行 16 步是不同参数。
- 初始场景和策略噪声具有确定的种子规则；保持源码、运行时及 seed 一致才适合直接比较。
- 正式全量流程默认不保存视频。

集群任务的完整资源和环境变量见 `$EVAL_REPORT/job.json`。
本项目任务使用 PPU quota、优先级 6；不要原样复用历史 receipt 或提交到 A100。
迁移时需用自己获授权的工作空间、资源和 NAS 挂载，并为新任务创建新名称与回执目录。

## 8. 输出文件与已完成参考结果

模型输出目录需同时保留 config.yaml / config.full.yaml、dataset_statistics.json 和 checkpoints 下的权重。
评测服务会根据 checkpoint 所在目录定位配套配置、统计量；不要只复制单个 pt 文件后丢失这些文件。

评测 RUN_ROOT 下：
- bootstrap.log：环境准备与总体进程日志；
- server-00.log 等：各卡模型服务日志；
- resources.jsonl：进程、内存、服务退出状态；
- results/manifest.json：实际 checkpoint、动作接口、任务计划、种子与运行标识；
- results/summary.json：实时/最终统计，必须检查 complete；
- results/episodes/：每回合记录；
- completion.json：全矩阵完成标记及结果。

已完成的相同配方 baseline：

| 指标 | 30K | 45K |
|---|---:|---:|
| 总成功率 | 11.40% (285/2500) | 19.88% (497/2500) |
| 原子任务 | 25.22% (227/900) | 35.56% (320/900) |
| 已见组合任务 | 5.13% (41/800) | 11.38% (91/800) |
| 未见组合任务 | 2.13% (17/800) | 10.75% (86/800) |
| OpenDrawer | 34% (17/50) | 78% (39/50) |

结果目录分别为：

```text
$REPO/playground/Evaluation/robocasa365-baseline-h50-nostate-30k-target50-16ppu-20261208-130002/
$REPO/playground/Evaluation/robocasa365-baseline-h50-nostate-45k-target50-16ppu-auto-20261208/
```

45K 在首轮数据迭代边界之前保存，不涉及跨 epoch 重复映射。
60K 权重来自修复后续训，评测配置位于 EVAL_REPORT；截至本文整理时已提交，未在此列为已完成成绩。
OpenDrawer 单任务过拟合实验的 76% 是另一种数据训练范围，不能当作全任务联合训练的同一对照。

## 9. 复现失败时优先核对

1. **模型和配置是否匹配**：QwenPI baseline / DualStreamPI v1.2，checkpoint 对应的 config 与统计文件是否齐全。
2. **动作接口**：12 维字段重排、rotation vector、原生控制增量、夹爪和模式 -1/+1 标签。
3. **归一化**：当前 native-minmax-v2，固定全局 min/max，反归一化不自行裁剪、不额外二值化。
4. **窗口**：预测 50、执行 16；确认实际 server metadata 和 results/manifest.json。
5. **输入**：三相机顺序与 224×224 尺寸，原始语言指令，state 关闭、两个 LayerNorm 保留。
6. **数据**：manifest 与 source_root/cache_root/视频时间偏移一致；解码报错时查看对应视频时间点。
7. **仿真环境**：运行时补丁、assets、Gym wrapper、task registry 和逐任务 horizon 一致。
8. **采样**：num_workers=4、persistent_workers=false；跨 epoch 后底层样本映射应更新。
9. **训练恢复**：完整 state 与 weights-only 初始化区分，卡数、optimizer、scheduler 与恢复点一致。
10. **成绩口径**：complete=true 的 2,500 回合结果再做最终比较；进行中的任务类别比例不均衡。

向同事反馈问题时，优先附上：train.yaml、checkpoint 路径、dataset_statistics.json、评测 manifest、bootstrap.log / 对应 server log、失败回合 JSON。
