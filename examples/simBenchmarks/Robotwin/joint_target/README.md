# RoboTwin 2.0 Clean 全任务 Joint Target 训练

从仓库根目录运行。两个配置各自使用单机 8 卡，单卡 BS 16，全局 128，BF16、ZeRO-2、不开梯度检查点，150K 步，每 15K 保存一次权重，只滚动保留最新完整 state。请为每次新的训练选择空的输出目录。不要在同一组 GPU 上同时运行两个训练命令。

```bash
export ROBOTWIN_DATA_ROOT=/data/RoboTwin2.0
export QWEN3_VL_PATH=/models/Qwen3-VL-2B-Instruct
export ROBOTWIN_RUN_ROOT=/data/runs/robotwin-h50
run=examples/simBenchmarks/Robotwin/joint_target/run.sh

bash "$run" prepare
bash "$run" native
# 另一组实验使用 bash "$run" mv12
```

- 数据目录为 `$ROBOTWIN_DATA_ROOT/dataset/<task>/aloha-agilex_clean_50/{data/episode0.hdf5,instructions/episode0.json,...}`。使用原始 HDF5 和 seen 指令。首次在目标机器生成索引和统计文件，数据路径或文件改变后请换新的运行根目录重新准备。
- 使用原始 Qwen3-VL-2B-Instruct 和新动作头。保留模型路径中的 `Qwen3-VL`，用于原生模型分派。多视角 v1.2 使用 64 个共享 token，在视觉层 5、11、17、23 进行交互。
- 原训练环境关键版本为 torch 2.8.0+cu128、transformers 4.57.6、accelerate 1.5.2、deepspeed 0.17.6、swanlab 0.10.5、h5py 3.12.1。使用已有 StarVLA 环境，另需 OpenCV、Pillow、NumPy 和 OmegaConf。启动脚本调用仓库已有的 SwanLab 版本检查脚本，默认本地记录。在线记录可自行设置 SWANLAB_MODE=online 并登录。
- 训练入口为 train_entry.py，使用 padded_joint_data.py 的 H50 视图。paired_data.py 提供任务均衡有放回采样和底层数据访问。底层共享索引含旧的 H16 EEF 统计，训练实际使用 joint_action/vector 和单独生成的 paired.json。每个窗口读取三路 RGB 和语言，不输入 state。观测 t 监督 t+1 到 t+50，越界处重复末帧并计入 loss。
- 关节按左 6、左夹爪、右 6、右夹爪排序。action_contract.py 将 12 个关节按所有示范第 1 帧至末帧的极值映射到 [-1,1]，两个夹爪按大于 0.5 二值化。部署时使用对应统计量解码。
- 本目录保留正式训练快照的独立入口和训练参数，去掉了原集群作业提交、私有挂载和账号配置。数据、预训练权重、运行产物及凭据不随代码提交。
