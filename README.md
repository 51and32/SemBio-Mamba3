# SemBio-Mamba3

离线重建六路 IMU 中全程失效的一路。工程包含 17 路语义预训练、五路可见输入的语义蒸馏、基础及完整生成器、TransPose 反馈的六权重 DDPG、整序列重建和信号评价。正式配置调用官方 Mamba-3 SISO。Windows 检查走独立的 CPU 调试配置。

## 迁移到 Linux

把 **整个 SemBio-Mamba3 文件夹**复制过去。随工程已有本机发现的 17 路 DIP-IMU、审计、预处理数组和伪标签。保留目录层次。激活 Linux 主机已有的训练环境后，从工程根目录执行：

```bash
python scripts/check_environment.py
python -m pip install --dry-run -r requirements.txt
python -m pip install -r requirements.txt
```

PyTorch CUDA、Triton、Mamba-3 要和目标机的 Python、PyTorch ABI、CUDA 及驱动相容。先看 [官方安装说明](https://github.com/state-spaces/mamba/tree/v2.3.2.post1#installation) 和 [v2.3.2.post1 发布页](https://github.com/state-spaces/mamba/releases/tag/v2.3.2.post1)。评估与现有环境的兼容性后选择匹配的标记 wheel 或按该版本官方说明源码构建。有 CUDA Torch 的前提下，可先检查 pip 解析结果：

```bash
python -m pip install --dry-run mamba-ssm==2.3.2.post1
python -c 'from mamba_ssm import Mamba3; import torch; print(Mamba3, torch.cuda.get_device_name())'
python -m pytest -q
python scripts/profile_model.py --stage baseline --config configs/main.yaml
```

先在目标机做前向、反向及显存验证。未安装兼容的官方内核时，正式配置会报错。实际首批次显存由 profile 输出报告。若需要调整 batch 或梯度累积，可在首跑前用继承配置覆盖 `train.batch` 和 `train.accumulation`。

## 数据和权重

| 所需文件 | 工程内位置 | 来源和用途 |
| --- | --- | --- |
| DIP-IMU 17 路原始数据 | `data/raw/DIP_IMU/s_01/01.pkl` 等 | 本机已复制 61 段。重新下载时登录 [DIP 下载页](https://dip.is.tue.mpg.de/download.php)，解压 DIP_IMU.zip 内的受试者目录 |
| SMPL v1.0.0 男性 10 betas | `assets/smpl/SMPL_male.pkl` | [SMPL 官方下载](https://smpl.is.tue.mpg.de/download.php)，选择 SMPL for Python 2.7 的 10 shape PCs 版本。TransPose、PIP、下游度量和校准使用 |
| TransPose 官方源码和权重 | `external/TransPose/net.py`、`external/TransPose/data/weights.pt` | [官方仓库](https://github.com/Xinyu-Yi/TransPose)、[官方权重](https://xinyu-yi.github.io/TransPose/files/weights.pt) |
| DIP 官方源码、预训练模型 | `external/dip18/`、`external/dip18/train_and_eval/models/` | [DIP 代码](https://github.com/eth-ait/dip18/tree/master/train_and_eval)、[DIP 下载页](https://dip.is.tue.mpg.de/download.php)。用隔离的 TensorFlow 1.x 环境 |
| PIP 源码、权重、物理模型 | `external/PIP/`、`external/PIP/data/weights.pt`、`external/PIP/models/` | [PIP 说明](https://github.com/Xinyu-Yi/PIP)、[权重](https://xinyu-yi.github.io/PIP/files/weights.pt)、[URDF](https://xinyu-yi.github.io/PIP/files/urdfmodels.zip)。需 RBDL Python 绑定 |
| 生物力学参数 | `assets/calibration/dipimu.json` | 已生成，包含六路安装参数和 9 个关节软约束。[校准来源与验证](docs/BIOMECHANICAL_CALIBRATION.md) |

`python scripts/check_environment.py` 列出本地存在的文件。依赖与状态见 [实现状态](docs/IMPLEMENTATION_STATUS.md) 和 [开源调研](docs/OPEN_SOURCE_RESEARCH.md)。

## 实验命令

已经随工程提供审计、预处理和语义索引，可以从 `semantic` 开始。以下命令由你在 Linux 上手动启动：

```bash
bash scripts/run_main_experiment.sh configs/main.yaml semantic
```

该入口按语义预训练、语义蒸馏、基础生成器、完整生成器、DDPG、TransPose 评估顺序运行。想单独跑基础网络时，使用 `python train_generator.py --baseline --config configs/main.yaml`。从已有阶段的上一个完整 epoch 恢复，例如 `bash scripts/run_main_experiment.sh configs/main.yaml generator --resume`。需要重导数据时，配置新的 `paths.processed` 再依次运行 `scripts/inspect_dataset.py`、`scripts/preprocess_dipimu.py`、`scripts/build_semantic_dataset.py`。需要新实验时配置新的 `paths.run`，然后按阶段生成对应权重。

```bash
python evaluate.py --config configs/main.yaml --models complete placeholder baseline generator ddpg --pose transpose --plots
python scripts/plot_training.py --config configs/main.yaml
python inference.py --config configs/main.yaml --input imu6.npz --failed 5 --output reconstructed.npz
```

推理 NPZ 中 `acc` 为 `[T,6,3]`，`ori` 为 `[T,6,3,3]`，顺序由传感器配置指定。失效路可以写 NaN。输出保留五路正常输入的数值及浮点类型，仅补回指定路。样本覆盖、评价口径和已知差异见 [数据协议](docs/DATA_PROTOCOL.md)。
