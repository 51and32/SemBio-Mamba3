# SemBio-Mamba3

离线重建六路 IMU 中完全失效的一路。主实验保留 Linux CUDA、BF16、官方 Mamba-3 SISO 和梯度检查点。流程依次使用 17 路完成语义预训练、用五路完成学生蒸馏、训练重建模型、拟合生物力学校准、用冻结 TransPose 训练 DDPG，最后用同一套权重评价六种失效。

## 在原 Linux 主机运行

复用原有 Python、CUDA PyTorch、官方 Mamba-3 环境。先对照项目配置和实际 GPU 显存。标准 RTX 4080 SUPER 为 16 GB 显存，32 GB 的实际含义以主机查验为准。默认 batch 8、梯度累积 4、BF16、长度 240、步长 120，显存依目标机实测调整。 [NVIDIA 规格](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4080-family/)

    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    python scripts/check_environment.py --require-formal --config configs/main.yaml
    python -m pytest -q

依赖缺项可用 requirements.txt 检查。CUDA PyTorch、Triton、TileLang 和 mamba-ssm 建议沿用通过正式测试的组合。兼容性验证使用 Python 3.10、PyTorch 2.9.1+cu126、mamba-ssm 2.3.2.post1、Triton 3.5.1 与 TileLang 0.1.8。 [Mamba-3 发布说明](https://github.com/state-spaces/mamba/releases/tag/v2.3.2.post1)

| 本地资产 | 默认位置 |
| --- | --- |
| 授权 DIP-IMU 原始 17 路 pickle | data/raw/DIP_IMU/s_01/01.pkl 等。按受试者目录解压 |
| SMPL v1.0.0 男性模型，10 betas | assets/smpl/SMPL_male.pkl |
| TransPose 官方权重 | external/TransPose/data/weights.pt |
| 可选 PIP 权重、物理资产、单独解释器 | external/PIP/data/weights.pt、external/PIP/models/、configs/pose_evaluation.example.yaml |

克隆提供代码、配置与第三方源代码。数据、权重和 SMPL 需从原实验主机拷贝或按官方方式取得。 [DIP 下载](https://dip.is.tue.mpg.de/download.php) · [SMPL 下载](https://smpl.is.tue.mpg.de/download.php) · [TransPose 权重](https://xinyu-yi.github.io/TransPose/files/weights.pt) · [PIP 资源](https://github.com/Xinyu-Yi/PIP)

## 训练与恢复

新版默认写入 data/processed/main_v2 和 runs/main_v2。使用原始归档重新预处理、构造标签并训练。批量命令会在固定权重完整生成器之前，用梯度训练区间重新拟合虚拟传感器、关节约束及语义条件协调统计。物理阶段使用 m/s² 并独立记录冻结验证的角度与相对加速度。 [物理标定](docs/BIOMECHANICAL_CALIBRATION.md)

    bash scripts/run_main_experiment.sh configs/main.yaml audit
    python scripts/profile_model.py --config configs/main.yaml --stage baseline
    python scripts/profile_model.py --config configs/main.yaml --stage generator

第二、三条命令在相应数据或前序 checkpoint 就绪后独立测量一次优化器更新。generator profile 需要 baseline、学生和新版校准。

恢复必须使用同一份配置及派生文件。已跑完后续阶段的目录，建议用单阶段命令恢复。

    python train_generator.py --config configs/main.yaml --resume
    bash scripts/run_main_experiment.sh configs/main.yaml generator --resume

正式评价产出信号、姿态、动作协议类别、六路汇总、最差失效位和整序列图。如 DDPG 无候选通过验证，最终部署包保留通过选模的固定权重生成器，评价元数据会记录来源。

    python evaluate.py --config configs/main.yaml --models ddpg --pose transpose --plots --output main_report
    python scripts/plot_training.py --config configs/main.yaml

## 关节方向与运动阶段语义

已有 main_v2 预处理时，使用独立语义实验配置启动。它增加通过姿态及 IMU 一致性检查的肘膝屈伸、起止和双侧活动关系。规则、支持数量和输出路径见语义说明。 [关节语义说明](docs/SEMANTIC_KINEMATICS.md)

    bash scripts/run_main_experiment.sh configs/semantic_kinematics.yaml labels

## 部署推理

    python inference.py --bundle runs/main_v2/generator_final.inference.pt --input imu6.npz --failed 5 --output reconstructed.npz

输入 NPZ 包含 acc [T,6,3] 与 ori [T,6,3,3]，传感器顺序见 configs/sensor_config.yaml。失败索引从 0 开始，该路可使用 NaN。输出对五条观测保持输入的数值及浮点类型。部署包包含学生、生成器、IMU 排列和训练归一化参数。与推理有关的语义与图直接从五路信号和静态身体部位生成。

[数据与坐标协议](docs/DATA_PROTOCOL.md) · [算法设计](docs/ALGORITHM_DESIGN.md) · [第三方来源](THIRD_PARTY_NOTICES.md)
