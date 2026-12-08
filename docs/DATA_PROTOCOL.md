# DIP-IMU 数据、坐标系与下游协议

## 本机找到的数据

发现目录位于 Windows 的 Downloads，本工程已经复制其中 61 个 17 路原始 pickle、`metadata.txt` 和 `overview_of_published_data.txt`。本机内层 DIP_IMU.zip 的 ZIP 中央目录同样有 61 个受试者 pickle，而发布说明称有 64 段、339,295 帧。实际 pickle 审计为 10 位受试者、317,572 帧。两组数字需在实验报告中保留区别。官方说明的“60 GHz”是书写问题，主配置按 60 帧/秒处理。记录的 `imu_acc`、`imu_ori` 和 `gt` 在首轴上等长，文件的字段和缺失分布见审计 JSON。SMPL `gt` 来自 17 路 SIP 拟合，结果表应标注为 SIP 参考姿态。原始测量来源见 [DIP 论文](https://arxiv.org/abs/1810.04703)。

目标索引为 [7, 8, 11, 12, 0, 2]，对应发布说明的 lelbow、relbow、lknee、rknee、head、belly。实验表使用左/右前臂、左/右小腿、头部、骨盆，分别是网络使用的功能命名。belly 是实际测量位置标签，作为骨盆参考使用。说明把 13、14 均写为 lwrist，语义词表保留 wrist_13 和 wrist_14。SMPL 关节对应是骨段代理，虚拟传感器使用时需要标定。在原始发布数据已经对齐的通用坐标中传递加速度和方向，[TransPose 读入源码](https://github.com/Xinyu-Yi/TransPose/blob/main/preprocess.py)采用同一索引。原始精确单位、比力/重力处理和帧定义需结合源数据进一步确认。代码不做重力减法、重采样或需要真实骨盆的输入变换，图表在校准前标作 archive units。

## 划分与有效帧

先按受试者分割 s_01–s_07、s_08、s_09–s_10，再在训练受试者内按完整原始记录划出反馈集。用固定种子及文件顺序选择记录。按文件哈希检查重复，任何训练窗口都在一段原始序列内，重叠片段只存在于同一 split。标签阈值和训练归一化仅由梯度训练集拟合。验证有独立语义派生标签供前两阶段选模。反馈和测试没有语义标签文件。

参照 TransPose 裁剪两端各 6 帧，保守修复最多 4 帧的短缺口。无效旋转使用最近有效矩阵；镜像、缺损或明显偏离 SO(3) 的矩阵会计为无效。保留测量掩码，修补目标帧不贡献信号重建评分。未修复的缺口会让整段退出当前版本的预处理。当前得到梯度 17、反馈 2、验证 2、测试 16 段。放弃的 24 段见 `data/processed/main/manifest.json`。如果要改变缺口策略或让基础模型保留只在非目标通道缺帧的录制，应单独确认评价与训练覆盖协议，建立新的处理目录，对所有对照组统一使用。

输出的序列时间范围对应裁剪后的录制。推理用同一失效索引贯穿全段，重叠加速度求带权平均，旋转融合后投影到 SO(3)，并原样返回五路观测。正式信号表每条记录及失效位置只评一次融合结果，汇总为记录宏平均。信号方向和派生角速度分别用度、度/秒。谱误差按连续有效区间计算，频谱诊断图显示补齐后的连续时间轴。

## 外部姿态模型

- TransPose 用官方 `normalize_and_concat` 把完整的六路 IMU 转成 72 维输入，在补齐以后才引用骨盆。需要 SMPL v1.0.0 男性 10 shape PCs 文件以及兼容的 SciPy、Chumpy。旧版 SMPL pickle 的反序列化可能受 Python、NumPy、Chumpy 版本影响，先核查已有环境；有此问题时在单独已有兼容环境中验证合法转换或适配，保留原下载的权重。
- DIP 和 PIP 走独立进程，复制 `configs/pose_evaluation.example.yaml` 为自己的配置并填写已准备好的解释器及 DIP checkpoint 目录。PIP 在自己的目录下读取 `models/physics.urdf`、`models/plane.urdf` 和 `models/plane.obj`。PIP 使用固定中性初始关节姿态，以防测量每组时从 SIP 参考获取真实第一帧。
- DIP 的预训练包从 [DIP 官方下载](https://dip.is.tue.mpg.de/download.php) 页面取得，把包含 config.json、stats.npz、checkpoint 和 TensorFlow 权重的模型目录置于 `external/dip18/train_and_eval/models/`。优先核对合成 AMASS 训练的公开模型。DIP 的微调示例用到 DIP-IMU，README 还展示把测试 NPZ 用作早停验证的命令。使用前核对每个 checkpoint 的训练、归一化和选模记录；在有明确证据前不要将其写成无泄漏对照。TransPose/PIP 权重也需核对其训练集来源。
- 统一调用 TransPose 的 FullMotionEvaluator，按照其官方方式置为单位阵的关节索引为 0、7、8、10、11、20–23。以零形状系数计算 SMPL，位置和 mesh 做根节点对齐。SIP 为 [1,2,16,17] 的全局旋转角度误差，Angular 为全部 24 关节的全局旋转角度误差。MPJPE 与 Mesh Error 使用厘米，Jitter 使用 100 m/s³。DDPG 反馈单独使用非根局部姿态测地均值和根位置对齐 MPJPE，不在目标未知的全局平移上评分。

## 校准文件

正式生成器读取 `assets/calibration/dipimu.json`。当前文件已包含训练子集拟合的安装参数和有来源的关节软约束，详见 [校准来源与验证](BIOMECHANICAL_CALIBRATION.md)。更换数据或骨架后需要重新拟合安装参数。此时先确认加速度单位、共同坐标系和重力处理，再从工程根目录执行：

```bash
python scripts/fit_virtual_mounts.py --config configs/main.yaml --confirmed-source "填入确认依据"
```

该命令只用梯度训练记录，输出 `assets/calibration/dipimu.candidate.json`。它以 SMPL 中性骨架为起点，对恒定 mount 旋转做 SO(3) 投影平均，用相对位置中央差分及鲁棒最小二乘拟合局部安装偏移，记录拟合前后残差及条件数。检查刚性近似、位置与单位后，再填写关节限制并保存为正式文件。

`dipimu.example.json` 给出字段结构。rest_joints_m 为 [24,3]；offset_m 为 [6,3]，按目标 IMU 顺序给出骨段局部米制偏移；mount_R 为 [6,3,3]，从传感器表示到骨段的固定安装关系，使虚拟方向为 R_bone @ mount_R。每个 joint_limits 条目包含 joint（SMPL 非根节点索引）、basis（3×3 的解剖局部基底）、min_deg、max_deg（各三个，约束的是转轴向量的局部分量）和 source（来源及轴约定）。关节文献中的临床角度与旋转向量分量需要先核对定义或经验证地转换。空白阈值不参与训练。

PIP 与 DIP 的离线输入、配套版本和权重及正式训练代码尚需在目标机联调。正式结果仅来自真实数据和 Linux CUDA 主配置。
