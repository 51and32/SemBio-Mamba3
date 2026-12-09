# DIP-IMU 生物力学校准

新版主配置生成 data/processed/main_v2/calibration.si.json。关节方向语义配置使用 calibration.kinematics.si.json。阶段会同时写出对应的 .validation.json，记录独立验证的安装方向和相对加速度。历史 assets/calibration/dipimu.json 对应早期数据协议。

## 加速度单位与坐标

DIP 论文第 4.2 节说明加速度先去除重力，再转到 SMPL 共同坐标系。作者发布的 Xsens 采集代码直接读取 freeAcc，Xsens MTw Awinda 手册第 46 页将 FreeAcc 定义为已减重力的 m/s² 加速度。发布归档的说明把 imu_acc 与论文中的记录对应起来。依据这条来源链，imu_acc 以 m/s² 使用，比例为 **1.0**。TransPose 的除 30 在下游模型输入时执行，生物力学计算使用原 SI 尺度。 [DIP 官方介绍](https://dip.is.tue.mpg.de/) · [DIP 论文第 4.2 节](https://arxiv.org/html/1810.04703#S4.SS2) · [作者采集代码](https://github.com/eth-ait/dip18/blob/eadd5f60db8975d499651d34268ba97b5282dccc/live_demo/read_mtw.cs) · [Xsens 手册第 46 页](https://www.movella.com/hubfs/Downloads/Manuals/MTw_Awinda_User_Manual.pdf#page=46)

训练数字交叉检查固定拟合后的几何。把归档加速度分别乘 0.10197、1.0、9.80665 时，训练集 15 对传感器的相对加速度分量 RMSE 为 2.952、1.404、30.821 m/s²。比例由官方来源确定，交叉检查只用梯度训练集。

## 训练拟合与冻结验证

训练用中性 SMPL 骨架及 SIP–SMPL 局部姿态，通过正向运动学预测六个骨段的全局方向和位置。对有效帧的 R_boneᵀR_imu 取均值，再投影到 SO(3)，得到固定安装方向。短缺口修补帧不参与拟合。

安装位置以骨段原点为起点，给每个节点添加固定局部杠杆臂。用前后各两帧的中心差分计算虚拟加速度。固定骨盆为拟合参照，使用五个非骨盆节点与骨盆的实测加速度差，抵消共同平移。IRLS 对相对加速度残差使用 3 m/s² Huber 阈值与小岭项。复核冻结拟合参数，在所有 15 对节点上计算相对加速度。零杠杆臂基线使用相同骨段、噪声掩码和样本。

| 检查项 | 梯度训练 | 验证 |
| --- | ---: | ---: |
| 原始录制 / 有效区间 | 29 / 51 | 6 / 14 |
| 方向测地 RMSE（°） | 4.791 | 3.364 |
| 15 对相对加速度分量 RMSE，零偏移 → 拟合（m/s²） | 3.232 → 1.404 | 2.919 → 1.066 |
| 五对骨盆参考 RMSE，零偏移 → 拟合（m/s²） | 3.068 → 1.301 | 2.782 → 0.994 |

验证覆盖 s_08。六个安装矩阵行列式接近 +1，最大正交误差约 1.2×10⁻⁶。左小腿方向误差 RMSE 6.11°，P95 13.38°，为验证中方向残差最大的节点。报告提供逐传感器、逐对、逐录制统计和偏移向量。SIP 姿态本身使用 IMU 拟合，因此这些数值刻画冻结安装参数的留出一致性。

## 训练损失尺度

角度量用梯度训练集的方向 RMSE **0.08361 rad** 作参考。相对加速度量用训练集 15 对的分量 RMSE **1.404 m/s²** 作参考。角度项和加速度 Huber 项分别无量纲化并经 log1p 压缩，再用配置中的 0.5 / 0.5 权重形成 kinematic loss。训练和验证日志分别保留角度均值（°）、加速度分量 RMSE（m/s²）、各自样本数、无量纲分量。验证阶段只读取训练生成的尺度。

## 关节活动范围来源

| 部位 | SMPL 编号 | 范围来源和映射 |
| --- | --- | --- |
| 左右髋 | 1、2 | OpenSim Rajagopal2016 的三坐标范围，映射到 SMPL 局部旋转向量 |
| 左右膝 | 4、5 | SKEL 屈曲上限和研究中的无症状伸展范围 |
| 颈 | 12 | SKEL 头颈范围，采用 SMPL 单关节近似 |
| 左右肩 | 16、17 | OpenSim 肩部内禀角和 SMPL T 姿态零位修正 |
| 左右肘 | 18、19 | OpenSim 屈曲上限和健康肘伸展影像，依据 SMPLify-X 确定左右符号 |

这些范围作为训练软约束。 [OpenSim Rajagopal2016](https://github.com/opensim-org/opensim-models/blob/master/Models/Rajagopal/Rajagopal2016.osim) · [SKEL](https://github.com/MarilynKeller/SKEL/blob/master/skel/kin_skel.py) · [SMPLify-X](https://github.com/vchoutas/smplify-x/blob/master/smplifyx/prior.py) · [膝伸展范围](https://doi.org/10.1101/2020.07.02.20144741) · [肘伸展范围](https://pmc.ncbi.nlm.nih.gov/articles/PMC11535235/)

## 复现

预处理、对应版本的语义标签及授权 SMPL 文件就绪后运行。脚本使用新文件名保留旧校准，另支持通过 --output 和 --validation-output 指定输出。

    python scripts/fit_virtual_mounts.py --config configs/semantic_kinematics.yaml --for-experiment
