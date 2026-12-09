# DIP-IMU 生物力学校准

新版主配置从 data/processed/main_v2/calibration.json 读取传感器和语义协调校准。预处理与语义就绪后，使用 python scripts/fit_virtual_mounts.py --config configs/main.yaml --for-experiment 从梯度训练区间重新拟合，并记录原始文件哈希和加速度尺度。该比例沿用 1.0 的归档假设。原 assets/calibration/dipimu.json 对应旧数据协议，供对照旧实验。

| 部位 | SMPL 编号 | 约束依据和处理 |
| --- | --- | --- |
| 左右髋 | 1、2 | OpenSim Rajagopal2016 的髋关节三坐标范围。按模型旋转顺序采样，映射至 SMPL 并取旋转向量分量包络 |
| 左右膝 | 4、5 | SMPL 局部正 X 方向屈曲。屈曲上限 135° 来自 SKEL。向伸展侧容许 15°，取自无症状反张人群报告的被动过伸 12° 加一个标准差，作为实验软阈值 |
| 颈 | 12 | SKEL 头颈弯曲、伸展、扭转均为 ±45°。采样三个轴并取旋转向量分量包络，作为 SMPL 单一颈关节的宽松近似 |
| 左右肩 | 16、17 | OpenSim Rajagopal2016 的 acromial 三角度范围，依次为屈伸、内收外展、轴向旋转。以骨架上的最短旋转把 T 姿态手臂转到体侧，作为零位修正，变换后在来源角度顺序下计算惩罚 |
| 左右肘 | 18、19 | 左侧局部负 Y、右侧局部正 Y 对应屈曲。OpenSim 屈曲上限约 150°，健康肘影像研究记录到 −10° 的伸展值 |

膝、肘约束屈伸分量。髋和颈的分量包络为逐分量软阈值，保留各分量的边界。肩采用来源模型的三个内禀旋转角，正反分支取较小惩罚。肩部使用 SMPL 静止骨架估计零位，颈部使用单关节代理。当前的六路安装偏移仍是基于共享骨架和本地归档单位假设的估计。结果适合作为训练使用的研究先验。

资料来源见 [OpenSim Rajagopal2016](https://github.com/opensim-org/opensim-models/blob/master/Models/Rajagopal/Rajagopal2016.osim)、[SKEL 活动范围](https://github.com/MarilynKeller/SKEL/blob/master/skel/kin_skel.py)、[SMPLify-X 屈伸方向](https://github.com/vchoutas/smplify-x/blob/master/smplifyx/prior.py)、[无症状膝过伸研究预印本](https://doi.org/10.1101/2020.07.02.20144741)和[健康肘影像研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC11535235/)。

## 旧协议校准参考验证

CPU 验证加载了正式文件的全部 9 个关节。检查了肩关节的常规角度、等价旋转分支和奇异位置，并完成关节、运动学、辅助姿态损失的前后向。两段已处理的真实验证记录有以下关节出现软约束惩罚。占比以每个关节的全部帧为分母。

| 验证记录 | 左肩 | 右肩 | 左肘 | 其余关节 |
| --- | ---: | ---: | ---: | ---: |
| s_08_02，6696 帧 | 0% | 0% | 0.09% | 0% |
| s_08_04，792 帧 | 13.76% | 19.07% | 0.63% | 0% |

s_08_04 中左、右肩的平均惩罚分别约 0.000855 和 0.001953 rad²。肩部越界需要结合 SMPL 参考拟合质量和零位近似解释。该检查验证代码及先验在这两段录制上的行为，正式训练对重建性能的影响仍需实验。

## 旧协议从候选文件复现

从工程根目录运行。生成阶段使用 NumPy、SciPy 和已有的 `assets/calibration/dipimu.candidate.json`。

```bash
python scripts/build_joint_calibration.py --output assets/calibration/dipimu.rebuilt.json
```

默认输出是 `assets/calibration/dipimu.json`。输出文件已存在时，脚本会停止。用 `--output` 指定一个新文件可以保留当前校准。
