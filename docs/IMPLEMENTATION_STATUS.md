# 实现状态与实测记录

本机使用 Windows 11，RTX 4060 Ti 8188 MiB、驱动 591.86，约 15.8 GiB 内存。验收使用独立 CPU 测试环境（Python 3.14.6、PyTorch 2.15.0+cpu），保留系统 Python 与显卡驱动。目标 RTX 4080 SUPER Linux 环境需要在迁移后实际 profile。

| 部分 | 实现位置 | 本机验证 |
| --- | --- | --- |
| 真实数据与泄漏检查 | `sembio/data.py`、`scripts/inspect_dataset.py`、`scripts/preprocess_dipimu.py` | 读取全部 61 段，317,572 帧，10 人。残留缺口过滤后保留 37 段，排除 24 段；留有梯度、反馈、验证、测试清单。真实窗口在调试网络上做过前向和反向 |
| 旋转、严格遮挡与融合 | `sembio/rotation.py`、`generator.py`、`predict.py` | 旋转往返、SO(3)、失效骨盆输出与真值无关、Padding 隔离、正常路保真。命令行推理验证 float64 原始五路完全一致 |
| 多尺度语义 | `sembio/labels.py`、`semantic.py`、`scripts/check_semantics.py` | 从真实梯度、验证记录生成 869 条窗口级索引及逐帧 token。已生成真实训练样本 PNG/SVG。Windows 模拟夹具中执行语义编码器训练和蒸馏 |
| 主干、图与重建 | `temporal.py`、`generator.py`、`training.py` | 基础、完整模型 CPU 调试训练各走一轮，完整模型能续读 checkpoint、完整序列评估可生成结果。正式官方 Mamba-3 前向和反向为 CUDA 条件测试，Windows 这次跳过 |
| 生物力学 | `kinematics.py`、`losses.py`、`scripts/fit_virtual_mounts.py`、`scripts/build_joint_calibration.py` | 已生成主配置校准文件，加载 9 个关节约束并通过 CPU 损失前后向。用真实 s_08 两段录制检查了先验。GPU 训练效果待测。[校准来源与验证](BIOMECHANICAL_CALIBRATION.md) |
| DDPG | `ddpg.py`、`training.py` | 已测动作限制、Actor/Critic 更新、经验池恢复与真实优化器更新之后才写入转移的控制流。完整 TransPose 真实闭环待 Linux 联调 |
| 姿态适配与评价 | `pose.py`、`evaluation.py`、`scripts/{dip,pip}_runner.py` | TransPose/PIP 作者公开权重可用 CPU 安全读取，共 92/72 个键。等待 SMPL、DIP checkpoint 和对应运行时做姿态端到端验证 |
| 报表 | `evaluate.py`、`scripts/plot_training.py` | 验证重建表、逐失效位置汇总、最差位置及预测导出。真实语义图已人工查看。训练结果保留在 Windows 临时检查目录，迁移文件内无调试 checkpoint 或分数 |

## 已执行命令

- Windows 下执行 `scripts/inspect_dataset.py`、`scripts/preprocess_dipimu.py`、`scripts/build_semantic_dataset.py` 的正式配置对应入口函数，生成真实审计和派生数据。已执行 `python scripts/check_semantics.py` 导出对齐图。
- 在独立 Windows 临时目录执行 `python -m pytest -q -p no:cacheprovider`，结果 **11 passed、1 skipped**。
- 独立调试配置执行 `scripts/make_debug_fixture.py`，随后预处理、标注、`train_semantic.py`、`train_distillation.py`、`train_generator.py --baseline`、`train_generator.py`、`train_generator.py --resume`、`evaluate.py`、`inference.py`。测试用结果验证了流程，并未进入正式结果目录。
- 正式长训练、真实样本官方 Mamba-3、完整显存 profile、真实 SMPL/PIP/DIP/TransPose 结果和真实 DDPG 奖励尚未执行。

## 尚待闭合的研究功能

- 动作标签按可复现规则粗粒度生成，还缺人工校验的细动作识别、FK 驱动的 17 路解剖屈伸及抬落等语义和更细趋势特征。当前语义使用旋转变化度，避免把轴角分量解释为解剖角。
- 协调损失目前使用真实六路参考的相对方向、几个帧滞后及变化率相关性，尚缺显式周期相位和完整 17 路条件运动先验。
- 不同 SSM、无蒸馏动态编码、语义与结构化特征公平对照等属于后续实验。已有语义、图组成、跨注意力和生物力学开关。没有这些变体的训练结果。
- 真实语义对齐图、训练曲线和信号/图/骨架评估绘图入口已实现。还缺独立嵌入特征投影和专门的协调关系图。
- 正式数据目前只保留 37 段，其中反馈只有 2 段。请在正式选模前确认这份覆盖与评价策略。样本覆盖、校准来源和下载路径见 [数据协议](DATA_PROTOCOL.md)。

