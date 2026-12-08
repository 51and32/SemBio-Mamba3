# 开源调研与版本依据

Windows 检查查阅了官方代码、发布页、许可证及已知问题。下表记录用于设计或接口校核的版本。仓库更新时间是维护信号，并不代表验证了当前工程的依赖组合。

| 项目及论文 | 核查版本和许可证 | 接口、依赖及采用决定 |
| --- | --- | --- |
| [state-spaces/mamba](https://github.com/state-spaces/mamba) · [Mamba-3](https://arxiv.org/abs/2603.15569) | [v2.3.2.post1](https://github.com/state-spaces/mamba/releases/tag/v2.3.2.post1)（2026-05），Apache-2.0；另检查主线 e9594ce | 正式网络直接调用官方 SISO 的 [B,T,D] 接口，双向和变长封装在本项目。需要 Linux、CUDA PyTorch 和官方 Triton 依赖。Mamba-1/2 的结构与内核不同，依据任务保留 Mamba-3。上游 release 记录 SISO 状态形状和 BF16 梯度修复；[旧缓存 issue #864](https://github.com/state-spaces/mamba/issues/864) 影响早期安装。拟用 RTX 4080 SUPER 的内存与 kernel 尚未验证 |
| [TransPose](https://github.com/Xinyu-Yi/TransPose) · [SIGGRAPH 2021](https://xinyu-yi.github.io/TransPose/) | 2b31fd1bf1534c6f9c973fa091c0c8cbcccc7310，GPL-3.0，仓库有 2025 年活动 | 六路 72 特征送入分阶段循环网络；官方权重与 SMPL v1.0.0 加载。通过官方函数进行归一化和姿态评价，固定模型作 DDPG 反馈。旧 pickle/Chumpy 和 [评价差异](https://github.com/Xinyu-Yi/PIP/issues/34) 是主要联调风险 |
| [PIP](https://github.com/Xinyu-Yi/PIP) · [CVPR 2022](https://arxiv.org/abs/2203.08528) | 4a281440618e90cbfd4209d83de376d21f9145de，GPL-3.0，仓库有 2025 年活动 | 六路循环网络加逐帧动力学优化。比 TransPose 增加 URDF、RBDL、QP 求解器等依赖，评价比纯网络反馈耗时。独立进程验证，采用固定中性启动。上游 [#34](https://github.com/Xinyu-Yi/PIP/issues/34) 特别注意数据预处理与复现 |
| [dip18](https://github.com/eth-ait/dip18) · [SIGGRAPH Asia 2018](https://arxiv.org/abs/1810.04703) | eadd5f60db8975d499651d34268ba97b5282dccc，代码声明 GPL-3.0-or-later，仓库有 2023 年活动 | 使用官方 live_demo 加载与根相对归一化，BiRNN 基于 TensorFlow 1.x 和配套统计及 checkpoint。与 PyTorch 主环境隔离。需要下载协议绑定的权重，特别核查在 DIP-IMU 上微调及用测试作验证的风险 |
| [smplx](https://github.com/vchoutas/smplx) · [SMPL-X CVPR 2019](https://smpl-x.is.tue.mpg.de/) | 1265df7ba545e8b00f72e7c557c766e15c71632f，非商业科研许可，有 2024 年活动 | 参考 PyTorch 的 pose/LBS 约定；任务需要 24 关节 SMPL 及已有姿态模型接口，因此训练使用本项目的刚体 FK。mesh 用 TransPose 自带作者接口和本地授权 SMPL。模型文件受单独条款约束 |
| [CLIP](https://github.com/openai/CLIP) · [ICML 2021](https://arxiv.org/abs/2103.00020) 和 [OpenCLIP](https://github.com/mlfoundations/open_clip) · [LAION-5B](https://arxiv.org/abs/2210.08402) | d05afc436d78f1c48dc0dbf8e5980a9d471f35f6（MIT）及 43dd80c461b73130df4dedad7f53724e7a0baff5（[MIT 风格原文](https://github.com/mlfoundations/open_clip/blob/main/LICENSE)），均有 2026 年活动 | 对照双编码器、对称对比损失、负样本会随 batch 增长的特点。IMU 和短词词表无需拉取图像模型、tokenizer 和权重；独立实现有限批量的多正样本对比损失。检索测试在本地 CPU 仅验证执行 |
| [PyG](https://github.com/pyg-team/pytorch_geometric) · [PyTorch Geometric](https://arxiv.org/abs/1903.02428) | d1f2f8642387b6e0563d6aee227c39130746c738，MIT，有 2026 年活动 | 对照邻接归一化及有向消息传递。只有 6 个节点，选择 PyTorch 稠密注意力，避免稀疏扩展版本组合。该注意力包含静态骨链距离、信号点积和语义点积 |
| [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) · [JMLR 2021](https://jmlr.org/papers/v22/20-1364.html) | 95a40163c78037363c0390263869236a85814dc8，MIT，有 2026 年活动 | 对照 actor、critic、target 软更新、零均值探索与 Bellman 更新。监督训练更新构成环境一步，独立实现轻量训练耦合与回放。无需 Gymnasium、控制模拟器或额外 CUDA 依赖 |

上游源码目录保留官方版权及许可证。非 Python 依赖、数据、模型和 *wheel* 版本另按目标机记录。不同 GPU、精度和批次造成的开销按 Linux profile 实测填写。

## 三篇方法来源

- [Wang 等，TUMSyn，2025](https://doi.org/10.1016/j.xcrm.2025.102182)。公开论文方法涉及文本与 MRI 特征对齐和条件图像生成。借鉴双编码器和条件注入；运动语义、缺失传感器学生和图约束由本项目新增。
- [Chen 等，Convolutional Mamba-UNet，2026](https://doi.org/10.1016/j.neucom.2026.134590)。可核公开文章的 CNN 时序编码、多尺度恢复、导联交互和 ECG 生理软约束。借鉴时间序列多尺度结构，人体图和惯性约束来自当前任务。
- [Wang 等，缺失值插补及故障诊断协同框架，2026](https://doi.org/10.1016/j.knosys.2026.116571)。可核公开预览中的分阶段和 DDPG 下游反馈。原研究的 GAIN 与工业诊断、当前 IMU 重建及姿态指标采用各自任务定义。
- 项目目录没有提供上述三篇 PDF。后两篇未核查付费全文中的全部细节，未将其公式、最优参数或实证结论写入代码。


另对照 [OpenAI Spinning Up 的 PyTorch DDPG](https://spinningup.openai.com/en/latest/algorithms/ddpg.html)，公式使用确定性策略、带终止掩码的 Bellman 目标和高斯探索，项目把环境的推进单位定义为生成器优化器更新。
