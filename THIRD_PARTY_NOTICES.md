# 第三方来源

- Mamba-3 调用 state-spaces/mamba 官方包，Apache-2.0。[许可证](https://github.com/state-spaces/mamba/blob/main/LICENSE)
- `external/TransPose/` 中的姿态推理所需源码来自 Xinyu Yi、Yuxiao Zhou、Feng Xu 的 TransPose 工程，GPL-3.0；保留原 LICENSE。本地附作者公开的 weights.pt，SHA256 为 D1DF3C48F4F2FAC48041859FB0641AEE301E054D1165AF68C15064A3327AC47C。[项目和权重入口](https://github.com/Xinyu-Yi/TransPose)
- `external/PIP/` 源自 PIP 作者工程，GPL-3.0；保留原 LICENSE。本地附作者公开的 weights.pt，SHA256 为 94511B459A185F013AFB52FD53FB8B17C101B83A97A8A1BEB390067790303500。作者提供的 URDF 和地面模型改编自 PhysCap，参照原项目及上游授权。[PIP 说明](https://github.com/Xinyu-Yi/PIP)
- `external/dip18/` 的训练和推理所需源码来自 ETH Zurich、Emre Aksan 与 Manuel Kaufmann 的 dip18 源码，保留作者版权与 GPL 许可。[许可证](https://github.com/eth-ait/dip18/blob/master/LICENSE.txt)
- DIP-IMU 录制和配套说明从当前用户已有本地数据复制，按 [发布者许可](https://dip.is.tue.mpg.de/license.html) 使用并引用 Huang et al. 2018。SMPL 文件遵从 [SMPL 下载许可](https://smpl.is.tue.mpg.de/)，由用户的授权账号取得。
- CLIP、OpenCLIP、PyG、SB3 和 SMPL-X 用于方案比较。项目自有模块未复制这些项目的模型源码。

