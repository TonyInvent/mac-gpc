# 来源与改动

mac-gpc 基于 Dollhouse Robotics 的 Super-GPC，保留上游 Git 历史。原始代码、算法规格与原版项目预览沿用上游 Apache License 2.0。项目根目录保留 TonyInvent/mac-gpc 创建时选用的 GNU AGPL v3。[上游修订](https://github.com/DollhouseRobotics/super-gpc/commit/22b9a9d) · [上游许可证](LICENSES/Apache-2.0.txt) · [仓库许可证](LICENSE)

Mac 版增加了原生 MuJoCo 环境、MLX 计算、BONES-SEED 数据准备、三阶段 Apple 入口和基础四维摇杆任务，并调整了 G1 资产加载、训练和导出的相关路径。新增的并排视频来自本项目 G1 仿真。MacMimic 是 Mac 工程路线的参考；训练算法与 G1 任务源自 Super-GPC。[MacMimic](https://github.com/TonyInvent/MacMimic) · [G1 资产](https://github.com/DollhouseRobotics/robots)
