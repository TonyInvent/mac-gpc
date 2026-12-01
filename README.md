# mac-gpc

在一台 **MacBook Pro（M4 Pro，48 GB 统一内存）** 上训练 Dollhouse G1 的 Super-GPC。项目沿用 Super-GPC 的三阶段算法，参考 MacMimic 的 Apple Silicon 工程路线：原生 MuJoCo 在 CPU 上采集，MLX 在 Metal 上计算主要线性层，PyTorch 管理模型、优化器和检查点。当前验证对象是仿真 G1，OpenSprite 是下一步的机器人移植目标。[Super-GPC](https://github.com/DollhouseRobotics/super-gpc) · [作者的技术文章](https://www.dollhouserobots.com/posts/super-gpc) · [MacMimic](https://github.com/TonyInvent/MacMimic)

[![同一摇杆指令下，第 2 轮与第 100 轮的 G1 闭环回放](docs/assets/g1-joystick-m4-pro.webp)](docs/assets/g1-joystick-m4-pro.mp4)

左边是第 2 轮，右边是第 100 轮。前 6 秒摇杆归零，随后依次给出前进、右移、停步转向指令。两侧都回放各自导出的策略。点击预览可查看完整 14 秒视频。

## 这台 Mac 跑到了哪一步

| 阶段 | 训练内容 | 这次使用的检查点与规模 |
|---|---|---|
| Stage 1 · 技能量化 | 用学习到的世界模型训练参考动作编码器、FSQ 和关节解码器 | 第 4,327 轮。4,096 个物理环境、每次 2,048 个世界模型窗口、每轮 4,096 条想象轨迹 |
| Stage 2 · 动作先验 | 冻结跟踪器，用真实仿真轨迹训练自回归动作 token 先验 | 裁剪 T-pose 片头后重训至第 2,000 轮。1,024 环境 × 64 步，累计 1.31 亿条转移 |
| Stage 3 · 摇杆 CoLA | 冻结先验和解码器，用 PPO 训练适配器与 critic | 第 100 轮。4 维命令（平面速度和朝向）、4,096 环境 × 16 步、PPO 小批量 2,048，累计 6,553,600 条转移 |

**摇杆已能控制前进，停车还不稳。** 在同一批确实站稳的 18 个初态中，给前进指令时 13 次在 3 秒内向前超过半米，继续给零指令时只有 1 次。两组均未跌倒。连续摇杆脚本中，要求前进 0.8 m/s 时实测 0.65 m/s，要求右移 0.6 m/s 时实测 0.26 m/s；零摇杆阶段仍有约 0.36 m/s 的平移。第 2 至 100 轮续训耗时约 102 分钟，训练进程采样峰值 RSS 为 14.79 GiB。[评估方法、逐项结果和 5090 对照](docs/results/joystick.md)

## 在自己的 Mac 上运行

使用 Apple Silicon、Python 3.12 和 uv。在仓库根目录执行：

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-apple-train.txt
export PYTHONPATH=src OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
.venv/bin/python -m super_gpc.scripts.train_joystick --help
```

训练指南给出了 BONES-SEED 的固定版本、两套动作库的生成命令，以及三个阶段之间如何传递检查点。仓库提供源码、完整训练配置、评估数字和视频；训练所需的动作原始文件由使用者从数据源取得，模型权重通过训练生成。已有兼容的原生 Stage 2 检查点可以直接进入摇杆训练。[Mac 训练指南](docs/apple-silicon.md) · [三阶段配置](configs/apple) · [算法规格](docs/spec.md) · [上游 CUDA 入口](docs/upstream-readme.md)

## 来源与许可证

本仓库的许可证为 GNU AGPL v3。引入的 Super-GPC 源码来自 Dollhouse Robotics 的提交 `22b9a9d`，原始代码保留 Apache License 2.0。G1 资产通过固定版本的 `dollhouse-robots` 加载；资产和动作数据适用各自发布方的条款。[仓库许可证](LICENSE) · [Super-GPC 原许可证](LICENSES/Apache-2.0.txt) · [来源与改动](NOTICE.md)
