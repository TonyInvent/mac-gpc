# 在 Apple Silicon 上训练 G1

以下命令从仓库根目录运行。参考机器是 M4 Pro、48 GB 统一内存，使用 Python 3.12。训练后端在 CPU 上运行原生 MuJoCo，MLX 调用 Metal，PyTorch 使用 CPU 张量，所以命令中出现 `--device cpu` 是预期行为。训练时物理模型剔除显示网格，导出和回放保留完整 G1 外观。

## 安装训练环境

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-apple-train.txt
export PYTHONPATH=src OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
```

实际训练使用 MLX 0.32.4、MuJoCo 3.16.0、PyTorch 2.15.0。固定的 MJLab 与机器人资产版本在依赖文件里。另一个 `requirements-apple.txt` 用于早期独立推理对照。[训练依赖](../requirements-apple-train.txt)

## 准备原始动作和两套动作库

训练使用 Dollhouse 公布的 BONES 逐片清单。在 BONES-SEED 的固定修订中取得 `g1.tar.gz` 和 `metadata/seed_metadata_v004.csv`，按原名放到 `data/bones-source/` 下，保留 `metadata/` 这一层目录。压缩包约 23.5 GB，还需要空间存放转换后的两份动作库、训练状态和导出模型。下面的 `source.json` 提供数据来源和两份原始文件的预期 SHA-256，转换程序会校验。[BONES-SEED 固定版本与许可](https://huggingface.co/datasets/bones-studio/seed/tree/2f59b2077b9da34dd4e43618e705c7cb962c9a66) · [官方 G1 动作清单](https://huggingface.co/dollhouserobotics/G1-25-DOF-GPC/tree/d9f7558fb06ac63d2b8997e03f99003218d926e4/data)

```sh
mkdir -p data/bones-source data/manifests
cp configs/apple/bones-source.json data/bones-source/source.json
curl -fL https://huggingface.co/dollhouserobotics/G1-25-DOF-GPC/resolve/d9f7558fb06ac63d2b8997e03f99003218d926e4/data/bones-seed-motions.csv -o data/manifests/selection.csv
curl -fL https://raw.githubusercontent.com/DollhouseRobotics/bones-seed-tpose-trims/716b7d104144b568acd2273957f7c8778923a58d/bones_seed_tpose_trims.csv -o data/manifests/trims.csv

.venv/bin/python -m super_gpc.scripts.prepare_bones_release \
  --source data/bones-source --selection data/manifests/selection.csv --output data/g1-stage1
.venv/bin/python -m super_gpc.scripts.prepare_bones_release \
  --source data/bones-source --selection data/manifests/selection.csv \
  --tpose-trims data/manifests/trims.csv --output data/g1-stage2
```

两个输出目录应为新目录。Stage 1 使用原始片头的 24,373 段动作（55.60 小时）。Stage 2 保留相同片段，从其中 207 段裁掉作者标注的 T-pose 片头，得到 55.52 小时。这里依据公开 G1 CSV 重建轨迹；作者自采的 94 段起身和私有重定向轨迹不在这份公开数据中。

## 运行三个阶段

以下三个 JSON 是实际运行采用的完整配置。首次执行时，将它们复制到各自的新运行目录。后续续训沿用原目录的 `config.json` 和 `resume.pt`。`--iterations` 是目标总轮数。目录名和检查点文件名在三个命令中应保持一致。

```sh
mkdir -p runs/stage1 runs/stage2 runs/joystick
cp configs/apple/stage1.json runs/stage1/config.json
cp configs/apple/stage2.json runs/stage2/config.json
cp configs/apple/joystick.json runs/joystick/config.json

.venv/bin/python -m super_gpc.scripts.train_stage1 --device cpu \
  --motions data/g1-stage1 --run-dir runs/stage1 --iterations 4327

.venv/bin/python -m super_gpc.scripts.train_stage2 --device cpu \
  --motions data/g1-stage2 --teacher runs/stage1/checkpoints/policy_0004327.pt \
  --teacher-status stage1 --run-dir runs/stage2 --iterations 2000

.venv/bin/python -m super_gpc.scripts.train_joystick --device cpu \
  --prior runs/stage2/checkpoints/policy_0002000.pt --run-dir runs/joystick --iterations 100
```

摇杆配置显式设定 `idle_gaze=false`。四个输入为机器人局部坐标系中的二维目标速度和二维朝向向量。冻结的 Stage 2 先验与 Stage 1 解码器共同执行策略，PPO 更新 CoLA 适配器和 critic。每轮采集 4,096 × 16 条转移，在 2,048 的小批量上优化两遍。

本次测量前，摇杆训练先在第 2 轮保存并恢复，再跑到第 100 轮。若要复现这个边界，先将第三条训练命令的目标设为 2，完成后原目录运行到 100。Mac 使用 FP32 MLX；官方第 100 轮还使用了其第 32,000 轮 Stage 2 先验。这些差异会影响学习曲线。

## 查看自己的训练结果

```sh
.venv/bin/miniverse serve runs --port 8194
```

用浏览器打开本机 8194 端口，选择 `joystick` 和对应检查点，启动仿真后操作摇杆。运行目录中的 `metrics.jsonl` 记录采样与更新，`checkpoints.json` 记录 ONNX 校验以及每个摇杆指令段的实际速度，`exports/` 保存控制器和模型。仓库首页的回放使用相同的 700 步导出校验脚本。[第 100 轮评估](results/joystick.md)
