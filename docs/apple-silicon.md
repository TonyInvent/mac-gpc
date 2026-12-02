# Train the G1 on Apple Silicon

Run the commands from the repository root. The reference system is an M4 Pro MacBook Pro with 48 GB of unified memory and Python 3.12. Native MuJoCo runs on the CPU, MLX uses Metal, and PyTorch uses CPU tensors. This is why the training commands specify `--device cpu`. The training physics model omits visual meshes. Exports and replays retain the full G1 appearance.

## Set up the training environment

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-apple-train.txt
export PYTHONPATH=src OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
```

The reference runs used MLX 0.32.4, MuJoCo 3.16.0, and PyTorch 2.15.0. The training requirements pin the MJLab and robot asset versions. The separate `requirements-apple.txt` file supports the earlier standalone inference comparison. [Training requirements](../requirements-apple-train.txt)

## Prepare the source data and the two motion datasets

Training uses the BONES clips listed in the manifest published by Dollhouse. Download `g1.tar.gz` and `metadata/seed_metadata_v004.csv` from the pinned BONES-SEED revision. Place them under `data/bones-source/`, keeping their names and the `metadata/` subdirectory. The archive is about 23.5 GB. Allow additional space for both converted datasets, training state, and exported models. The conversion script checks both source files against the SHA-256 hashes in `source.json`, which also records their provenance. [Pinned BONES-SEED release and license](https://huggingface.co/datasets/bones-studio/seed/tree/2f59b2077b9da34dd4e43618e705c7cb962c9a66) · [Official G1 motion manifest](https://huggingface.co/dollhouserobotics/G1-25-DOF-GPC/tree/d9f7558fb06ac63d2b8997e03f99003218d926e4/data)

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

Use a new output directory for each dataset. Stage 1 uses 24,373 clips with their original lead-ins (55.60 hours). Stage 2 uses the same clips after trimming the annotated T-pose lead-ins from 207 of them (55.52 hours). The converter reconstructs trajectories from the public G1 CSV files. The public dataset excludes the authors’ 94 in-house get-up clips and their privately retargeted trajectories.

## Run the three training stages

The three JSON files below contain the full configurations used for the reference runs. Before the first run, copy each file to its new run directory. To resume, reuse that directory with its existing `config.json` and `resume.pt`. The `--iterations` argument sets the total target iteration count, including completed iterations. Keep run paths and checkpoint filenames consistent across commands.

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

The joystick configuration sets `idle_gaze=false`. Its four command inputs encode two planar velocity components and a two-component heading vector in the robot’s local frame. The policy uses the frozen Stage 2 prior and Stage 1 decoder. PPO updates the CoLA adapters and the critic. Each iteration collects 16 transitions from each of 4,096 environments and runs two optimization epochs with minibatches of 2,048.

For the iteration-100 comparison, the Mac run saved a checkpoint at iteration 2 and then resumed. To reproduce that sequence, set the joystick command’s initial target to 2, then rerun it in the same directory with a target of 100. The Mac run used FP32 in MLX and the Stage 2 prior from iteration 2,000. The authors’ iteration-100 joystick checkpoint used their iteration-32,000 prior. These differences can affect the learning curves.

## Inspect a training run

```sh
.venv/bin/miniverse serve runs --port 8194
```

Open `http://127.0.0.1:8194` in a browser, select the `joystick` run and a checkpoint, start the simulation, and use the joystick controls. In the run directory, `metrics.jsonl` records rollout and optimization metrics, `checkpoints.json` records ONNX validation results and measured velocities for each command segment, and `exports/` contains the controller and models. The replay on the repository homepage uses the same 700-step export validation script. [Iteration-100 evaluation](results/joystick.md)
