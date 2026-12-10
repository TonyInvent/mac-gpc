# mac-gpc

Train a Super-GPC controller for the Dollhouse G1 on an Apple Silicon Mac. All three stages ran on a **MacBook Pro with an M4 Pro and 48 GB of unified memory**. In MuJoCo, the G1 settles with the joystick centered and starts walking when commanded.

The training algorithms come from Super-GPC. The Mac backend follows MacMimic's approach. Native MuJoCo runs the physics on the CPU, MLX runs dense layers on Metal, and PyTorch manages model weights, optimizer state, and checkpoints. The same three-stage pipeline has also been trained and evaluated in MuJoCo on OpenSprite v5. [Super-GPC](https://github.com/DollhouseRobotics/super-gpc) · [Authors' technical article](https://www.dollhouserobots.com/posts/super-gpc) · [MacMimic](https://github.com/TonyInvent/MacMimic)

## GPU inference for humanoid control on Jetson

Our Orin Nano case study covers GPU operator placement, action parity, CUDA Graph replay and the timing budget from scheduled wake to CAN transmission. It includes successful and failed 50 Hz runs, GPU/host attribution for a traced stall, and the 25 W clock settings that brought inference p99 to 10.72–10.74 ms across three trials. All 45,903 offline frames met their 20 ms deadline. [Measuring a 50 Hz Jetson GPU control loop](docs/jetson-control-latency.md)

## Test the OpenSprite joystick policy on Jetson Orin Nano

The current lab candidate is **swing4-50**. It uses the OpenSprite CoLA policy at 50 Hz with a one-second handoff from the measured joint pose. At a 0.15 m/s command, median left and right steps in MuJoCo were 4.7 and 5.9 cm. The original standing gate passed on 31 of 32 held-out starts. On Jetson 253 at 25 W, one 15,301-frame CUDA Graph replay finished every frame within 14.90 ms. An independent rebuild missed one 20 ms deadline at 23.04 ms. The onsite operator reported walking with the lab Xbox profile and preferred MacMimic’s handling. [Lab setup and Xbox instructions](runtime/README.md) · [Download the release](https://github.com/TonyInvent/mac-gpc/releases/tag/opensprite-swing4-50-jetson-orin-nano) · [Watch the 44-second simulation](https://github.com/TonyInvent/mac-gpc/releases/download/opensprite-swing4-50-jetson-orin-nano/opensprite-swing4-50-joystick.mp4)

## Earlier OpenSprite joystick demo at iterations 600 and 639

[![OpenSprite in MuJoCo following the same joystick commands at Stage 3 iterations 600 (left) and 639 (right)](docs/assets/opensprite-joystick-600-vs-639.webp)](docs/assets/opensprite-joystick-600-vs-639.mp4)

The two policies start from the same standing pose. At 6 seconds the joystick commands **0.80 m/s forward**. At 9 seconds it switches to **0.60 m/s right**. At 12 seconds it requests a stop and a 1.50 rad change in heading. [Watch the full 14-second replay (MP4)](docs/assets/opensprite-joystick-600-vs-639.mp4).

Stage 3 used the OpenSprite Stage 2 prior from iteration 1,000 and ran with 4,096 MuJoCo environments on the M4 Pro. The 12-hour session ended at iteration 639. Iteration 600 tracked both speeds more closely in this replay and drifted less during the rightward command. Speeds are measured in the robot’s frame and averaged over the second half of each command.

| Measured speed (m/s) | Target | Iteration 600 | Iteration 639 |
|---|---:|---:|---:|
| Forward during the forward command | 0.80 | 0.85 | 0.98 |
| Right during the rightward command | 0.60 | 0.53 | 0.48 |
| Forward drift during the rightward command | 0.00 | 0.13 | 0.22 |

## Dollhouse G1 joystick demo

[![G1 joystick replay comparing PPO iteration 100 on the left with iteration 778 on the right](docs/assets/joystick-100-vs-778.webp)](docs/assets/joystick-100-vs-778.mp4)

Both exported policies receive the same 14-second joystick sequence. The stick stays centered for 6 seconds, commands forward motion for 3 seconds and rightward motion for 3 seconds, then requests a stop and a turn. [Watch the full replay](docs/assets/joystick-100-vs-778.mp4).

## Dollhouse G1 training results

| Stage | What the model learns | Checkpoint and training scale |
|---|---|---|
| 1. Skill quantization | A reference-motion encoder, finite scalar quantizer (FSQ), and joint-action decoder trained with a learned world model | Iteration 4,327. 4,096 physics environments, 2,048 windows per world-model update, and 4,096 imagined trajectories per iteration |
| 2. Motion prior | An autoregressive model that predicts motion tokens from closed-loop rollouts of the frozen tracker | Iteration 2,000 after trimming leading T-poses. 1,024 environments × 64 steps per iteration, for 131,072,000 transitions |
| 3. Joystick CoLA | Command-conditioned adapters and a critic trained with PPO, with the prior and decoder frozen | Iteration 778. Four command inputs for planar velocity and heading, 4,096 environments × 16 steps, PPO minibatches of 2,048, and 50,987,008 cumulative transitions |

**Starting from rest.** After six seconds with the stick centered, the iteration-778 policy settled below 0.1 m/s in 31 of 32 trials. Each of those 31 states was replayed twice. With a forward command, all 31 moved forward more than half a metre in three seconds. With the stick centered, none crossed that distance. Both groups stayed upright.

**Speed tracking.** The table shows mean body-frame speeds over the second half of each command segment in the same scripted replay. Iteration 778 had the least drift of these three checkpoints. Iteration 600 tracked both commanded speeds more closely.

| Command | Target (m/s) | Iteration 100 | Iteration 600 | Iteration 778 |
|---|---:|---:|---:|---:|
| Centered | 0.0 | 0.356 | 0.034 | 0.006 |
| Forward | 0.8 | 0.654 | 0.733 | 0.607 |
| Right | 0.6 | 0.255 | 0.625 | 0.770 |

The overnight run resumed from iteration 100 and reached iteration 778 in the 12-hour training window. In separate forward, backward, left, and right trials, all 16 runs per direction moved more than half a metre in the commanded direction without a fall. [Checkpoint and trial measurements](docs/results/joystick-778.json) · [Earlier iteration-100 evaluation and RTX 5090 comparison](docs/results/joystick.md)

## Training time on an M4 Pro

With the motion data prepared, training the simulated G1 joystick controller from scratch took about **70 hours** on one M4 Pro MacBook Pro with 48 GB of unified memory. Each stage used the preceding stage's checkpoint.

| Stage | Training milestone | Approximate time |
|---|---|---:|
| 1. Skill quantization | Train the tracker on 24,373 motion clips through iteration 4,327 | 23.6 hours |
| 2. Motion prior | Train on the same corpus with leading T-poses trimmed, through iteration 2,000 | 32.4 hours |
| 3. Joystick CoLA | Train the joystick controller through iteration 778 with 4,096 environments | 13.8 hours |
| **Total** | **From scratch to the G1 controller in the replay above** | **69.8 hours** |

These estimates use timestamps from the three training runs and include routine evaluation and checkpoint saves. They exclude long pauses between sessions, environment setup, data preparation, and earlier tuning runs. For a first reproduction on a similar Mac, allow **3–4 days** for setup, training, and replay checks.

The 21-hour Stage 2 allocation covered the continuation from iteration 719. The 12-hour Stage 3 run started at iteration 100. Both rows include the time to reach those starting checkpoints. For an earlier joystick check, Stage 3 reached iteration 100 about 1 hour 45 minutes into that stage, or roughly 58 hours from the start of Stage 1. At that point the G1 responded to commands but still drifted with the stick centered.

## Getting started on a Mac

Use Python 3.12 and uv on Apple Silicon. Run these commands from the repository root.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-apple-train.txt
export PYTHONPATH=src OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
.venv/bin/python -m super_gpc.scripts.train_joystick --help
```

For a full run, obtain the pinned BONES-SEED source data, prepare the original and T-pose-trimmed motion sets, and pass each stage's checkpoint to the next. If you already have a compatible native Stage 2 checkpoint, you can start with joystick training. The repository includes source code, training configurations, evaluation results, and replay media. The training commands generate the model weights. [Mac training guide](docs/apple-silicon.md) · [Mac configurations](configs/apple) · [Algorithm specification](docs/spec.md) · [Upstream CUDA instructions](docs/upstream-readme.md)

## Credits and licensing

mac-gpc uses the GNU AGPL v3 license. The original Super-GPC code comes from Dollhouse Robotics commit `22b9a9d` and retains its Apache License 2.0. G1 assets are loaded through a pinned version of `dollhouse-robots`. Robot assets and motion data are subject to their publishers' terms. [Repository license](LICENSE) · [Upstream license](LICENSES/Apache-2.0.txt) · [Attribution and changes](NOTICE.md)
