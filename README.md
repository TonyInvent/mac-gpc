# mac-gpc

Train a Super-GPC controller for the Dollhouse G1 on an Apple Silicon Mac. All three stages ran on a **MacBook Pro with an M4 Pro and 48 GB of unified memory**. The controller can start walking on command in MuJoCo. It still drifts when the joystick is centered.

The training algorithms come from Super-GPC. The Mac backend follows MacMimic's approach. Native MuJoCo runs the physics on the CPU, MLX runs dense layers on Metal, and PyTorch manages model weights, optimizer state, and checkpoints. The results below are for the simulated G1. OpenSprite is the planned next robot. [Super-GPC](https://github.com/DollhouseRobotics/super-gpc) · [Authors' technical article](https://www.dollhouserobots.com/posts/super-gpc) · [MacMimic](https://github.com/TonyInvent/MacMimic)

[![G1 joystick replay comparing PPO iteration 2 on the left with iteration 100 on the right](docs/assets/g1-joystick-m4-pro.webp)](docs/assets/g1-joystick-m4-pro.mp4)

Both exported policies receive the same 14-second joystick sequence. The stick stays centered for 6 seconds, commands forward motion for 3 seconds and rightward motion for 3 seconds, then requests a stop and a turn. Click the preview for the full video.

## Training results

| Stage | What the model learns | Checkpoint and training scale |
|---|---|---|
| 1. Skill quantization | A reference-motion encoder, finite scalar quantizer (FSQ), and joint-action decoder trained with a learned world model | Iteration 4,327. 4,096 physics environments, 2,048 windows per world-model update, and 4,096 imagined trajectories per iteration |
| 2. Motion prior | An autoregressive model that predicts motion tokens from closed-loop rollouts of the frozen tracker | Iteration 2,000 after trimming leading T-poses. 1,024 environments × 64 steps per iteration, for 131,072,000 transitions |
| 3. Joystick CoLA | Command-conditioned adapters and a critic trained with PPO, with the prior and decoder frozen | Iteration 100. Four command inputs for planar velocity and heading, 4,096 environments × 16 steps, PPO minibatches of 2,048, and 6,553,600 transitions |

**Starting from rest.** From 18 matched, verified standing states, the iteration-100 policy moved forward more than 0.5 m within 3 seconds in **13 of 18** trials with a forward command and **1 of 18** with the stick centered. Both groups stayed upright.

**Speed tracking.** In the replay above, the iteration-100 policy reached 0.65 m/s forward against a 0.8 m/s command and 0.26 m/s rightward against a 0.6 m/s command. With the stick centered, it drifted at about 0.36 m/s. These speeds are measured over the second half of each command segment. Resuming from iteration 2 and training through iteration 100 took 102.5 minutes, with a sampled peak process RSS of 14.79 GiB. [Evaluation protocol and RTX 5090 comparison (Chinese)](docs/results/joystick.md)

## Getting started on a Mac

Use Python 3.12 and uv on Apple Silicon. Run these commands from the repository root.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-apple-train.txt
export PYTHONPATH=src OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
.venv/bin/python -m super_gpc.scripts.train_joystick --help
```

For a full run, obtain the pinned BONES-SEED source data, prepare the original and T-pose-trimmed motion sets, and pass each stage's checkpoint to the next. If you already have a compatible native Stage 2 checkpoint, you can start with joystick training. The repository includes source code, training configurations, evaluation results, and replay media. The training commands generate the model weights. [Mac training guide (Chinese)](docs/apple-silicon.md) · [Mac configurations](configs/apple) · [Algorithm specification](docs/spec.md) · [Upstream CUDA instructions](docs/upstream-readme.md)

## Credits and licensing

mac-gpc uses the GNU AGPL v3 license. The original Super-GPC code comes from Dollhouse Robotics commit `22b9a9d` and retains its Apache License 2.0. G1 assets are loaded through a pinned version of `dollhouse-robots`. Robot assets and motion data are subject to their publishers' terms. [Repository license](LICENSE) · [Upstream license](LICENSES/Apache-2.0.txt) · [Attribution and changes (Chinese)](NOTICE.md)
