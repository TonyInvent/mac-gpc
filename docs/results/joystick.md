# G1 joystick control at iteration 100

The M4 Pro and RTX 5090 runs both used the basic four-input joystick task. Each iteration collected 65,536 physics transitions, for a total of 6,553,600 through iteration 100. We evaluated the exported policies with the same 14-second joystick sequence at 50 Hz. For each segment, we averaged body-frame velocity over the second half. The centered-stick column gives the magnitude of that mean velocity. Negative rightward velocity indicates motion to the left. [Comparison video](../assets/g1-joystick-m4-pro.mp4) · [Replay measurements](step100-joystick-comparison.json) · [Authors’ checkpoint records](https://huggingface.co/dollhouserobotics/G1-25-DOF-GPC/blob/d9f7558fb06ac63d2b8997e03f99003218d926e4/cola/joystick/checkpoints.json)

| Checkpoint | Centered-stick drift | Forward speed (target 0.8 m/s) | Rightward speed (target 0.6 m/s) |
|---|---:|---:|---:|
| M4 Pro, iteration 2 | 0.01 m/s | 0.01 m/s | 0.01 m/s |
| M4 Pro, iteration 100 | 0.36 m/s | 0.65 m/s | 0.26 m/s |
| Authors’ RTX 5090, iteration 100 | 0.82 m/s | 0.81 m/s | −0.12 m/s |

The iteration-100 M4 Pro policy stayed upright throughout the replay. It moved backward 1.32 m during the initial six seconds with the stick centered, then moved a net 0.59 m forward during the three-second forward command. The authors’ iteration-100 policy was also moving before the forward command. To measure starting from rest, we repeated the experiment from verified standing states.

## Paired trials from the same starting state

The iteration-2 policy prepared 32 starting states. In 18 of them, the robot stayed upright and its mean translational speed was below 0.1 m/s during the second before the command. From each of those 18 states, we switched to the iteration-100 policy and ran two trials with identical sampling randomness. With the forward command, the robot moved forward more than 0.5 m within three seconds in 13 of 18 trials. With the stick centered, it crossed that distance in 1 of 18. Neither group had a fall. [Paired trials from verified standing states](paired-baseline-stand-100.json)

When the iteration-100 policy prepared its own starting states with six seconds of centered-stick input, it settled in only 1 of 32 trials. Across all 32 paired starts, the forward command increased mean forward displacement by 1.94 m relative to keeping the stick centered. At iteration 100, the policy responded to commands but still had difficulty settling. [Paired trials from the policy’s own starting states](paired-forward-100.json)

In a separate 400-step evaluation across 128 fixed environments, the iteration-100 policy had 100% survival. Among the 86 environments with movement commands, 18 met the speed and heading criteria on the final step, up from 1 at iteration 2. Native and ONNX inference produced identical tokens for all 32 independent inputs. Their tokens differed on 3 of 700 steps in closed-loop evaluation. All results are for the simulated G1.

## Memory use and training speed on the M4 Pro

Training omitted visual-only meshes and retained per-environment collision geometry and physics randomization. On the 48 GB M4 Pro, sampled peak process RSS was 7.28 GiB with 1,024 environments, 9.23 GiB with 2,048, and 14.49 GiB with 4,096 in short training runs. Resuming from iteration 2 and reaching iteration 100 with 4,096 environments took 102.5 minutes, with a sampled peak RSS of 14.79 GiB. System memory pressure stayed normal, and swap usage did not increase. Median training time was about 62 seconds per iteration.

## Reproduce the paired starting trials

Follow the training guide to save at iteration 2 and resume through iteration 100, then run the command below. To have the iteration-100 policy prepare its own standing states, omit `--settle-with` and its checkpoint path. The evaluator checks that both trials in each pair have identical physical states when the command begins. It reports how often the robot settled and how often it started walking.

```sh
.venv/bin/python -m super_gpc.scripts.evaluate_joystick_start \
  --prior runs/stage2/checkpoints/policy_0002000.pt \
  --checkpoint runs/joystick/checkpoints/policy_0000100.pt \
  --settle-with runs/joystick/checkpoints/policy_0000002.pt
```
