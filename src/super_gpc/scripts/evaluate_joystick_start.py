"""Compare an idle joystick with a forward cue from matched native G1 states on a Mac."""

import argparse
import json
from pathlib import Path

import torch

from super_gpc.tasks.steering import mdp
from super_gpc.tasks.steering.rl.cola import ColaTrainer
from super_gpc.tasks.steering.rl.cola_cfg import ColaCfg
from super_gpc.tasks.tracking.mdp.events import NOMINAL, RANGES


@torch.no_grad()
def rollout(trainer, warmup, policy, speed, seed):
  env = trainer.env
  trainer.policy.adapters.load_state_dict(warmup)
  torch.manual_seed(seed)
  env.rng.manual_seed(seed + 1)
  sampler = torch.Generator().manual_seed(seed + 2)
  env.reset()
  ids = torch.arange(env.num_envs)
  velocity = torch.zeros(env.num_envs, 2)
  facing = torch.zeros(env.num_envs)
  env.commands.issue(ids, mdp.yaw_wxyz(env.state()[:, 3:7]), velocity, facing, reset=True)
  env.commands.remaining[:] = 9999
  speeds = []
  fallen_before = torch.zeros(env.num_envs, dtype=torch.bool)
  for step in range(300):
    result = env.step(trainer.act(env.inputs(), sampler)[0])
    if step >= 250:
      speeds.append(env.state()[:, 7:9].norm(dim=1))
      fallen_before |= result["info"]["task/fallen"].bool()

  start = env.state().clone()
  trainer.policy.adapters.load_state_dict(policy)
  velocity[:, 0] = speed
  anchor = env.commands.anchor.clone()
  env.commands.issue(ids, mdp.yaw_wxyz(start[:, 3:7]), velocity, facing)
  fallen = torch.zeros_like(fallen_before)
  for _ in range(150):
    result = env.step(trainer.act(env.inputs(), sampler)[0])
    fallen |= result["info"]["task/fallen"].bool()
  dx = mdp.rotate_xy(env.state()[:, :2] - start[:, :2], -anchor)[:, 0]
  return start, torch.stack(speeds).mean(0), fallen_before, dx, fallen


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True, help="native basic joystick policy")
  parser.add_argument("--prior", type=Path, required=True, help="matching Stage 2 policy")
  parser.add_argument("--settle-with", type=Path, help="optional joystick policy for the 6 s hold")
  parser.add_argument("--seed", type=int, default=56491)
  args = parser.parse_args()
  state = torch.load(args.checkpoint, mmap=True, map_location="cpu", weights_only=True)
  cfg = ColaCfg.from_dict(state["cfg"])
  if cfg.backend != "apple" or cfg.idle_gaze:
    parser.error("this protocol measures the four-input Apple joystick policy")
  cfg.num_envs, cfg.minibatch_size, cfg.reset_joint_noise = 32, 256, 0.0
  trainer = ColaTrainer(cfg, args.prior, "cpu", evaluate=False)
  if state["prior_info"]["sha256"] != trainer.prior_info["sha256"]:
    parser.error("the Stage 2 prior differs from the one used by this checkpoint")
  warmup = state
  if args.settle_with:
    warmup = torch.load(args.settle_with, mmap=True, map_location="cpu", weights_only=True)
    if warmup["prior_info"]["sha256"] != trainer.prior_info["sha256"]:
      parser.error("both joystick policies must use the same frozen Stage 2 prior")
  trainer.policy.eval()
  env = trainer.env
  env.noise.zero_()
  env.worlds.nominal = True
  env.worlds.context[:] = torch.cat(
    [torch.full((len(ranges),), float(NOMINAL[key])) for key, ranges in RANGES.items()]
  )
  start, pre_speed, pre_fallen, idle_dx, idle_fallen = rollout(
    trainer, warmup["adapters"], state["adapters"], 0.0, args.seed
  )
  paired_start, _, _, forward_dx, forward_fallen = rollout(
    trainer, warmup["adapters"], state["adapters"], 0.8, args.seed
  )
  if not torch.equal(start, paired_start):
    raise RuntimeError("the two rollouts did not reach the same pre-command state")
  still = (pre_speed < 0.1) & ~pre_fallen
  idle_success = (idle_dx > 0.5) & ~idle_fallen
  forward_success = (forward_dx > 0.5) & ~forward_fallen
  print(
    json.dumps(
      dict(
        n=env.num_envs,
        actually_still=int(still.sum()),
        mean_pre_mps=float(pre_speed.mean()),
        avg_hold_dx_m=float(idle_dx.mean()),
        avg_cued_dx_m=float(forward_dx.mean()),
        mean_cue_effect_m=float((forward_dx - idle_dx).mean()),
        hold_over_half_no_fall=int(idle_success.sum()),
        cue_over_half_no_fall=int(forward_success.sum()),
        hold_fallen=int(idle_fallen.sum()),
        cue_fallen=int(forward_fallen.sum()),
        actually_still_hold_success=int((still & idle_success).sum()),
        actually_still_cue_success=int((still & forward_success).sum()),
      ),
      indent=2,
    )
  )


if __name__ == "__main__":
  main()
