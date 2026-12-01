"""Evaluate a Stage 1 tracker on the native G1 while comparing same-input Torch/MLX inference."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import mujoco
import numpy as np
import torch

from super_gpc.apple import observations as MO
from super_gpc.apple.scene import nominal_model
from super_gpc.apple.tracker import Tracker
from super_gpc.asset_zoo.robots.dollhouse_g1 import parameters as G1
from super_gpc.rl import networks
from super_gpc.tasks.tracking.mdp import kinematics as K
from super_gpc.tasks.tracking.mdp import observations as O
from super_gpc.tasks.tracking.mdp.motion_library import POLICY_HZ, MotionLibrary
from super_gpc.tasks.tracking.mdp.rewards import physical_failure
from super_gpc.tasks.tracking.rl.stage1_cfg import Stage1Cfg


@torch.no_grad()
def evaluate(args):
  torch.manual_seed(args.seed)
  cfg = Stage1Cfg()
  oracle = networks.Tracker(O.ENCODER_DIM, O.HISTORY_DIM, O.ACTION_DIM).eval()
  if args.checkpoint:
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    oracle.load_state_dict(networks.tracker_weights(ckpt))
    cfg = Stage1Cfg(**ckpt["cfg"])
  tracker = Tracker(O.ENCODER_DIM, O.HISTORY_DIM, O.ACTION_DIM)
  tracker.load_torch_state(oracle.state_dict())
  tracker.eval()
  offsets = torch.tensor(O.validate_reference_offsets(cfg.reference_offsets))
  model = nominal_model()
  data = mujoco.MjData(model)
  names = G1.ACTION_JOINT_NAMES
  jq = [model.joint(n).qposadr.item() for n in names]
  jv = [model.joint(n).dofadr.item() for n in names]
  kin = K.Kinematics(model, names, (G1.ANCHOR_BODY,))
  mlx_kin = MO.TorsoKinematics(kin)
  default = torch.tensor([G1.DEFAULT_JOINT_POS[n] for n in names])
  scale = np.array([G1.ACTION_SCALE[n] for n in names], dtype=np.float32)
  mlx_default = mx.array(default.numpy())
  mlx_history = None
  max_goal_error = max_history_error = 0.0
  clip = torch.tensor([0])
  standing = torch.zeros(1, K.STATE_DIM)
  standing[0, 2:4] = torch.tensor([0.76, 1.0])
  standing[0, 13:40] = default
  lib = None
  if args.motions:
    lib = MotionLibrary(args.motions, "cpu", clip_names=[args.clip])
    if tuple(lib.manifest["jointOrder"]) != names or lib.manifest["policyRate"] != POLICY_HZ:
      raise ValueError("motion joint order or rate differs from the G1 contract")

  def reference(frame):
    if lib is None:
      return standing.expand(*frame.shape, K.STATE_DIM)
    return lib.state(clip, frame)

  start_frame = args.start_frame
  if start_frame < 0 or (lib is None and start_frame != 0):
    raise ValueError("nonzero start frames require a clip; start frames must be nonnegative")
  steps = args.steps if lib is None else min(args.steps, int(lib.lengths[0]) - 1 - start_frame)
  if steps < 1:
    raise ValueError("a rollout needs at least one transition from its start frame")
  start = reference(torch.tensor([start_frame]))[0].numpy()
  data.qpos[:7], data.qpos[jq] = start[:7], start[13:40]
  data.qvel[:6], data.qvel[jv] = start[7:13], start[40:]
  mujoco.mj_forward(model, data)
  history = None
  previous = torch.zeros(1, O.ACTION_DIM)
  max_error, mismatches, squared_joint_error = 0.0, 0, 0.0
  start_xy = data.qpos[:2].copy()
  max_distance_from_start = simulated_travel = reference_travel = 0.0
  fell = False
  for step in range(steps):
    state = torch.tensor(
      np.concatenate((data.qpos[:7], data.qvel[:6], data.qpos[jq], data.qvel[jv])),
      dtype=torch.float32,
    )[None]
    now = torch.tensor([start_frame + step])
    ref, future = reference(now), reference(now[:, None] + offsets)
    goal = O.encoder_features(kin, state, ref, future)
    ms = mx.array(state.numpy())
    mlx_goal = MO.encoder_features(mlx_kin, ms, mx.array(ref.numpy()), mx.array(future.numpy()))
    mlx_frame = MO.actor_observation(
      ms, mx.array(previous.numpy()), mx.zeros_like(mlx_default), mlx_default
    )
    mlx_history = (
      mx.tile(mlx_frame, (1, O.HISTORY))
      if mlx_history is None
      else mx.concatenate((mlx_history[:, O.OBS_DIM :], mlx_frame), axis=-1)
    )
    frame = O.actor_observation(state, previous, torch.zeros_like(default), default)
    history = (
      frame.repeat(1, O.HISTORY)
      if history is None
      else torch.cat((history[:, O.OBS_DIM :], frame), dim=-1)
    )
    goal_error = float(np.abs(goal.numpy() - np.asarray(mlx_goal)).max())
    history_error = float(np.abs(history.numpy() - np.asarray(mlx_history)).max())
    if not np.isfinite([goal_error, history_error]).all():
      raise FloatingPointError(f"nonfinite observation at step {step}")
    max_goal_error = max(max_goal_error, goal_error)
    max_history_error = max(max_history_error, history_error)
    tz, tc, _ = oracle.encode(goal)
    mz, mc, _ = tracker.encode(mlx_goal)
    action = np.asarray(tracker.decode(mz, mlx_history))
    baseline = oracle.decode(tz, history).numpy()
    if not np.isfinite(action).all() or not np.isfinite(baseline).all():
      raise FloatingPointError(f"nonfinite tracker output at step {step}")
    mismatches += int(np.count_nonzero(tc.numpy() != np.asarray(mc)))
    max_error = max(max_error, float(np.abs(baseline - action).max()))
    executed = np.clip(action, -cfg.action_clip, cfg.action_clip)
    data.ctrl[:] = default.numpy() + scale * executed[0]
    previous_xy = data.qpos[:2].copy()
    mujoco.mj_step(model, data, nstep=4)
    if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
      raise FloatingPointError(f"nonfinite simulation at step {step}")
    previous = torch.from_numpy(executed)
    after = state.clone()
    after[0, :7] = torch.tensor(data.qpos[:7])
    target = reference(now + 1)
    simulated_travel += float(np.linalg.norm(data.qpos[:2] - previous_xy))
    reference_travel += float(torch.linalg.vector_norm(target[0, :2] - ref[0, :2]))
    max_distance_from_start = max(
      max_distance_from_start, float(np.linalg.norm(data.qpos[:2] - start_xy))
    )
    squared_joint_error += float(np.mean((data.qpos[jq] - target[0, 13:40].numpy()) ** 2))
    failure, dz, dg = physical_failure(after, target)
    fell = bool(failure.item())
    if fell:
      break
  return dict(
    device=mx.device_info()["device_name"],
    asset_sha256=G1.verify_asset(),
    weights=str(args.checkpoint or "seeded upstream initialization"),
    seed=args.seed,
    reference=args.clip or "constant default standing pose",
    start_frame=start_frame,
    steps=step + 1,
    final_pelvis_height_error_m=dz.item(),
    final_gravity_z_error=dg.item(),
    simulated_seconds=data.time,
    simulated_planar_travel_m=simulated_travel,
    reference_planar_travel_m=reference_travel,
    max_planar_distance_from_start_m=max_distance_from_start,
    final_planar_reference_error_m=float(np.linalg.norm(data.qpos[:2] - target[0, :2].numpy())),
    physical_failure=fell,
    fsq_mismatches=mismatches,
    encoder_feature_max_abs_error=max_goal_error,
    history_max_abs_error=max_history_error,
    action_max_abs_error=max_error,
    joint_rmse_rad=(squared_joint_error / (step + 1)) ** 0.5,
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--checkpoint", type=Path, help="upstream Stage 1 policy_*.pt (EMA preferred)"
  )
  parser.add_argument("--motions", type=Path, help="prepared Super-GPC motion directory")
  parser.add_argument("--clip", help="clip name in the prepared directory")
  parser.add_argument("--start-frame", type=int, default=0, help="first 50 Hz reference frame")
  parser.add_argument("--steps", type=int, default=100)
  parser.add_argument("--seed", type=int, default=1)
  args = parser.parse_args()
  if bool(args.motions) != bool(args.clip) or args.steps < 1:
    parser.error("supply --motions with --clip, and a positive --steps")
  report = evaluate(args)
  print(json.dumps(report, indent=2))
  if (
    report["fsq_mismatches"]
    or report["action_max_abs_error"] > 1e-5
    or report["encoder_feature_max_abs_error"] > 1e-5
    or report["history_max_abs_error"] > 1e-5
  ):
    raise SystemExit("tracker numerical parity failed")


if __name__ == "__main__":
  main()
