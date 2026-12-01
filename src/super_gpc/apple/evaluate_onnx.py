"""Replay a Stage 1 ONNX policy in native MuJoCo with matched reference starts."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import numpy_helper

from super_gpc.apple.scene import nominal_model
from super_gpc.asset_zoo.robots.dollhouse_g1 import parameters as G1
from super_gpc.tasks.tracking.mdp.motion_library import POLICY_HZ, MotionLibrary
from super_gpc.tasks.tracking.mdp.rewards import physical_failure
from super_gpc.tasks.tracking.rl.export import reference_bank, sha256


def references(args, tensors):
  offsets = numpy_helper.to_array(tensors["offsets"])
  if args.motions:
    lib = MotionLibrary(args.motions, "cpu", split=args.split)
    if (
      tuple(lib.manifest["jointOrder"]) != G1.ACTION_JOINT_NAMES
      or lib.manifest["policyRate"] != POLICY_HZ
    ):
      raise ValueError("Motion directory differs from the G1 joint order or policy rate")
    bank, lengths = reference_bank(lib, offsets[1:].tolist())
    return bank.numpy(), lengths.numpy(), [c["name"] for c in lib.clips]
  if args.standing:
    n = args.steps + 1
    bank = np.zeros((1, n + int(offsets.max()) + 1, 67), np.float32)
    bank[:, :, 2:4] = [0.76, 1.0]
    bank[:, :, 13:40] = [G1.DEFAULT_JOINT_POS[j] for j in G1.ACTION_JOINT_NAMES]
    return bank, np.array([n], np.int64), ["standing"]
  if args.reference_model:
    source = onnx.load(args.reference_model)
    tensors = {v.name: v for v in source.graph.initializer}
    np.testing.assert_array_equal(numpy_helper.to_array(tensors["offsets"]), offsets)
  bank, lengths = [numpy_helper.to_array(tensors[k]) for k in ("bank", "lengths")]
  return bank, lengths, list(range(len(lengths)))


def empty_inputs(session):
  return {
    i.name: np.zeros(i.shape, np.int64 if i.type == "tensor(int64)" else np.float32)
    for i in session.get_inputs()
  }


def probe_frames(lengths, count):
  """Spread a bounded number of queries over clips, then over phases within each clip."""
  num_clips = min(len(lengths), count)
  clips = np.arange(num_clips) * len(lengths) // num_clips
  quotas = np.diff(np.arange(num_clips + 1) * count // num_clips)
  samples = []
  for clip, quota in zip(clips, quotas, strict=True):
    frames = min(int(lengths[clip]), int(quota))
    samples.extend((int(clip), i * int(lengths[clip]) // frames) for i in range(frames))
  return samples


def reference_response(session, bank, lengths):
  """Hold each robot state and its reset history fixed while varying the reference."""
  states = probe_frames(lengths, 16)
  references = probe_frames(lengths, 64)
  first, second = np.triu_indices(len(references), 1)
  if not len(first):
    raise ValueError("Reference-response evaluation needs at least two reference frames")
  inputs = empty_inputs(session)
  inputs["reset"].fill(1)
  target_differences, distinct_codes, extreme_fractions = [], [], []
  for state_clip, state_frame in states:
    inputs["robot_state"][0] = bank[state_clip, state_frame]
    targets, codes = [], []
    for clip, frame in references:
      inputs["motion"][0], inputs["frame"][0] = clip, frame
      target, code, ref = session.run(["position_targets", "fsq_codes", "reference"], inputs)
      if not np.array_equal(ref[0], bank[clip, frame]):
        raise ValueError("Reference-response query returned an unexpected reference")
      targets.append(target[0, :25])
      codes.append(code[0])
    target = np.asarray(targets)
    code = np.asarray(codes)
    target_differences.append(np.sqrt(np.mean((target[first] - target[second]) ** 2, axis=1)))
    distinct_codes.append(len(np.unique(code, axis=0)))
    extreme_fractions.append(np.mean(np.abs(code) == 3))
  return dict(
    state_frames=states,
    reference_frames=references,
    median_pairwise_body_target_rms_rad=float(np.median(target_differences)),
    mean_distinct_codes_per_state=float(np.mean(distinct_codes)),
    extreme_code_fraction=float(np.mean(extreme_fractions)),
  )


def rollout(session, model, addresses, bank, clip, start, budget):
  q, v = addresses
  data = mujoco.MjData(model)
  reference = bank[clip, start]
  data.qpos[:7], data.qpos[q] = reference[:7], reference[13:40]
  data.qvel[:6], data.qvel[v] = reference[7:13], reference[40:]
  mujoco.mj_forward(model, data)
  inputs = empty_inputs(session)
  inputs["motion"][0] = clip
  joint_error_sum = xy_error_sum = simulated_travel = reference_travel = 0.0
  history_width = inputs["past_obs"].shape[1]
  for t in range(budget):
    inputs["robot_state"][0] = np.r_[data.qpos[:7], data.qvel[:6], data.qpos[q], data.qvel[v]]
    inputs["reset"][0, 0] = float(t == 0)
    inputs["frame"][0] = start + t
    targets, action, history, ref = session.run(
      ["position_targets", "action", "history", "reference"], inputs
    )
    if not np.array_equal(ref[0], bank[clip, start + t]):
      raise ValueError("ONNX reference differs from the requested frame")
    if not np.isfinite(targets).all():
      raise FloatingPointError("Nonfinite position target")
    inputs["past_obs"] = np.ascontiguousarray(history[:, -history_width:])
    inputs["prev_action"] = action
    data.ctrl[:] = targets[0]
    old_xy = data.qpos[:2].copy()
    mujoco.mj_step(model, data, nstep=4)
    if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
      raise FloatingPointError("Nonfinite MuJoCo state")
    next_ref = bank[clip, start + t + 1]
    xy_error = float(np.linalg.norm(data.qpos[:2] - next_ref[:2]))
    xy_error_sum += xy_error**2
    simulated_travel += float(np.linalg.norm(data.qpos[:2] - old_xy))
    reference_travel += float(np.linalg.norm(next_ref[:2] - ref[0, :2]))
    # Both controllers command these 25 body joints; the last two are the neck.
    joint_error_sum += float(np.mean((data.qpos[q[:25]] - next_ref[13:38]) ** 2))
    failed, dz, dg = physical_failure(
      torch.from_numpy(data.qpos[None, :7].copy()), torch.from_numpy(next_ref[None].copy()).double()
    )
    if failed.item():
      break
  n = t + 1
  return dict(
    start_frame=start,
    budget_steps=budget,
    steps=n,
    completed=not failed.item(),
    simulated_seconds=n / POLICY_HZ,
    final_planar_reference_error_m=xy_error,
    planar_reference_rmse_m=(xy_error_sum / n) ** 0.5,
    simulated_planar_travel_m=simulated_travel,
    reference_planar_travel_m=reference_travel,
    body_joint_rmse_rad=(joint_error_sum / n) ** 0.5,
    final_pelvis_height_error_m=dz.item(),
    final_gravity_z_error=dg.item(),
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("policy", type=Path)
  group = parser.add_mutually_exclusive_group()
  group.add_argument(
    "--reference-model", type=Path, help="use this tracker's embedded reference table"
  )
  group.add_argument("--motions", type=Path, help="use a prepared motion corpus")
  group.add_argument("--standing", action="store_true", help="use the static G1 reference")
  parser.add_argument("--split", choices=("train", "val"), help="motion split (default: val)")
  parser.add_argument(
    "--reference-response",
    action="store_true",
    help="also compare body targets across references with the robot state and history fixed",
  )
  parser.add_argument("--steps", type=int, default=500)
  parser.add_argument("--starts", type=int, default=1, help="evenly spaced starts per clip")
  args = parser.parse_args()
  if args.split and not args.motions:
    parser.error("--split requires --motions")
  if args.reference_response and args.standing:
    parser.error("--reference-response requires varying reference motions")
  if args.motions and args.split is None:
    args.split = "val"
  if min(args.steps, args.starts) < 1:
    parser.error("steps and starts must be positive")
  graph = onnx.load(args.policy)
  tensors = {v.name: v for v in graph.graph.initializer}
  bank, lengths, names = references(args, tensors)
  if min(lengths) <= args.starts:
    parser.error("too few frames for the requested number of distinct starts")
  options = ort.SessionOptions()
  options.intra_op_num_threads = options.inter_op_num_threads = 1
  source = str(args.policy)
  if args.reference_model or args.motions or args.standing:
    for name, values in (("bank", bank), ("lengths", lengths)):
      tensors[name].CopyFrom(numpy_helper.from_array(values, name))
    source = graph.SerializeToString()
  session = ort.InferenceSession(source, sess_options=options, providers=["CPUExecutionProvider"])
  meta = session.get_modelmeta().custom_metadata_map
  contract = json.loads(meta["com.dollhouserobotics.miniverse.simulation_contract"])
  model = nominal_model()
  actuators = [model.actuator(i).name for i in range(model.nu)]
  if contract["outputs"][0]["actuators"] != actuators:
    raise ValueError("ONNX actuator order differs from the MuJoCo model")
  rates = contract["rates"]
  if (
    rates["policyHz"] != POLICY_HZ
    or not np.isclose(rates["physicsHz"] * model.opt.timestep, 1)
    or rates["physicsHz"] != 4 * POLICY_HZ
  ):
    raise ValueError("ONNX rates differ from the MuJoCo model")
  joints = [model.joint(j) for j in G1.ACTION_JOINT_NAMES]
  addresses = [j.qposadr.item() for j in joints], [j.dofadr.item() for j in joints]
  rows = []
  for i, length in enumerate(lengths.tolist()):
    for k in range(args.starts):
      start = k * length // args.starts
      budget = min(args.steps, length - 1 - start)
      rows.append(dict(clip=names[i], **rollout(session, model, addresses, bank, i, start, budget)))
  report = dict(
    policy=str(args.policy),
    policy_sha256=sha256(args.policy),
    asset_sha256=G1.verify_asset(),
    reference_model=str(args.reference_model) if args.reference_model else None,
    reference_bank_sha256=hashlib.sha256(bank).hexdigest(),
    reference_lengths=lengths.tolist(),
    policy_hz=rates["policyHz"],
    physics_hz=rates["physicsHz"],
    motion_directory=str(args.motions) if args.motions else None,
    motion_split=args.split,
    standing=args.standing,
    mujoco=mujoco.__version__,
    onnxruntime=ort.__version__,
    provider=session.get_providers(),
    rollouts=rows,
  )
  if args.reference_response:
    report["reference_response"] = reference_response(session, bank, lengths)
  print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
  main()
