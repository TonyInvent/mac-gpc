"""Project local Unitree LAFAN1 G1 CSVs into a small Dollhouse G1 comparison corpus."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from super_gpc.asset_zoo.robots.dollhouse_g1 import parameters as G1
from super_gpc.tasks.tracking.mdp.motion_library import POLICY_HZ, SOURCE_HZ, resample_shard

# The Unitree CSV format stores SDK joint order. The Dollhouse robot retains 25
# of those joints. Its two neck joints have no measurements in this corpus.
SOURCE_JOINTS = (
  *(
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
  ),
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  *(
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in (
      "shoulder_pitch",
      "shoulder_roll",
      "shoulder_yaw",
      "elbow",
      "wrist_roll",
      "wrist_pitch",
      "wrist_yaw",
    )
  ),
)


def convert(csv):
  raw = np.loadtxt(csv, delimiter=",", ndmin=2)
  if raw.shape[0] < 2 or raw.shape[1] != 36 or not np.isfinite(raw).all():
    raise ValueError(f"{csv}: expected at least two finite 36-column frames")
  if not np.allclose(np.linalg.norm(raw[:, 3:7], axis=1), 1, atol=1e-3):
    raise ValueError(f"{csv}: expected unit XYZW root quaternions")
  joints = np.zeros((len(raw), G1.NUM_ACTIONS))
  for i, name in enumerate(G1.ACTION_JOINT_NAMES):
    if name not in ("head_pan_joint", "head_tilt_joint"):
      joints[:, i] = raw[:, 7 + SOURCE_JOINTS.index(name)]
  shard = dict(
    motion_num_frames=torch.tensor([len(raw)]),
    length_starts=torch.tensor([0]),
    gts=torch.from_numpy(raw[:, None, :3]),
    grs=torch.from_numpy(raw[:, None, 3:7]),
    dps=torch.from_numpy(joints),
  )
  pos, vel, _ = resample_shard(
    shard, np.arange(G1.NUM_ACTIONS), [dict(outputIndex=0, frames=len(raw), filename=csv.name)]
  )
  return pos[0], vel[0]


def digest(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("csv", type=Path, nargs="+", help="training CSVs")
  parser.add_argument(
    "--validation-csv",
    type=Path,
    action="append",
    default=[],
    help="held-out CSV (repeat to include more clips)",
  )
  args = parser.parse_args()
  paths = [*args.csv, *args.validation_csv]
  if args.output.exists() or len({p.stem for p in paths}) != len(paths):
    parser.error("choose a new output directory and unique clip names")
  clips, positions, velocities, hashes = [], [], [], {}
  offset = 0
  train_hashes = set()
  for path in paths:
    checksum = digest(path)
    split = "val" if path in args.validation_csv else "train"
    if split == "train":
      train_hashes.add(checksum)
    elif checksum in train_hashes:
      parser.error(f"validation CSV duplicates a training file: {path}")
    pos, vel = convert(path)
    clips.append(
      dict(
        name=path.stem,
        group=path.stem,
        category="lafan1-g1",
        split=split,
        offset=offset,
        frames=len(pos),
        mirror=False,
      )
    )
    hashes[path.name] = checksum
    positions.append(pos)
    velocities.append(vel)
    offset += len(pos)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  with TemporaryDirectory(dir=args.output.parent) as tmp:
    out = Path(tmp) / "prepared"
    out.mkdir()
    np.save(out / "qpos.npy", np.concatenate(positions))
    np.save(out / "qvel.npy", np.concatenate(velocities))
    (out / "clips.json").write_text(json.dumps(clips, indent=2))
    manifest = dict(
      dataset="LAFAN1 Unitree G1 CSV joint projection",
      sourceRate=SOURCE_HZ,
      policyRate=POLICY_HZ,
      sourceChecksums=hashes,
      splitRule="explicit validation CSVs; all other inputs train",
      clips={split: sum(c["split"] == split for c in clips) for split in ("train", "val")},
      jointOrder=G1.ACTION_JOINT_NAMES,
      asset_sha256=G1.verify_asset(),
      neck="zero",
      qposSha256=digest(out / "qpos.npy"),
      qvelSha256=digest(out / "qvel.npy"),
      clipsSha256=digest(out / "clips.json"),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    out.rename(args.output)
  print(f"{len(clips)} clips, {offset} policy frames in {args.output}")


if __name__ == "__main__":
  main()
