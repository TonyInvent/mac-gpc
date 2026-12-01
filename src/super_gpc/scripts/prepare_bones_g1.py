"""Prepare the local MacMimic BONES-SEED locomotion selection for Dollhouse G1 Stage 1."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from super_gpc.asset_zoo.robots.dollhouse_g1 import parameters as G1
from super_gpc.scripts.prepare_lafan_g1 import SOURCE_JOINTS
from super_gpc.tasks.tracking.mdp.motion_library import POLICY_HZ, resample_clip, split_of

SOURCE_HZ = 120
HEADER = (
  ["Frame"]
  + ["root_translate" + a for a in "XYZ"]
  + ["root_rotate" + a for a in "XYZ"]
  + [joint + "_dof" for joint in SOURCE_JOINTS]
)
BODY = [
  i for i, n in enumerate(G1.ACTION_JOINT_NAMES) if n not in ("head_pan_joint", "head_tilt_joint")
]
COLUMNS = [HEADER.index(G1.ACTION_JOINT_NAMES[i] + "_dof") for i in BODY]


def digest(path):
  with path.open("rb") as stream:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def convert(path, frames):
  with path.open() as f:
    return convert_stream(f, path, frames)


def convert_stream(stream, path, frames, stride=1, start_sample=0):
  if stream.readline().strip().split(",") != HEADER:
    raise ValueError(f"{path}: unexpected G1 CSV columns")
  raw = np.loadtxt(stream, delimiter=",", ndmin=2)
  if (
    raw.shape != (frames, len(HEADER))
    or not np.isfinite(raw).all()
    or not np.array_equal(raw[:, 0], np.arange(frames))
  ):
    raise ValueError(f"{path}: invalid G1 frame sequence")
  raw = raw[::stride][start_sample:]
  joints = np.zeros((len(raw), G1.NUM_ACTIONS))
  joints[:, BODY] = np.deg2rad(raw[:, COLUMNS])
  quat = Rotation.from_euler("xyz", raw[:, 4:7], degrees=True).as_quat()[:, [3, 0, 1, 2]]
  return resample_clip(raw[:, 1:4] / 100, quat, joints, SOURCE_HZ / stride)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--source", type=Path, required=True, help="MacMimic data/bones-seed")
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  if args.output.exists():
    parser.error("choose a new output directory")
  index = args.source / "velocity_candidates.csv"
  with index.open() as f:
    rows = sorted(csv.DictReader(f), key=lambda r: r["move_g1_path"])
  provenance = json.loads((args.source / "source.json").read_text())
  lengths = [(int(r["move_duration_frames"]) - 1) * POLICY_HZ // SOURCE_HZ + 1 for r in rows]
  names = [Path(r["move_g1_path"]).stem for r in rows]
  if not rows or min(lengths) < 2 or len(set(names)) != len(names):
    raise ValueError("expected unique clips with at least two policy frames")
  clips, counts, seconds = [], Counter(), Counter()
  args.output.parent.mkdir(parents=True, exist_ok=True)
  with TemporaryDirectory(dir=args.output.parent) as tmp:
    out = Path(tmp) / "prepared"
    out.mkdir()

    def allocate(name, width):
      return np.lib.format.open_memmap(
        out / name, mode="w+", dtype="float32", shape=(sum(lengths), width)
      )

    qp, qv = allocate("qpos.npy", 7 + G1.NUM_ACTIONS), allocate("qvel.npy", 6 + G1.NUM_ACTIONS)
    offset = 0
    for row, length, name in zip(rows, lengths, names, strict=True):
      actor = row["take_actor"]
      if not actor:
        raise ValueError(f"{name}: missing performer")
      split = split_of(actor, 5)
      path = Path(row["move_g1_path"])
      if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"invalid source path: {path}")
      pos, vel = convert(args.source / "velocity_sources" / path, int(row["move_duration_frames"]))
      qp[offset : offset + length], qv[offset : offset + length] = pos, vel
      clips.append(
        dict(
          name=name,
          group=name.removesuffix("_M"),
          actor=actor,
          split=split,
          offset=offset,
          frames=length,
          source=str(path),
          mirror=row["is_mirror"] == "True",
          category=row["content_type_of_movement"],
        )
      )
      offset += length
      counts[split] += 1
      seconds[split] += (length - 1) / POLICY_HZ
    if set(counts) != {"train", "val"}:
      raise ValueError("missing a performer split")
    qp.flush()
    qv.flush()
    del qp, qv
    (out / "clips.json").write_text(json.dumps(clips, indent=2))
    manifest = dict(
      dataset="Motion Data by Bones Studio / BONES-SEED G1 locomotion",
      revision=provenance["official_revision"],
      sourceUrl=provenance["official_dataset"],
      sourceChecksums={
        "velocity_candidates.csv": digest(index),
        "source.json": digest(args.source / "source.json"),
      },
      sourceRate=SOURCE_HZ,
      policyRate=POLICY_HZ,
      clips=dict(counts),
      hours={k: v / 3600 for k, v in seconds.items()},
      jointOrder=G1.ACTION_JOINT_NAMES,
      neck="zero",
      asset_sha256=G1.verify_asset(),
      splitRule="SHA256(take_actor) first 8 hex digits mod 100 < 5 for validation",
      qposSha256=digest(out / "qpos.npy"),
      qvelSha256=digest(out / "qvel.npy"),
      clipsSha256=digest(out / "clips.json"),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    out.rename(args.output)
  print(json.dumps({"clips": counts, "hours": manifest["hours"], "frames": offset}), flush=True)


if __name__ == "__main__":
  main()
