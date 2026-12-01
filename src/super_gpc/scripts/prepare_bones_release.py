"""Reconstruct the published Super-GPC BONES selection from the public G1 CSV archive."""

import argparse
import csv
import io
import json
import shutil
import tarfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from super_gpc.asset_zoo.robots.dollhouse_g1 import parameters as G1
from super_gpc.scripts.prepare_bones_g1 import convert_stream, digest
from super_gpc.tasks.tracking.mdp.motion_library import POLICY_HZ, SOURCE_HZ

RELEASE = "d9f7558fb06ac63d2b8997e03f99003218d926e4"
SELECTION_SHA256 = "8d955b57e8979d0509dd5ce3485422fa8a97556f25a20b3b263a28057249be43"
BONES_REVISION = "2f59b2077b9da34dd4e43618e705c7cb962c9a66"
TRIMS_REVISION = "716b7d104144b568acd2273957f7c8778923a58d"
TRIMS_SHA256 = "1e091ab5db6a653dbbdd9e381846fc8f9cb6784a3ce2396c1287531173c48824"
SELECTION_URL = (
  f"https://huggingface.co/dollhouserobotics/G1-25-DOF-GPC/resolve/{RELEASE}/"
  "data/bones-seed-motions.csv"
)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--source", type=Path, required=True)
  parser.add_argument("--selection", type=Path, required=True)
  parser.add_argument("--tpose-trims", type=Path, help="author's BONES T-pose trim CSV")
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  if args.output.exists():
    parser.error("choose a new output directory")
  if digest(args.selection) != SELECTION_SHA256:
    raise ValueError("expected the published motion selection at the pinned model revision")
  with args.selection.open() as stream:
    selection = list(csv.DictReader(stream))
  trims = {}
  if args.tpose_trims:
    if digest(args.tpose_trims) != TRIMS_SHA256:
      raise ValueError("expected the pinned BONES T-pose trim CSV")
    with args.tpose_trims.open() as stream:
      trims = {row["motion"]: row for row in csv.DictReader(stream)}
  names = {row["bones_seed_motion"] for row in selection}
  if len(names) != len(selection) or not names:
    raise ValueError("selection must contain unique motion names")
  metadata = args.source / "metadata/seed_metadata_v004.csv"
  archive = args.source / "g1.tar.gz"
  provenance = json.loads((args.source / "source.json").read_text())
  if provenance["official_revision"] != BONES_REVISION:
    raise ValueError("expected the BONES revision cited by the model release")
  if digest(archive) != provenance["files"]["g1.tar.gz"]["sha256"]:
    raise ValueError("G1 source archive checksum mismatch")
  if digest(metadata) != provenance["files"]["metadata/seed_metadata_v004.csv"]["sha256"]:
    raise ValueError("BONES metadata checksum mismatch")
  records = {}
  with metadata.open() as stream:
    for row in csv.DictReader(stream):
      name = row["filename"]
      if name in names:
        if name in records:
          raise ValueError(f"ambiguous BONES metadata for {name}")
        records[name] = row
  clips, pending, counts = [], {}, Counter()
  offset = 0
  for row in selection:
    name = row["bones_seed_motion"]
    source = records[name]
    raw_frames = int(source["move_duration_frames"])
    frames = int(row["frames_30hz"])
    mirror = row["mirrored"] == "true"
    if (raw_frames - 1) // 4 + 1 != frames or mirror != (source["is_mirror"] == "True"):
      raise ValueError(f"official frame count or mirror mismatch for {name}")
    start = 0
    if name in trims:
      trim = trims[name]
      start = int(trim["keep_start_frame_30hz"])
      if (
        int(trim["num_frames"]) != raw_frames
        or int(trim["keep_end_frame"]) != raw_frames - 1
        or start != (int(trim["keep_start_frame"]) + 3) // 4
        or not 0 < start < frames - 1
      ):
        raise ValueError(f"trim does not match original frame range for {name}")
    length = (frames - start - 1) * POLICY_HZ // SOURCE_HZ + 1
    path = source["move_g1_path"]
    if length < 2 or path in pending:
      raise ValueError(f"invalid input for {name}")
    clip = dict(
      name=name,
      group=name.removesuffix("_M"),
      actor=source["take_actor"],
      split="train",
      offset=offset,
      frames=length,
      source=path,
      mirror=mirror,
      category=row["dataset"],
      movement=source["content_type_of_movement"],
    )
    if start:
      clip["keep_start_frame_30hz"] = start
    clips.append(clip)
    pending[path] = (clip, raw_frames)
    counts[row["dataset"]] += 1
    offset += length

  args.output.parent.mkdir(parents=True, exist_ok=True)
  with TemporaryDirectory(dir=args.output.parent) as temp:
    out = Path(temp) / "prepared"
    out.mkdir()
    qp = np.lib.format.open_memmap(out / "qpos.npy", "w+", np.float32, (offset, 7 + G1.NUM_ACTIONS))
    qv = np.lib.format.open_memmap(out / "qvel.npy", "w+", np.float32, (offset, 6 + G1.NUM_ACTIONS))
    done = 0
    with tarfile.open(archive, "r|gz", bufsize=1024 * 1024) as tar:
      for entry in tar:
        match = pending.pop(entry.name.removeprefix("./"), None)
        if match is None:
          continue
        if not entry.isfile():
          raise ValueError(f"expected CSV file: {entry.name}")
        clip, raw_frames = match
        # Buffer one member for TextIOWrapper (streaming tar members cannot seek).
        stream = io.StringIO(tar.extractfile(entry).read().decode("utf-8"))
        pos, vel = convert_stream(
          stream,
          entry.name,
          raw_frames,
          stride=4,
          start_sample=clip.get("keep_start_frame_30hz", 0),
        )
        section = slice(clip["offset"], clip["offset"] + clip["frames"])
        qp[section], qv[section] = pos, vel
        done += 1
        if done % 2000 == 0:
          print(f"Converted {done}/{len(clips)}", flush=True)
    if pending:
      raise ValueError(f"{len(pending)} archive members missing; first: {next(iter(pending))}")
    qp.flush()
    qv.flush()
    del qp, qv
    (out / "clips.json").write_text(json.dumps(clips, indent=2))
    shutil.copyfile(args.selection, out / "bones-seed-motions.csv")
    manifest = dict(
      dataset="Public BONES selection for Super-GPC, local G1 reconstruction",
      revision=provenance["official_revision"],
      selectionRevision=RELEASE,
      selectionUrl=SELECTION_URL,
      selectionSha256=digest(args.selection),
      metadataSha256=digest(metadata),
      archiveExpectedSha256=provenance["files"]["g1.tar.gz"]["sha256"],
      sourceRate=120,
      intermediateRate=SOURCE_HZ,
      policyRate=POLICY_HZ,
      splitRule="All published BONES clips are training clips, matching the upstream split.",
      clips={"train": len(clips)},
      categories=dict(counts),
      hours={"train": sum(c["frames"] - 1 for c in clips) / POLICY_HZ / 3600},
      jointOrder=G1.ACTION_JOINT_NAMES,
      neck="zero",
      asset_sha256=G1.verify_asset(),
      sourceUrl=provenance["official_dataset"],
      qposSha256=digest(out / "qpos.npy"),
      qvelSha256=digest(out / "qvel.npy"),
      clipsSha256=digest(out / "clips.json"),
      unavailable="94 private Dollhouse get-up clips and private retargeted joint trajectories",
    )
    if args.tpose_trims:
      shutil.copyfile(args.tpose_trims, out / "bones_seed_tpose_trims.csv")
      manifest["tposeTrims"] = dict(
        revision=TRIMS_REVISION,
        sha256=TRIMS_SHA256,
        clippedMotions=sum("keep_start_frame_30hz" in c for c in clips),
        removedFrames30Hz=sum(c.get("keep_start_frame_30hz", 0) for c in clips),
      )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    out.rename(args.output)
    print(json.dumps({"clips": len(clips), "frames": offset, "categories": counts}), flush=True)


if __name__ == "__main__":
  main()
