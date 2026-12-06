"""Profile placement and measure the native CUDA actor on the pinned recorded feedback."""

import json
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np


def main(package, work):
  repo = package / "MacMimic"
  fixture = repo / "sim2real/evidence/xbox803-input.bin"
  replay = work / "build/sprite_supermimic_replay"
  flags = [
    "--macmimic-100k",
    "--gpc-cuda",
    "--threads",
    "2",
    "--no-ort-spinning",
    "--isolated-inference",
  ]
  recorded = bytearray(fixture.read_bytes())
  with tempfile.TemporaryDirectory(dir=work) as tmp:
    tmp = Path(tmp)
    # Eight unpaced frames suffice to exercise every branch of this static graph.
    struct.pack_into("<I", recorded, 24, 8)
    short = tmp / "short.bin"
    short.write_bytes(recorded[: 32 + 93 * 8 + 8 * 71 * 8])
    base = ["taskset", "-c", "4,5", str(replay), str(package / "policy.onnx")]
    subprocess.run(
      [
        *base,
        short,
        tmp / "short.out",
        *flags,
        "--warmup",
        "2",
        "--gpc-profile",
        str(tmp / "nodes"),
      ],
      check=True,
    )
    (profile,) = tmp.glob("nodes*.json")
    nodes = [
      e["args"]
      for e in json.loads(profile.read_text())
      if e.get("cat") == "Node" and e.get("args", {}).get("provider")
    ]
    dense = Counter(
      (n["op_name"], n["provider"])
      for n in nodes
      if any(k in n["op_name"].lower() for k in ("gemm", "matmul", "attention"))
    )
    if not dense or any(ep != "CUDAExecutionProvider" for _, ep in dense):
      raise RuntimeError(f"CUDA matrix operator placement failed: {dense}")
    out = work / "recorded-gpu.bin"
    subprocess.run([*base, fixture, out, *flags, "--warmup", "100", "--benchmark"], check=True)
    timing = json.loads(Path(str(out) + ".timing.json").read_text())
    dtype = np.dtype(
      [
        ("obs", "<f4", (993,)),
        ("raw", "<f4", (31,)),
        ("history", "<f8", (31,)),
        ("target", "<f8", (31,)),
      ]
    )
    frames = np.fromfile(out, dtype=dtype)
    golden = np.fromfile(package / "replay-actions.f32", dtype="<f4").reshape(-1, 31)
    if len(frames) != 803 or not np.isfinite(frames["target"]).all():
      raise RuntimeError("Incomplete or nonfinite native replay")
    delta = float(np.max(np.abs(frames["raw"] - golden)))
    passed = (
      delta <= 1e-3
      and timing["ort_version"] == "1.23.2"
      and timing["frames"] == 803
      and timing["deadline_misses"] == 0
      and timing["finish_lateness_ms"]["max"] < 20
    )
    report = dict(
      passed=passed,
      max_raw_action_delta=delta,
      native_timing=timing,
      dense_node_events={f"{op}/{ep}": n for (op, ep), n in dense.items()},
      providers=dict(Counter(n["provider"] for n in nodes)),
    )
    (work / "gpu-admission.json").write_text(json.dumps(report, indent=2) + "\n")
    if not passed:
      raise RuntimeError(f"Recorded GPU admission failed, inspect {work}/gpu-admission.json")


if __name__ == "__main__":
  main(*map(Path, sys.argv[1:]))
