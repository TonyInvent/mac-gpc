"""Summarize one native replay from a graph-level Nsight Systems SQLite export."""

import argparse
import csv
import json
import math
import sqlite3
from bisect import bisect_left
from pathlib import Path


def summarize(database: Path, timing_csv: Path) -> dict:
  with timing_csv.open(newline="") as f:
    frames = list(csv.DictReader(f))
  timing = json.loads(timing_csv.with_suffix(".json").read_text())
  if (
    not timing.get("cuda_graph")
    or timing["mode"] != "paced_recorded_states_no_hardware"
    or len(frames) != timing["frames"]
    or not frames
    or any(int(row["frame"]) != i for i, row in enumerate(frames))
  ):
    raise ValueError("Expected a complete paced CUDA Graph replay and its companion timing JSON")

  db = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
  try:
    api_query = """
      SELECT a.start, a.end, a.correlationId, a.globalTid FROM CUPTI_ACTIVITY_KIND_RUNTIME a
      JOIN StringIds s ON a.nameId = s.id WHERE s.value LIKE ? ORDER BY a.start
    """
    launches = list(db.execute(api_query, ("cudaGraphLaunch_v%",)))
    if len(launches) != len(frames) + timing["warmup_frames"] or len({r[3] for r in launches}) != 1:
      raise ValueError("Expected a trace of one actor with one graph launch per warmup/timed frame")
    thread = launches[0][3]
    syncs = [
      (a, b)
      for a, b, _, tid in db.execute(api_query, ("cudaStreamSynchronize_v%",))
      if tid == thread
    ]
    activities = list(
      db.execute("SELECT correlationId, start, end, globalPid FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE")
    )
    graphs = {cid: (start, end) for cid, start, end, _ in activities}
    if len({row[3] for row in activities}) != 1 or len(graphs) != len(activities):
      raise ValueError("Expected device graph activities from a single process with unique IDs")
  finally:
    db.close()

  starts = [a for a, _ in syncs]
  launches = launches[-len(frames) :]
  matched = []
  for i, (start, end, cid, _) in enumerate(launches):
    j = bisect_left(starts, end)
    if cid not in graphs or j == len(syncs):
      continue
    _, returned = syncs[j]
    if i + 1 < len(launches) and returned >= launches[i + 1][0]:
      continue
    gpu_start, gpu_end = graphs[cid]
    row = frames[i]
    matched.append(
      {
        "frame": i,
        "wake_ms": float(row["wake_lateness_ms"]),
        "finish_ms": float(row["finish_lateness_ms"]),
        "inference_ms": float(row["inference_ms"]),
        "launch_entry_to_gpu_start_ms": (gpu_start - start) / 1e6,
        "gpu_graph_ms": (gpu_end - gpu_start) / 1e6,
        "gpu_end_to_host_return_ms": (returned - gpu_end) / 1e6,
        "host_api_span_ms": (returned - start) / 1e6,
      }
    )
  if not matched:
    raise ValueError("No frames matched both a GPU graph activity and a host synchronization")
  residuals = sorted(abs(r["inference_ms"] - r["host_api_span_ms"]) for r in matched)
  return {
    "frames": len(frames),
    "matched_frames": len(matched),
    "p99_abs_host_api_to_application_difference_ms": residuals[math.ceil(0.99 * len(matched)) - 1],
    "deadline_misses": timing["deadline_misses"],
    "matched_misses": sum(r["finish_ms"] > 1000 / timing["policy_hz"] for r in matched),
    "max_matched_gpu_ms": max(r["gpu_graph_ms"] for r in matched),
    "slowest_matched_frame": max(matched, key=lambda r: r["finish_ms"]),
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("sqlite", type=Path)
  parser.add_argument("timing_csv", type=Path)
  args = parser.parse_args()
  print(json.dumps(summarize(args.sqlite, args.timing_csv), indent=2))
