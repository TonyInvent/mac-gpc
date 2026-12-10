#!/usr/bin/env bash
# Run file-only admission with the Jetson's clocks fixed within its 25 W profile.
set -euo pipefail
runs=1
if [[ $# == 2 && $1 == --repeat && $2 =~ ^[1-9][0-9]*$ ]]; then
  runs=$2
elif (( $# != 0 )); then
  echo "Usage: bash prepare-25w.sh [--repeat N]" >&2
  exit 2
fi
runtime=$(cd "$(dirname "$0")" && pwd)
[[ $(uname -sm) == 'Linux aarch64' && $(hostname -s) == tony-jetson ]]
nvpmodel -q | grep -Fxq 'NV Power Mode: 25W' || { echo "Select the lab 25W mode first." >&2; exit 1; }

# Clocks affect the entire board. Hold the same lock as commissioning for the full replay.
exec 9<>/home/tony/supermimic-run002-20261106/commissioning.lock
flock -n 9 || { echo "Another commissioning or clock run is active." >&2; exit 1; }

clock_tool=/usr/bin/jetson_clocks
work="$runtime/build/jetson-orin-nano-benchmark"
mkdir -p "$work"
evidence=$(mktemp -d "$work/clock-run-XXXXXX")
echo "Clock and replay evidence: $evidence"
sudo -v
sudo "$clock_tool" --show > "$evidence/before.txt"
clock_controls() {
  # Current frequency and fan PWM can change immediately after restoration.
  awk '/^cpu[0-9]+:|^GPU |^EMC |^Active GPU TPCs:|^NV Power Mode:/ {
    gsub(/ CurrentFreq=[0-9]+/, ""); print
  }' "$1"
}
saved=$(sudo mktemp -d /run/opensprite-clocks.XXXXXXXX)
sudo "$clock_tool" --store "$saved/clocks"

restore() {
  local rc=$?
  trap - EXIT
  if sudo "$clock_tool" --restore "$saved/clocks" && sudo "$clock_tool" --show > "$evidence/restored.txt" &&\
      diff -u <(clock_controls "$evidence/before.txt") <(clock_controls "$evidence/restored.txt"); then
    sudo rm -- "$saved/clocks"
    sudo rmdir -- "$saved"
  else
    echo "Clock restoration failed. Original settings are at $saved/clocks." >&2
    rc=1
  fi
  exit "$rc"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
sudo "$clock_tool"
sudo "$clock_tool" --show > "$evidence/active.txt"

# Check the clocks actually selected by this board and power profile.
python3 - "$evidence/active.txt" <<'PY'
import re
import sys
from pathlib import Path

lines = Path(sys.argv[1]).read_text().splitlines()
for name in ("GPU", "EMC"):
    line = next(line for line in lines if line.startswith(name + " "))
    fields = dict(re.findall(r"(\w+)=(\d+)", line))
    if fields["CurrentFreq"] != fields["MaxFreq"]:
        sys.exit(f"{name} did not reach its configured maximum: {line}")
    if name == "GPU" and fields["MinFreq"] != fields["MaxFreq"]:
        sys.exit(f"GPU frequency floor is not fixed: {line}")
    if name == "EMC" and fields.get("FreqOverride") != "1":
        sys.exit(f"EMC frequency override is inactive: {line}")
PY

rc=0
for ((i=1; i<=runs; ++i)); do
  run_dir="$evidence/run-$i"
  mkdir "$run_dir"
  touch "$run_dir/started"
  echo "Starting replay $i of $runs"
  bash "$runtime/prepare.sh" --benchmark-only > "$run_dir/prepare.log" 2>&1 || rc=1
  tail -n 4 "$run_dir/prepare.log"
  if [[ ! "$work/gpu-admission.json" -nt "$run_dir/started" ]]; then
    echo "No new GPU admission report. Inspect $run_dir/prepare.log." >&2
    exit 1
  fi
  cp "$work/gpu-admission.json" "$work/continuous-gpu.timing.csv" "$run_dir/"
  python3 - "$run_dir/gpu-admission.json" <<'PY'
import json
import sys
from pathlib import Path

d = json.loads(Path(sys.argv[1]).read_text())
t = d["continuous_replay"]
print(f"Passed={d['passed']} frames={t['frames']} p99={t['inference_ms']['p99']:.3f} ms "
      f"max_finish={t['finish_lateness_ms']['max']:.3f} ms misses={t['deadline_misses']}")
PY
done
exit "$rc"
