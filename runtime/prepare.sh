#!/usr/bin/env bash
# Prepare an isolated native GPU actor and commission it against recorded feedback.
set -euo pipefail
package=$(cd "$(dirname "$0")" && pwd)
work="$package/build/jetson-orin-nano"
if [[ $# == 1 && $1 == --benchmark-only ]]; then
  work="$package/build/jetson-orin-nano-benchmark"
elif (( $# != 0 )); then
  echo "Usage: bash prepare.sh [--benchmark-only]" >&2
  exit 2
fi
[[ $(uname -sm) == "Linux aarch64" && $(hostname -s) == tony-jetson ]] || { echo "This build targets the lab Jetson Orin Nano (tony-jetson)." >&2; exit 2; }
cd "$package"
# The repeated benchmark already holds this lock on fd 9.
lock=/home/tony/supermimic-run002-20261106/commissioning.lock
if ! [[ /proc/self/fd/9 -ef $lock ]]; then exec 9<>"$lock"; fi
flock -n 9 || { echo "Another commissioning or clock run is active." >&2; exit 1; }
python=${SPRITE_PYTHON:-python3}
"$python" "$package/fetch_models.py"
export PYTHONPATH="$package/src"
"$python" -m open_sprite_runtime.supermimic_run002 verify --bundle "$package/models/swing4-50/reference"
sha256sum --check replay/SHA256SUMS
mkdir -p "$work/build"
include=${SPRITE_ORT_INCLUDE:-/home/tony/open_sprite_runtime/build/policy_native_stage2/include}
if [[ -z ${SPRITE_ORT_LIBRARY:-} ]]; then
  SPRITE_ORT_LIBRARY=$("$python" - <<'PYORT'
from importlib.util import find_spec
from pathlib import Path
spec = find_spec("onnxruntime")
if spec and spec.origin:
    print(Path(spec.origin).parent / "capi/libonnxruntime.so.1.23.2")
PYORT
)
fi
if [[ ! -f "$SPRITE_ORT_LIBRARY" ]]; then
  echo "Missing GPU ORT core library: $SPRITE_ORT_LIBRARY. See the GPU dependency section in README.md." >&2
  exit 1
fi
lib=$(realpath -e "$SPRITE_ORT_LIBRARY")
libdir=$(dirname "$lib")
[[ -f "$include/onnxruntime_cxx_api.h" && -f "$libdir/libonnxruntime_providers_cuda.so" &&
   -f "$libdir/libonnxruntime_providers_shared.so" ]] || {
  echo "Set SPRITE_ORT_INCLUDE and SPRITE_ORT_LIBRARY to a GPU-enabled aarch64 ORT 1.23.2 build. See README.md." >&2
  exit 1
}
export LD_LIBRARY_PATH="$libdir:${LD_LIBRARY_PATH:-}"
ldd "$libdir/libonnxruntime_providers_cuda.so" > "$work/cuda-libraries.txt"
if grep -q 'not found' "$work/cuda-libraries.txt"; then cat "$work/cuda-libraries.txt"; exit 1; fi
cmake -S "$package/native" -B "$work/build" -DCMAKE_BUILD_TYPE=Release \
      -DSPRITE_ORT_INCLUDE="$include" -DSPRITE_ORT_LIBRARY="$lib"
cmake --build "$work/build" --parallel 2
ln -sfn "$lib" "$work/build/libonnxruntime.so.1"
for name in libonnxruntime_providers_{cuda,shared}.so; do ln -sfn "$libdir/$name" "$work/build/$name"; done
export LD_LIBRARY_PATH="$work/build:$LD_LIBRARY_PATH"
if [[ ${1:-} == --benchmark-only ]]; then
  "$python" "$package/tools/native_replay.py" "$package" "$work"
  echo "Offline benchmark evidence: $work/gpu-admission.json"
  exit 0
fi
sudo -v
"$python" "$package/tools/native_replay.py" "$package" "$work" --jetson-25w-clocks
(cd "$work" && sha256sum build/sprite_can_shadow build/sprite_supermimic_protected_ipc \
  build/sprite_supermimic_replay build/libonnxruntime.so.1 build/libonnxruntime_providers_{cuda,shared}.so \
  build/sprite_icm45686 "$package/tools/"{run_supermimic_commissioning,action_tx_audit,openimu_interface,jetson_clock_lease}.py \
  "$package/models/swing4-50/policy.onnx" "$package/xbox.sh" \
  "$work/gpu-admission.json" > trial.sha256.tmp && mv trial.sha256.tmp trial.sha256)
echo "Offline GPU evidence: $work/gpu-admission.json"
echo "For on-robot disabled qualification, use bash xbox.sh --qualify"
