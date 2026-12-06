#!/usr/bin/env bash
# Prepare an isolated native GPU actor and commission it against recorded feedback.
set -euo pipefail
package=$(cd "$(dirname "$0")" && pwd)
(( $# == 1 )) || { echo "Usage: bash prepare.sh /path/to/MacMimic" >&2; exit 2; }
[[ $(uname -sm) == "Linux aarch64" && $(hostname -s) == tony-jetson ]] || { echo "This build targets Jetson Orin Nano (tony-jetson)." >&2; exit 2; }
source_repo=$(cd "$1" && pwd)
cd "$package"
stock=${SPRITE_STOCK_BUILD:-"$source_repo/sim2real/build/jetson253"}
python=${SPRITE_PYTHON:-/home/tony/open_sprite_runtime/.venv/bin/python}
sha256sum --check SHA256SUMS
rev=a8ca0bfb685df4071aaafe864da0915ca70b5b75

(cd "$stock" && sha256sum --check trial.sha256)
include=${SPRITE_ORT_INCLUDE:-/home/tony/open_sprite_runtime/build/policy_native_stage2/include}
if [[ -z ${SPRITE_ORT_LIBRARY:-} ]]; then
  SPRITE_ORT_LIBRARY=$("$python" - <<'PY'
from importlib.util import find_spec
from pathlib import Path
base = Path(find_spec("onnxruntime").origin).parent / "capi"
print(base / "libonnxruntime.so.1.23.2")
PY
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
ldd "$libdir/libonnxruntime_providers_cuda.so" > cuda-libraries.txt
if grep -q 'not found' cuda-libraries.txt; then cat cuda-libraries.txt; exit 1; fi
repo="$package/MacMimic"
# Reuse a directory only if it was created by this preparation script.
if [[ ! -d "$repo" ]]; then
  temp=$(mktemp -d "$package/.prepare-XXXXXX")
  trap '[[ ! -d $temp ]] || echo "Incomplete staging directory: $temp" >&2' EXIT
  tar -xf "$package/macmimic-253-source.tar" -C "$temp"
  (cd "$temp" && GIT_CEILING_DIRECTORIES="$package" git apply --check "$package/macmimic.patch" &&
    GIT_CEILING_DIRECTORIES="$package" git apply "$package/macmimic.patch")
  cp gpc_command.hpp "$temp/runtime/native/src/"
  (cd "$temp" && sha256sum --check "$package/adapter.sha256")
  printf '%s\n' "$rev" > "$temp/.gpc-source"
  mv -T "$temp" "$repo"
fi
[[ $(cat "$repo/.gpc-source") == "$rev" ]]
(cd "$repo" && sha256sum --check "$package/adapter.sha256")
work="$repo/sim2real/build/jetson253"
mkdir -p "$work/build" "$work/icm"
cmake -S "$repo/runtime/native" -B "$work/build" -DCMAKE_BUILD_TYPE=Release \
      -DSPRITE_ORT_INCLUDE="$include" -DSPRITE_ORT_LIBRARY="$lib"
cmake --build "$work/build" --parallel 2 --target sprite_supermimic_replay sprite_supermimic_protected_ipc
cp "$stock/build/sprite_can_shadow" "$work/build/"
cp "$stock/icm/sprite_icm45686" "$work/icm/"
ln -sfn "$lib" "$work/build/libonnxruntime.so.1"
for name in libonnxruntime_providers_{cuda,shared}.so; do ln -sfn "$libdir/$name" "$work/build/$name"; done
export LD_LIBRARY_PATH="$work/build:$LD_LIBRARY_PATH"
"$python" "$package/native_replay.py" "$package" "$work"
(cd "$work" && sha256sum build/sprite_can_shadow build/sprite_supermimic_protected_ipc \
  build/sprite_supermimic_replay build/libonnxruntime.so.1 build/libonnxruntime_providers_{cuda,shared}.so \
  icm/sprite_icm45686 "$repo/runtime/tools/"{run_supermimic_commissioning,action_tx_audit,openimu_interface}.py \
  "$package/policy.onnx" "$repo/scripts/xbox300-vy050-macmimic-253.sh" \
  "$work/gpu-admission.json" > trial.sha256.tmp && mv trial.sha256.tmp trial.sha256)
echo "Offline GPU evidence: $work/gpu-admission.json"
echo "For on-robot disabled qualification, use bash xbox.sh --qualify"
